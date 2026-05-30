import json
import os
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Tuple

from swift.utils import get_logger

import evalswiftpp.env as env
from evalswiftpp.registry import ANSWER_PARSER_REGISTRY
from evalswiftpp.util import make_image_cache_param_key, print_metric_pretty, resolve_prompt

logger = get_logger()


class BaseDatasetPP:
    """Base class for EvalSwift++ dataset plugins.

    Subclasses must implement:
    - build_dataset: populate self.dataset with List[Dict[str, Any]]
    - calc_metric: compute evaluation metrics from inference results

    Subclasses can set `dataset_dir_env_key` to specify a per-dataset env var
    for the dataset directory (e.g. "TIMELENS_BENCH_DATASET_DIR").

    Subclasses can set `user_prompt_env_key` to allow
    overriding prompts via environment variables.

    For video/image datasets, subclasses can set:
    - ``input_mode_env_key``  → per-dataset override for input mode (video/image)
    - ``sample_fps_env_key``  → per-dataset override for frame sampling FPS
    - ``resize_env_key``      → per-dataset override for frame resize (WxH)
    - ``use_audio_env_key``   → per-dataset override for using audio track in video
    """

    user_prompt_default: ClassVar[str] = "How are you?"

    dataset_name: ClassVar[str] = ""
    answer_parser: ClassVar[str] = ""

    dataset_dir_env_key: ClassVar[str] = ""
    user_prompt_env_key: ClassVar[str] = ""
    input_mode_env_key: ClassVar[str] = ""
    sample_fps_env_key: ClassVar[str] = ""
    resize_env_key: ClassVar[str] = ""
    use_audio_env_key: ClassVar[str] = ""

    def __init__(self, args: Any) -> None:
        self.args = args
        self.dataset: List[Dict[str, Any]] = []

        # print once
        self._user_prompt_logged = False
        self._answer_parser_logged = False

    def get_dataset_dir(self) -> Path:
        """Resolve dataset_dir: --dataset_dir > per-dataset env var."""
        dataset_dir = self.args.dataset_dir
        if not dataset_dir and self.dataset_dir_env_key:
            dataset_dir = os.environ.get(self.dataset_dir_env_key, "")
        if not dataset_dir:
            hint = f" Set --dataset_dir or {self.dataset_dir_env_key} in .env" if self.dataset_dir_env_key else ""
            raise ValueError(f"[EvalSwift++] dataset_dir not specified.{hint}")
        path = Path(dataset_dir)
        if not path.exists():
            raise FileNotFoundError(f"[EvalSwift++] dataset_dir not found: {path}")
        return path

    def get_user_prompt_template(self, default: str | Path | None = None) -> str:
        """Resolve user prompt template: env var > default > class default, and load file content if the value is an existing path."""
        prompt: str | Path = default if default is not None else self.user_prompt_default
        if self.user_prompt_env_key:
            prompt = os.environ.get(self.user_prompt_env_key, str(prompt))
        return resolve_prompt(str(prompt))

    def build_user_prompt(
        self,
        default: str | Path | None = None,
        prompt_replacements: Dict[str, str] | None = None,
        **prompt_kwargs: Any,
    ) -> str:
        """Build the final user prompt from the resolved template and format variables."""
        prompt = self.get_user_prompt_template(default).format(**prompt_kwargs)
        if prompt_replacements:
            for old, new in prompt_replacements.items():
                prompt = prompt.replace(old, new)
        if not self._user_prompt_logged:
            logger.info(f"[EvalSwift++] user prompt:\n{prompt}")
            self._user_prompt_logged = True
        return prompt

    # -- video / frame extraction helpers ----------------------------------

    def get_input_mode(self) -> str:
        """Per-dataset env → global ``env.INPUT_MODE``."""
        if self.input_mode_env_key:
            val = os.environ.get(self.input_mode_env_key)
            if val:
                if val not in ("video", "image"):
                    raise ValueError(f"[EvalSwift++] Invalid input mode: {val!r}, must be 'video' or 'image'")
                return val
        if env.INPUT_MODE not in ("video", "image"):
            raise ValueError(f"[EvalSwift++] Invalid EVALSWIFTPP_INPUT_MODE: {env.INPUT_MODE!r}")
        return env.INPUT_MODE

    def get_sample_fps(self) -> float:
        """Per-dataset env → global ``env.SAMPLE_FPS``."""
        if self.sample_fps_env_key:
            val = os.environ.get(self.sample_fps_env_key)
            if val:
                return float(val)
        return env.SAMPLE_FPS

    def get_resize(self) -> Tuple[int, int] | None:
        """Per-dataset env (``WxH``) → global ``env.RESIZE``."""
        if self.resize_env_key:
            val = os.environ.get(self.resize_env_key)
            if val:
                return env._parse_resize(val)
        return env.RESIZE

    def get_use_audio(self) -> bool:
        """Per-dataset env → global ``env.USE_AUDIO``."""
        if self.use_audio_env_key:
            val = os.environ.get(self.use_audio_env_key)
            if val:
                return env._parse_bool(val)
        return env.USE_AUDIO

    def get_frame_cache_dir(self, dataset_name: str) -> str:
        """Return ``<CACHE_DIR>/<dataset_name>/frames``."""
        return os.path.join(env.CACHE_DIR, dataset_name, "frames")

    def get_dataset_cache_stem(self) -> str:
        """Return a cache stem for dataset jsonl keyed by build-affecting settings."""
        input_mode = self.get_input_mode()
        audio_suffix = "_audio" if self.get_use_audio() else ""
        if input_mode == "video":
            return f"dataset_video{audio_suffix}"

        return f"dataset_image_{make_image_cache_param_key(self.get_sample_fps(), self.get_resize(), env.JPEG_QUALITY)}{audio_suffix}"

    def parse_answer(self, text: str, **kwargs: Any) -> Any:
        answer_parser = getattr(self.args, "answer_parser", "") or self.answer_parser
        if not answer_parser:
            raise ValueError("[EvalSwift++] answer parser name is not specified.")

        if not self._answer_parser_logged:
            logger.info(f"[EvalSwift++] parsing answer with parser: {answer_parser}")
            self._answer_parser_logged = True

        return ANSWER_PARSER_REGISTRY.get(answer_parser)()(text, **kwargs)

    def build_dataset(self) -> List[Dict[str, Any]]:
        """Build dataset and store in self.dataset. Returns the list."""
        raise NotImplementedError

    def calc_metric(self, data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Compute evaluation metrics from inference result data list."""
        raise NotImplementedError

    def print_metric(self, metrics: Dict[str, Any], dataset_pp: str) -> None:
        """Print metrics in a human-readable format."""
        print_metric_pretty(metrics, dataset_pp)

    def save_dataset(self, path: str) -> None:
        """Write self.dataset to a jsonl file."""
        with open(path, "w") as f:
            for item in self.dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
