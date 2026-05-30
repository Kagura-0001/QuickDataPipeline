# Copyright (c) ModelScope Contributors. All rights reserved.
import datetime as dt
import os
from dataclasses import dataclass
from typing import Literal, Optional

from swift.arguments import BaseArguments
from swift.arguments.merge_args import MergeArguments
from swift.rlhf_trainers import VllmArguments
from swift.utils import get_logger, init_process_group, is_dist, to_abspath

logger = get_logger()


@dataclass
class InferArguments(MergeArguments, VllmArguments, BaseArguments):
    infer_backend: Literal["vllm", "video_o3_vllm", "transformers", "pt"] = "vllm"

    result_path: Optional[str] = None
    write_batch_size: int = 1000
    metric: Optional[str] = None
    # for transformers engine
    max_batch_size: int = 1

    # only for inference
    val_dataset_sample: Optional[int] = None

    # for reranker
    reranker_use_activation: bool = True

    # keep all origin columns in the result jsonl file, for final evaluation and analysis.
    remove_unused_columns: bool = False

    video_o3_max_rounds: int = 4
    video_o3_sampling_fps_coarse: float = 0.5
    video_o3_sampling_fps_medium: float = 2.0
    video_o3_sampling_fps_fine: float = 4.0
    video_o3_max_frames_per_round: int = 48
    video_o3_initial_num_frames: int = 32

    def _get_result_path(self, folder_name: str) -> str:
        result_dir = f"evalswiftpp_result/{self.model_suffix}"
        os.makedirs(result_dir, exist_ok=True)
        result_dir = to_abspath(os.path.join(result_dir, folder_name))
        os.makedirs(result_dir, exist_ok=True)
        time = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        return os.path.join(result_dir, f"{time}.jsonl")

    def _init_result_path(self, folder_name: str | None = None) -> None:
        if folder_name is None:
            folder_name = "infer_result"

        if self.result_path is not None:
            # check result_path is a jsonl file
            if not self.result_path.endswith(".jsonl"):
                raise ValueError(f"[EvalSwift++] result_path {self.result_path} is not a jsonl file")
            # check result_path file exists
            if not os.path.exists(self.result_path):
                logger.info(f"[EvalSwift++] auto create result_path {self.result_path}")
                os.makedirs(os.path.dirname(self.result_path), exist_ok=True)

            self.result_path = to_abspath(self.result_path)
            return
        # By default, a result_path file is automatically created
        # when a validation or evaluation dataset is present.
        if self._val_dataset_exists or getattr(self, "eval_dataset", None):
            self.result_path = self._get_result_path(folder_name)
            logger.info(f"args.result_path: {self.result_path}")

    def _init_stream(self) -> None:
        self.eval_human = not self._val_dataset_exists
        logger.info(f"Setting args.eval_human: {self.eval_human}")
        if self.stream is None:  # type: ignore
            self.stream = self.eval_human
        if self.stream and self.num_beams != 1:
            self.stream = False
            logger.info("Setting args.stream: False")

    def _init_ddp(self) -> None:
        if not is_dist():
            return
        eval_human = getattr(self, "eval_human", False)
        assert not eval_human and not self.stream, (
            "In DDP scenarios, interactive interfaces and streaming output are not supported."
            f"args.eval_human: {eval_human}, args.stream: {self.stream}"
        )
        self._init_device()
        init_process_group(backend=self.ddp_backend, timeout=self.ddp_timeout)

    def __post_init__(self) -> None:
        if self.infer_backend == "pt":
            self.infer_backend = "transformers"  # compat swift3.x
            logger.warning("args.infer_backend: `pt` is deprecated, please use args.infer_backend: `transformers`.")
        BaseArguments.__post_init__(self)
        VllmArguments.__post_init__(self)

        self.vllm_use_async_engine = False
        logger.info("[EvalSwift++] infer do not support async engine, set vllm_use_async_engine to False")

        self._init_result_path()
        self._init_ddp()
