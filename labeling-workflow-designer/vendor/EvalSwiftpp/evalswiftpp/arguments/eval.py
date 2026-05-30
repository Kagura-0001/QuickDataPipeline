import os
import tempfile
import time
from dataclasses import dataclass

from swift.utils import get_logger

import evalswiftpp.datasetpp
import evalswiftpp.parser  # noqa: F401
from evalswiftpp.arguments.infer import InferArguments
from evalswiftpp.datasetpp import BaseDatasetPP
from evalswiftpp.registry import DATASET_REGISTRY

logger = get_logger()


EVAL_CACHE_DIR = os.environ.get("EVALSWIFTPP_CACHE_DIR", ".evalswiftpp_cache")
logger.info(
    f"[EvalSwift++] Using eval cache dir: {EVAL_CACHE_DIR}, you can set EVALSWIFTPP_CACHE_DIR env var to customize this path."
)


@dataclass
class EvalArguments(InferArguments):
    dataset_pp: str = ""
    dataset_dir: str = ""
    use_evalswiftpp_cache: bool = True
    answer_parser: str = ""

    def _init_result_path(self, folder_name: str | None = None) -> None:
        if folder_name is None:
            folder_name = "eval_result"
        super()._init_result_path(folder_name)

    def __post_init__(self) -> None:
        # Check if the user intends to use the dataset_pp pipeline.
        has_dataset_pp = bool(self.dataset_pp)
        user_provided_val_dataset = getattr(self, "val_dataset", None)

        if has_dataset_pp and not user_provided_val_dataset:
            self.val_dataset = ["dummy_placeholder_to_bypass_swift_check"]

        super().__post_init__()

        if has_dataset_pp:
            # We build the dataset AFTER super().__post_init__()
            # because the parent class (InferArguments) loads the external_plugins
            # which register custom dataset_pp classes into DATASET_REGISTRY.
            if not user_provided_val_dataset:
                # Reset the placeholder to allow our logic to build and assign the real jsonl file
                self.val_dataset = None  # type: ignore
                self._pre_build_dataset()
            else:
                logger.info("[EvalSwift++] Detected user-provided val_dataset, skip dataset_pp pre-build.")

            self.eval_human = False
            self.metric = "custom"

    def _pre_build_dataset(self) -> None:
        """Build dataset plugin output to a local cache jsonl, then inject into val_dataset
        so swift's standard data loading path picks it up without any monkey-patching.

        Only LOCAL_RANK=0 performs the actual build (frame extraction, etc.).
        Other ranks wait for the cache jsonl to appear on disk."""
        cache_dir = os.path.join(EVAL_CACHE_DIR, self.dataset_pp)
        os.makedirs(cache_dir, exist_ok=True)

        dataset_pp: BaseDatasetPP = DATASET_REGISTRY.get(self.dataset_pp)(self)
        cache_stem = dataset_pp.get_dataset_cache_stem()
        cache_jsonl = os.path.abspath(os.path.join(cache_dir, f"{cache_stem}.jsonl"))
        local_rank = int(os.environ.get("LOCAL_RANK", 0))

        # If we are strictly not using cache, every rank should try to remove the stale cache early
        # This guarantees rank != 0 won't see an old file and prematurely exit the wait loop
        if not self.use_evalswiftpp_cache and os.path.exists(cache_jsonl):
            print(f"[EvalSwift++] Rank {local_rank} found existing cache, try to remove: {cache_jsonl}")
            try:
                os.remove(cache_jsonl)
            except OSError:
                pass  # Ignore if another rank already deleted it

        if self.use_evalswiftpp_cache and os.path.exists(cache_jsonl):
            logger.info(f"[EvalSwift++] Using cached dataset: {cache_jsonl}")
        elif local_rank == 0:
            dataset_pp.build_dataset()

            # Atomic write: write to temp file then rename
            tmp_jsonl = tempfile.NamedTemporaryFile(dir=cache_dir, suffix=".jsonl", delete=False)
            tmp_jsonl.close()
            dataset_pp.save_dataset(tmp_jsonl.name)
            os.replace(tmp_jsonl.name, cache_jsonl)

            logger.info(f"[EvalSwift++] Dataset cached: {cache_jsonl} ({len(dataset_pp.dataset)} samples)")
        else:
            # Wait for rank 0 to finish building
            # use print to log, logger will not print rank != 0
            print(f"[EvalSwift++] Rank {local_rank} waiting for rank 0 to build dataset...")
            while not os.path.exists(cache_jsonl):
                time.sleep(1)
            print(f"[EvalSwift++] Rank {local_rank} dataset ready: {cache_jsonl}")

        # Inject into val_dataset so swift sees it natively
        self.val_dataset = cache_jsonl  # type: ignore
