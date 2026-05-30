import json
import os
from typing import Any, Dict, List, Tuple

from swift.utils import get_logger
from tabulate import tabulate

logger = get_logger()


def resolve_prompt(prompt: str) -> str:
    """Return *prompt* itself, or its file contents if *prompt* points to an existing file."""
    if not prompt:
        return prompt
    if os.path.isfile(prompt):
        with open(prompt, "r", encoding="utf-8") as f:
            return f.read()
    return prompt


def make_image_cache_param_key(sample_fps: float, resize: Tuple[int, int] | None, jpeg_quality: int) -> str:
    """Build a cache key encoding all cache-varying params, e.g. ``raw_fps2.0_q95``."""
    r = f"{resize[0]}x{resize[1]}" if resize else "raw"
    return f"{r}_fps{sample_fps}_q{jpeg_quality}"


def print_metric_pretty(metrics: Dict[str, Any], dataset_pp: str) -> None:
    """Pretty-print evaluation metric as an ASCII table.

    Supports two shapes:
    - Nested: {sub_dataset: {metric: value, ...}, ...}  → multi-row table
    - Flat:   {metric: value, ...}                       → single-row table
    """
    logger.info(f"[EvalSwift++] Eval metrics:\n{json.dumps(metrics, indent=2, ensure_ascii=False)}")

    if not metrics:
        return

    # Auto-detect: if any value is a dict, treat as nested (sub-dataset → metrics)
    is_nested = any(isinstance(v, dict) for v in metrics.values())

    if not is_nested:
        # Flat metrics: single row, metric names as columns
        headers = list(metrics.keys())
        rows = [list(metrics.values())]
    else:
        # Nested: each key is a sub-dataset row
        all_keys: List[str] = []
        for v in metrics.values():
            if isinstance(v, dict):
                for k in v:
                    if k not in all_keys:
                        all_keys.append(k)
        headers = ["Dataset", *all_keys]
        rows = []
        for ds_name, ds_metrics in metrics.items():
            if isinstance(ds_metrics, dict):
                rows.append([ds_name] + [ds_metrics.get(k, "-") for k in all_keys])
            else:
                rows.append([ds_name] + [ds_metrics] + ["-"] * (len(all_keys) - 1))

    table = tabulate(rows, headers=headers, tablefmt="simple_outline", numalign="right", stralign="left")
    logger.info(f"\n[EvalSwift++] Evaluation Metrics — {dataset_pp}\n{table}")
