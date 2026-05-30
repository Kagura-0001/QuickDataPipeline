import json
import os
from typing import Any, Dict, List, Tuple

from swift.utils import get_logger

from evalswiftpp.datasetpp.base import BaseDatasetPP
from evalswiftpp.registry import DATASET_REGISTRY, AnswerParsers, DataSets
from evalswiftpp.vl_utils.extract_frames import batch_extract_frames

logger = get_logger()

BENCHMARKS = [
    ("human_bench/Test/highlight_testset_0812_v1_human.json", "human_bench"),
    ("gemini_bench/Test/highlight_testset_05_gemini.json", "gemini_bench"),
]


def _temporal_iou_iop_iog(
    pred: List[List[float]],
    gt: List[List[float]],
) -> Tuple[float, float, float]:
    """Compute IoU, IoP (intersection/pred_area), IoG (intersection/gt_area) for multi-window."""
    pred_area = sum(max(0, e - s) for s, e in pred)
    gt_area = sum(max(0, e - s) for s, e in gt)

    inter = 0.0
    for ps, pe in pred:
        for gs, ge in gt:
            inter += max(0, min(pe, ge) - max(ps, gs))

    union = pred_area + gt_area - inter
    iou = inter / union if union > 0 else 0.0
    iop = inter / pred_area if pred_area > 0 else 0.0
    iog = inter / gt_area if gt_area > 0 else 0.0
    return iou, iop, iog


@DATASET_REGISTRY.register(name=DataSets.highlight_bench)
class HighlightBench(BaseDatasetPP):
    """Highlight benchmark evaluation dataset (human_bench / gemini_bench).

    Per-dataset env vars (override globals):
      - HIGHLIGHT_BENCH_DATASET_DIR: root directory
      - HIGHLIGHT_BENCH_USER_PROMPT: prompt template
      - HIGHLIGHT_BENCH_INPUT_MODE: "video" | "image"
      - HIGHLIGHT_BENCH_SAMPLE_FPS: frame extraction FPS
      - HIGHLIGHT_BENCH_RESIZE: frame resize "WxH" or empty
      - HIGHLIGHT_BENCH_USE_AUDIO: attach mp4 audio track (True/False)
    """

    dataset_name = DataSets.highlight_bench
    answer_parser = AnswerParsers.highlight_bench_parser

    dataset_dir_env_key = "HIGHLIGHT_BENCH_DATASET_DIR"
    user_prompt_env_key = "HIGHLIGHT_BENCH_USER_PROMPT"
    input_mode_env_key = "HIGHLIGHT_BENCH_INPUT_MODE"
    sample_fps_env_key = "HIGHLIGHT_BENCH_SAMPLE_FPS"
    resize_env_key = "HIGHLIGHT_BENCH_RESIZE"
    use_audio_env_key = "HIGHLIGHT_BENCH_USE_AUDIO"

    def build_dataset(self) -> List[Dict[str, Any]]:
        dataset_dir = self.get_dataset_dir()
        input_mode = self.get_input_mode()
        sample_fps = self.get_sample_fps()
        resize = self.get_resize()
        use_audio = self.get_use_audio()
        frame_cache_dir = self.get_frame_cache_dir(self.dataset_name)

        self.dataset = []

        # Collect all annotation items across benchmarks
        all_items: List[Tuple[Dict[str, Any], str]] = []  # (item, bench_name)
        for json_rel, bench_name in BENCHMARKS:
            anno_path = dataset_dir / json_rel
            if not anno_path.exists():
                logger.warning(f"[EvalSwift++] Highlight bench annotation not found, skipping: {anno_path}")
                continue

            with open(anno_path, "r", encoding="utf-8") as f:
                annotations = json.load(f)

            for item in annotations:
                video_path = item.get("video_path", "")
                if not video_path or not os.path.exists(video_path):
                    continue
                all_items.append((item, bench_name))

        cache_results = {}
        if input_mode == "image":
            # Pre-cache frames in parallel with progress bar
            unique_videos = list({item.get("video_path", "") for item, _ in all_items})
            cache_results = batch_extract_frames(
                video_paths=unique_videos,
                cache_dir=frame_cache_dir,
                sample_fps=sample_fps,
                resize=resize,
            )

        # Build dataset entries
        bench_counts: Dict[str, Tuple[int, int]] = {}  # bench -> (count, skipped)
        for item, bench_name in all_items:
            count, skipped = bench_counts.get(bench_name, (0, 0))

            video_path = item.get("video_path", "")

            anno = item.get("annos", [{}])
            if isinstance(anno, list) and len(anno) > 0:
                anno = anno[0]
            elif not isinstance(anno, dict):
                anno = {}
            if not anno or "window" not in anno:
                logger.warning(
                    f"[EvalSwift++] Highlight bench annotation not found or invalid for video {video_path}, skipping. anno: {anno}"
                )
                bench_counts[bench_name] = (count, skipped + 1)
                continue

            pp_meta = {
                "gt_window": anno.get("window", []),
                "gt_bench": bench_name,
                "gt_id": item.get("id", ""),
                "gt_duration": item.get("duration", 0),
            }

            build_user_prompt_kwargs = {
                "asr_info": item.get("asr_info") or "No ASR info available.",
                "meta_info": "; ".join([f"{k}: {v}" for k, v in item.get("meta_info", {}).items()])
                or "No meta info available.",
                "room_type": item.get("room_type", "unknown"),
            }

            if input_mode == "video":
                prompt = self.build_user_prompt(prompt_replacements=None, **build_user_prompt_kwargs)

                item = {
                    "messages": [{"role": "user", "content": prompt}],
                    "videos": [video_path],
                    "pp_meta": pp_meta,
                }
                if use_audio:
                    item["audios"] = [video_path]
                self.dataset.append(item)
                bench_counts[bench_name] = (count + 1, skipped)
            else:
                cached = cache_results.get(video_path)
                if not cached:
                    bench_counts[bench_name] = (count, skipped + 1)
                    continue

                frame_paths, frame_ts = cached

                # Build interleaved content: <ts><image><ts><image>...prompt
                image_token_content = "".join(f"<{ts:.1f} seconds><image>" for ts in frame_ts)
                prompt = self.build_user_prompt(
                    prompt_replacements={"<video>": image_token_content},
                    **build_user_prompt_kwargs,
                )

                item = {
                    "messages": [{"role": "user", "content": prompt}],
                    "images": frame_paths,
                    "pp_meta": pp_meta,
                }
                if use_audio:
                    item["audios"] = [video_path]
                self.dataset.append(item)
                bench_counts[bench_name] = (count + 1, skipped)

        for bench_name, (count, skipped) in sorted(bench_counts.items()):
            logger.info(
                f"[EvalSwift++] Highlight [{bench_name}]: {count} samples loaded, "
                f"{skipped} videos missing/failed (mode={input_mode})"
            )

        logger.info(f"[EvalSwift++] Highlight total: {len(self.dataset)} samples (mode={input_mode})")
        return self.dataset

    def calc_metric(self, data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        by_bench: Dict[str, List[Dict[str, Any]]] = {}
        for data in data_list:
            pp = data.get("pp_meta", {})
            bench = pp.get("gt_bench") or data.get("gt_bench") or "unknown"
            by_bench.setdefault(bench, []).append(data)

        all_metrics: Dict[str, Any] = {}
        for bench_name, items in sorted(by_bench.items()):
            ious: List[float] = []
            iops: List[float] = []
            iogs: List[float] = []

            for data in items:
                response = data.get("response", "")
                pred_windows = self.parse_answer(response)
                pp = data.get("pp_meta", {})
                gt_window = pp.get("gt_window") or data.get("gt_window") or []

                if gt_window and pred_windows != [[-1, -1]]:
                    iou, iop, iog = _temporal_iou_iop_iog(pred_windows, gt_window)
                else:
                    iou, iop, iog = 0.0, 0.0, 0.0

                ious.append(iou)
                iops.append(iop)
                iogs.append(iog)

            n = len(items)
            recall = {}
            for threshold in [0.3, 0.5, 0.7]:
                recall[f"R@{threshold}"] = round(sum(1 for i in ious if i >= threshold) * 100 / n, 2) if n > 0 else 0

            all_metrics[bench_name] = {
                "total": n,
                "mIoU": round(sum(ious) * 100 / n, 2) if n > 0 else 0,
                "mIoP": round(sum(iops) * 100 / n, 2) if n > 0 else 0,
                "mIoG": round(sum(iogs) * 100 / n, 2) if n > 0 else 0,
                **recall,
            }

        return all_metrics
