import json
from typing import Any, Dict, List, Tuple

from swift.utils import get_logger

from evalswiftpp.datasetpp.base import BaseDatasetPP
from evalswiftpp.registry import DATASET_REGISTRY, AnswerParsers, DataSets
from evalswiftpp.vl_utils.extract_frames import batch_extract_frames

logger = get_logger()

SUBDATASETS = [
    ("activitynet-timelens.json", "activitynet"),
    ("charades-timelens.json", "charades"),
    ("qvhighlights-timelens.json", "qvhighlights"),
]


def _iou(span1: Tuple[float, float], span2: Tuple[float, float]) -> float:
    s1, e1 = span1
    s2, e2 = span2
    if s1 >= e1 or s2 >= e2:
        return 0.0
    inter_start = max(s1, s2)
    inter_end = min(e1, e2)
    if inter_start >= inter_end:
        return 0.0
    intersection = inter_end - inter_start
    union = (e1 - s1) + (e2 - s2) - intersection
    return intersection / union if union > 0 else 0.0


@DATASET_REGISTRY.register(name=DataSets.timelens_bench)
class TimeLensBench(BaseDatasetPP):
    """TimeLens-Bench: Temporal Grounding evaluation dataset.

    Requires --dataset_dir pointing to the TimeLens-Bench root directory containing:
      - activitynet-timelens.json, charades-timelens.json, qvhighlights-timelens.json
      - videos/{activitynet,charades,qvhighlights}/*.mp4
    """

    dataset_name = DataSets.timelens_bench
    answer_parser = AnswerParsers.timelens_bench_parser

    dataset_dir_env_key = "TIMELENS_BENCH_DATASET_DIR"
    user_prompt_env_key = "TIMELENS_BENCH_USER_PROMPT"
    input_mode_env_key = "TIMELENS_BENCH_INPUT_MODE"
    sample_fps_env_key = "TIMELENS_BENCH_SAMPLE_FPS"
    resize_env_key = "TIMELENS_BENCH_RESIZE"
    use_audio_env_key = "TIMELENS_BENCH_USE_AUDIO"

    def build_dataset(self) -> List[Dict[str, Any]]:
        dataset_dir = self.get_dataset_dir()
        input_mode = self.get_input_mode()
        sample_fps = self.get_sample_fps()
        resize = self.get_resize()
        use_audio = self.get_use_audio()
        frame_cache_dir = self.get_frame_cache_dir(self.dataset_name)

        self.dataset = []

        all_samples: List[Tuple[str, str, List[float], str]] = []
        counts: Dict[str, Tuple[int, int]] = {ds_name: (0, 0) for _, ds_name in SUBDATASETS}
        for anno_file, ds_name in SUBDATASETS:
            anno_path = dataset_dir / anno_file
            video_root = dataset_dir / "videos" / ds_name

            if not anno_path.exists():
                logger.warning(f"Annotation file not found, skipping: {anno_path}")
                continue

            with open(anno_path, "r") as f:
                raw_annos = json.load(f)

            for vid, raw_anno in raw_annos.items():
                video_path = video_root / (vid + ".mp4")
                if not video_path.exists():
                    count, skipped = counts.get(ds_name, (0, 0))
                    counts[ds_name] = (count, skipped + 1)
                    continue

                for span, query in zip(raw_anno["spans"], raw_anno["queries"], strict=False):
                    all_samples.append((ds_name, str(video_path), span, query))

        cache_results = {}
        if input_mode == "image":
            unique_videos = list({video_path for _, video_path, _, _ in all_samples})
            cache_results = batch_extract_frames(
                video_paths=unique_videos,
                cache_dir=frame_cache_dir,
                sample_fps=sample_fps,
                resize=resize,
            )

        for ds_name, video_path, span, query in all_samples:
            count, skipped = counts.get(ds_name, (0, 0))

            pp_meta = {
                "gt_span": span,
                "gt_dataset": ds_name,
            }

            build_user_prompt_kwargs = {"query": query}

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
                counts[ds_name] = (count + 1, skipped)
            else:
                cached = cache_results.get(video_path)
                if not cached:
                    counts[ds_name] = (count, skipped + 1)
                    continue

                frame_paths, frame_ts = cached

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
                counts[ds_name] = (count + 1, skipped)

        for ds_name, (count, skipped) in counts.items():
            logger.info(
                f"[EvalSwift++] TimeLens [{ds_name}]: {count} samples loaded, "
                f"{skipped} videos missing/failed (mode={input_mode})"
            )

        logger.info(f"[EvalSwift++] TimeLens total: {len(self.dataset)} samples (mode={input_mode})")
        return self.dataset

    def calc_metric(self, data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Group by sub-dataset
        by_dataset: Dict[str, List[Dict[str, Any]]] = {}
        for data in data_list:
            pp = data.get("pp_meta", {})
            ds = pp.get("gt_dataset") or data.get("gt_dataset") or "unknown"
            by_dataset.setdefault(ds, []).append(data)

        all_metrics: Dict[str, Any] = {}
        for ds_name, items in sorted(by_dataset.items()):
            ious: List[float] = []
            truncated_count = 0

            for data in items:
                pred_window, is_truncated = self.parse_answer(data.get("response", ""))

                if is_truncated:
                    truncated_count += 1

                pp = data.get("pp_meta", {})
                gt_span = pp.get("gt_span") or data.get("gt_span") or (-100.0, -100.0)

                ious.append(_iou(pred_window, tuple(gt_span)))

            n = len(items)
            recall = {}
            for threshold in [0.3, 0.5, 0.7]:
                recall[f"R@{threshold}"] = round(sum(1 for i in ious if i >= threshold) * 100 / n, 2) if n > 0 else 0
            miou = round(sum(ious) * 100 / n, 2) if n > 0 else 0

            all_metrics[ds_name] = {
                "total": n,
                "truncated": truncated_count,
                "truncated_pct": round(truncated_count * 100 / n, 2) if n > 0 else 0,
                **recall,
                "mIoU": miou,
            }

        return all_metrics
