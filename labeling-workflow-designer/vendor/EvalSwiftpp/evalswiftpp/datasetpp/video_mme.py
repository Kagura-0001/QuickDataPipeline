import ast
import csv
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pysrt
from swift.utils import get_logger

from evalswiftpp.datasetpp.base import BaseDatasetPP
from evalswiftpp.registry import DATASET_REGISTRY, AnswerParsers, DataSets
from evalswiftpp.vl_utils.extract_frames import batch_extract_frames

logger = get_logger()


def _load_and_format_srt(srt_path: str | Path, max_chars: int = 12000) -> str:
    """Read an SRT file using pysrt, clean up formatting, and return concatenated text."""
    if not os.path.exists(srt_path):
        return ""

    try:
        subs = pysrt.open(srt_path, encoding="utf-8")
    except Exception:
        try:
            subs = pysrt.open(srt_path)  # Fallback to auto-detect encoding (often handled by chardet)
        except Exception as e:
            logger.warning(f"[EvalSwift++] Failed to parse SRT file {srt_path}: {e}")
            return ""

    text_blocks: List[str] = []
    for sub in subs:
        if not sub.text:
            continue

        # Clean HTML tags and specific subtitle markers like \N
        clean_text = re.sub(r"<[^>]+>", "", sub.text).replace("\\N", " ").replace("\n", " ").strip()
        if not clean_text:
            continue

        # Avoid perfectly duplicate sequential lines with the same text
        if text_blocks and text_blocks[-1] == clean_text:
            continue

        text_blocks.append(clean_text)

    text = "\n".join(text_blocks).strip()
    return text[:max_chars]


@DATASET_REGISTRY.register(name=DataSets.video_mme)
class VideoMME(BaseDatasetPP):
    """VideoMME evaluation dataset.

    Per-dataset env vars (override globals):
      - VIDEO_MME_DATASET_DIR: root directory (contains Video-MME.tsv, subtitle/)
      - VIDEO_MME_USER_PROMPT: prompt txt path (with or without {asr})
      - VIDEO_MME_INPUT_MODE: "video" | "image"
      - VIDEO_MME_SAMPLE_FPS: frame extraction FPS
      - VIDEO_MME_RESIZE: frame resize "WxH" or empty
      - VIDEO_MME_USE_AUDIO: attach mp4 audio track (True/False)
      - VIDEO_MME_ASR_MAX_CHARS: ASR (subtitle) truncation length
    """

    dataset_name = DataSets.video_mme
    answer_parser = AnswerParsers.video_mme_parser

    dataset_dir_env_key = "VIDEO_MME_DATASET_DIR"
    user_prompt_env_key = "VIDEO_MME_USER_PROMPT"
    input_mode_env_key = "VIDEO_MME_INPUT_MODE"
    sample_fps_env_key = "VIDEO_MME_SAMPLE_FPS"
    resize_env_key = "VIDEO_MME_RESIZE"
    use_audio_env_key = "VIDEO_MME_USE_AUDIO"

    def build_dataset(self) -> List[Dict[str, Any]]:
        dataset_dir = self.get_dataset_dir()
        input_mode = self.get_input_mode()
        sample_fps = self.get_sample_fps()
        resize = self.get_resize()
        use_audio = self.get_use_audio()
        frame_cache_dir = self.get_frame_cache_dir(self.dataset_name)
        asr_max_chars = int(os.environ.get("VIDEO_MME_ASR_MAX_CHARS", "12000"))

        # Determine if we even need ASR to save processing time
        prompt_template = self.get_user_prompt_template()
        need_asr = "{asr}" in prompt_template

        self.dataset = []

        # Load TSV rows
        tsv_path = dataset_dir / "Video-MME.tsv"
        if not tsv_path.exists():
            raise FileNotFoundError(f"[EvalSwift++] VideoMME data file not found: {tsv_path}")
        with open(tsv_path, "r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))

        # Collect valid items
        all_items: List[Tuple[Dict[str, Any], str, List[str], str, str, str]] = []
        skipped_missing_video = 0
        for row in rows:
            video = str(row.get("video") or row.get("videoID") or row.get("video_id") or "").strip()
            video_path = str(row.get("video_path") or "").strip()
            if video_path and not os.path.isabs(video_path):
                video_path = str(dataset_dir / video_path)
            if not video_path or not os.path.exists(video_path):
                skipped_missing_video += 1
                continue

            # Figure out subtitle path
            subtitle_path = str(row.get("subtitle_path") or "").strip()
            if subtitle_path:
                if not os.path.isabs(subtitle_path):
                    subtitle_path = str(dataset_dir / subtitle_path)
            else:
                subtitle_path = str(dataset_dir / "subtitle" / f"{video}.srt")

            asr_info = ""
            if need_asr:
                asr_info = _load_and_format_srt(subtitle_path, max_chars=asr_max_chars)

            if not asr_info:
                asr_info = "No ASR info available."

            raw_candidates = str(row.get("candidates") or "[]").strip()
            try:
                candidates = ast.literal_eval(raw_candidates)
                if not isinstance(candidates, list):
                    candidates = []
            except Exception:
                logger.warning(
                    f"[EvalSwift++] Invalid candidates field for video {video}: {raw_candidates!r}; skipping."
                )
                continue

            choice = "\n".join(map(str, candidates))
            answer = str(row.get("answer") or "").strip().upper()

            all_items.append((row, video_path, candidates, choice, answer, asr_info))

        cache_results: Dict[str, Tuple[List[str], List[float]]] = {}
        if input_mode == "image":
            unique_videos = list({video_path for _, video_path, _, _, _, _ in all_items})
            cache_results = batch_extract_frames(
                video_paths=unique_videos,
                cache_dir=frame_cache_dir,
                sample_fps=sample_fps,
                resize=resize,
            )

        skipped_frames = 0
        for row, video_path, candidates, choice, answer, asr_info in all_items:
            pp_meta = {
                "gt_answer": answer,
                "gt_candidates": candidates,
                "gt_index": str(row.get("index") or "").strip(),
                "gt_video": str(row.get("video") or "").strip(),
                "gt_duration": str(row.get("duration") or "").strip(),
                "gt_domain": str(row.get("domain") or "").strip(),
                "gt_sub_category": str(row.get("sub_category") or "").strip(),
                "gt_task_type": str(row.get("task_type") or "").strip(),
            }

            build_user_prompt_kwargs = {
                "question": str(row.get("question") or "").strip(),
                "choice": choice,
                "asr": asr_info,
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
            else:
                cached = cache_results.get(video_path)
                if not cached:
                    skipped_frames += 1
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

        logger.info(
            f"[EvalSwift++] VideoMME loaded {len(self.dataset)} samples from {tsv_path}; "
            f"skipped {skipped_missing_video} missing videos, {skipped_frames} frame failures "
            f"(mode={input_mode})"
        )
        return self.dataset

    def calc_metric(self, data_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        metrics: Dict[str, Any] = {}
        eval_groups: Dict[str, List[Dict[str, Any]]] = {"overall": data_list}

        dimensions = {
            "duration": "gt_duration",
            "domain": "gt_domain",
            "sub_category": "gt_sub_category",
            "task_type": "gt_task_type",
        }
        for dim_name, field in dimensions.items():
            groups: Dict[str, List[Dict[str, Any]]] = {}
            for data in data_list:
                pp_meta = data.get("pp_meta", {})
                value = str(pp_meta.get(field) or data.get(field) or "unknown").strip()
                groups.setdefault(value, []).append(data)
            for value, items in sorted(groups.items()):
                eval_groups[f"{dim_name}/{value}"] = items

        for group_name, items in eval_groups.items():
            total = len(items)
            valid = 0
            correct = 0
            for item in items:
                pp_meta = item.get("pp_meta", {})
                candidates = pp_meta.get("gt_candidates") or item.get("gt_candidates") or []

                pred = self.parse_answer(item.get("response", ""), candidates=candidates)
                gold = str(pp_meta.get("gt_answer") or item.get("gt_answer") or "").strip()
                if pred:
                    valid += 1
                if pred and gold and pred == gold:
                    correct += 1

            metrics[group_name] = {
                "total": total,
                "valid": valid,
                "acc": round(correct * 100 / total, 2) if total > 0 else 0,
                "valid_acc": round(correct * 100 / valid, 2) if valid > 0 else 0,
            }

        return metrics
