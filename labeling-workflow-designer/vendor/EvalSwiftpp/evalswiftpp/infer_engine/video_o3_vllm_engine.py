from __future__ import annotations

import json
import math
import re
from copy import deepcopy
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

from swift.infer_engine import InferRequest, RequestConfig, VllmEngine
from swift.infer_engine.protocol import ChatCompletionResponse
from swift.metrics import Metric
from swift.utils import get_dist_setting, get_logger, is_dist
from tqdm import tqdm

from evalswiftpp.infer_engine.video_o3_prompt import (
    VIDEO_O3_GENERIC_SYSTEM_PROMPT,
    VIDEO_O3_MC_SYSTEM_PROMPT,
    build_observation_message,
    is_multiple_choice_prompt,
    wrap_initial_user_prompt,
)
from evalswiftpp.vl_utils.vision_process import fetch_video_frames

logger = get_logger()

_GROUNDING_RE = re.compile(r"<grounding>\s*(\{.*?\})\s*</grounding>", re.IGNORECASE | re.DOTALL)
_ANSWER_RE = re.compile(r"<answer>\s*.*?\s*</answer>", re.IGNORECASE | re.DOTALL)


class VideoO3VllmEngine(VllmEngine):
    def __init__(
        self,
        *args: Any,
        video_o3_max_rounds: int = 4,
        video_o3_sampling_fps_coarse: float = 0.5,
        video_o3_sampling_fps_medium: float = 2.0,
        video_o3_sampling_fps_fine: float = 4.0,
        video_o3_max_frames_per_round: int = 48,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.video_o3_max_rounds = video_o3_max_rounds
        self.video_o3_sampling_fps = {
            "coarse": video_o3_sampling_fps_coarse,
            "medium": video_o3_sampling_fps_medium,
            "fine": video_o3_sampling_fps_fine,
        }
        self.video_o3_max_frames_per_round = video_o3_max_frames_per_round

    def infer(
        self,
        infer_requests: List[Union[InferRequest, Dict[str, Any]]],
        request_config: Optional[RequestConfig] = None,
        metrics: Optional[List[Metric]] = None,
        *,
        use_tqdm: Optional[bool] = None,
        adapter_request: Any = None,
    ) -> List[Union[ChatCompletionResponse, Iterator[Any]]]:
        request_config = deepcopy(request_config or RequestConfig())
        if request_config.stream:
            raise ValueError("[EvalSwift++] `video_o3_vllm` does not support stream inference.")
        if "</grounding>" not in request_config.stop:
            request_config.stop.append("</grounding>")
        if use_tqdm is None:
            use_tqdm = len(infer_requests) > 1
        rank = get_dist_setting()[0]
        if is_dist() and rank % self.engine_args.tensor_parallel_size != 0:
            use_tqdm = False

        results: List[ChatCompletionResponse] = []
        prog_bar = tqdm(total=len(infer_requests), dynamic_ncols=True, disable=not use_tqdm)
        for raw_infer_request in infer_requests:
            infer_request = self._ensure_infer_request(raw_infer_request)
            result = self._infer_single_video_o3(
                infer_request,
                request_config=request_config,
                adapter_request=adapter_request,
                metrics=metrics,
            )
            if isinstance(raw_infer_request, dict):
                raw_infer_request["video_o3_trace_messages"] = deepcopy(infer_request.messages)
                raw_infer_request["video_o3_num_rounds"] = max(
                    1,
                    sum(1 for msg in infer_request.messages if msg.get("role") == "assistant"),
                )
                raw_infer_request["video_o3_num_observations"] = sum(
                    1
                    for msg in infer_request.messages
                    if msg.get("role") == "user" and "Observation " in str(msg.get("content", ""))
                )
                raw_infer_request["video_o3_used_grounding"] = raw_infer_request["video_o3_num_observations"] > 0
            results.append(result)
            prog_bar.update()
        prog_bar.close()
        return results

    @staticmethod
    def _ensure_infer_request(infer_request: Union[InferRequest, Dict[str, Any]]) -> InferRequest:
        if isinstance(infer_request, InferRequest):
            return infer_request
        allowed_keys = {"messages", "images", "audios", "videos", "tools", "objects", "chat_template_kwargs"}
        payload = {key: infer_request.get(key) for key in allowed_keys if key in infer_request}
        return InferRequest(**payload)

    def _infer_single_video_o3(
        self,
        infer_request: InferRequest,
        *,
        request_config: RequestConfig,
        adapter_request: Any,
        metrics: Optional[List[Metric]],
    ) -> ChatCompletionResponse:
        if not infer_request.videos:
            return super().infer(
                [infer_request],
                request_config=deepcopy(request_config),
                metrics=metrics,
                use_tqdm=False,
                adapter_request=adapter_request,
            )[0]

        working_request = deepcopy(infer_request)
        working_request.messages = self._prepare_initial_messages(working_request.messages)
        history_images = list(working_request.images)
        observation_idx = 1
        final_response: Optional[ChatCompletionResponse] = None

        for round_idx in range(self.video_o3_max_rounds + 1):
            round_request = InferRequest(
                messages=deepcopy(working_request.messages),
                images=list(history_images),
                audios=list(working_request.audios),
                videos=list(working_request.videos),
                tools=deepcopy(working_request.tools),
                objects=deepcopy(working_request.objects),
                chat_template_kwargs=deepcopy(working_request.chat_template_kwargs),
            )
            response = super().infer(
                [round_request],
                request_config=deepcopy(request_config),
                metrics=None,
                use_tqdm=False,
                adapter_request=adapter_request,
            )[0]
            final_response = response
            response_text = response.choices[0].message.content or ""
            working_request.messages.append({"role": "assistant", "content": response_text})

            if _ANSWER_RE.search(response_text):
                break

            grounding_request = self._parse_grounding_request(response_text)
            if grounding_request is None:
                break
            if round_idx >= self.video_o3_max_rounds:
                break

            segment_images, timestamps, segment_info = self._extract_segment_images(
                working_request.videos[0],
                grounding_request["temporal_segment"],
                grounding_request["sampling_strategy"],
            )
            if not segment_images:
                logger.warning("[EvalSwift++] Video-o3 grounding request produced no frames: %s", grounding_request)
                break

            history_images.extend(segment_images)
            observation_message = build_observation_message(
                observation_idx=observation_idx,
                start_sec=segment_info[0],
                end_sec=segment_info[1],
                sampling_strategy=grounding_request["sampling_strategy"],
                timestamps=timestamps,
            )
            working_request.messages.append({"role": "user", "content": observation_message})
            observation_idx += 1

        assert final_response is not None
        if metrics is not None:
            self._update_metrics([final_response], metrics)
        infer_request.messages = deepcopy(working_request.messages)
        infer_request.images = history_images
        infer_request.videos = working_request.videos
        infer_request.audios = working_request.audios
        infer_request.tools = working_request.tools
        infer_request.objects = working_request.objects
        infer_request.chat_template_kwargs = working_request.chat_template_kwargs
        return final_response

    def _prepare_initial_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        new_messages = deepcopy(messages)
        user_idx = next((idx for idx, msg in enumerate(new_messages) if msg.get("role") == "user"), None)
        if user_idx is None:
            raise ValueError("[EvalSwift++] Video-o3 inference requires at least one user message.")

        user_content = self._extract_text_content(new_messages[user_idx].get("content", ""))
        if not any(msg.get("role") == "system" for msg in new_messages):
            system_prompt = (
                VIDEO_O3_MC_SYSTEM_PROMPT if is_multiple_choice_prompt(user_content) else VIDEO_O3_GENERIC_SYSTEM_PROMPT
            )
            new_messages.insert(0, {"role": "system", "content": system_prompt})
            user_idx += 1

        new_messages[user_idx]["content"] = wrap_initial_user_prompt(user_content)
        return new_messages

    @staticmethod
    def _extract_text_content(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
            return "".join(parts)
        return str(content)

    def _parse_grounding_request(self, response_text: str) -> Optional[Dict[str, Any]]:
        match = _GROUNDING_RE.search(response_text)
        if not match:
            return None
        grounding_content = match.group(1)
        try:
            payload = json.loads(grounding_content)
        except json.JSONDecodeError:
            try:
                payload = json.loads(grounding_content.replace("'", '"'))
            except json.JSONDecodeError:
                logger.warning("[EvalSwift++] Failed to parse grounding payload: %s", grounding_content)
                return None

        segment = payload.get("temporal_segment")
        if not isinstance(segment, list) or len(segment) != 2:
            return None

        try:
            start_sec = float(segment[0])
            end_sec = float(segment[1])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(start_sec) or not math.isfinite(end_sec):
            return None

        if end_sec < start_sec:
            start_sec, end_sec = end_sec, start_sec
        if end_sec - start_sec < 1.0:
            end_sec = start_sec + 1.0

        strategy = str(payload.get("sampling_strategy") or "medium").lower()
        if strategy not in self.video_o3_sampling_fps:
            strategy = "medium"
        return {"temporal_segment": [start_sec, end_sec], "sampling_strategy": strategy}

    def _extract_segment_images(
        self,
        video_path: str,
        temporal_segment: List[float],
        sampling_strategy: str,
    ) -> Tuple[List[Any], List[float], Tuple[float, float]]:
        start_sec = max(0.0, float(temporal_segment[0]))
        end_sec = max(start_sec + 0.1, float(temporal_segment[1]))
        fps = self.video_o3_sampling_fps[sampling_strategy]

        frames, metadata, _ = fetch_video_frames(
            {
                "video": video_path,
                "fps": fps,
                "video_start": start_sec,
                "video_end": end_sec,
            },
            video_backend="decord",
        )
        if not frames:
            return [], [], (start_sec, end_sec)

        frame_indices = list(metadata.get("frames_indices", []))
        video_fps = float(metadata.get("fps", 0.0))
        timestamps = (
            [round(start_sec + (frame_idx / video_fps), 1) for frame_idx in frame_indices] if video_fps > 0 else []
        )

        if self.video_o3_max_frames_per_round > 0 and len(frames) > self.video_o3_max_frames_per_round:
            kept_indices = self._subsample_indices(len(frames), self.video_o3_max_frames_per_round)
            frames = [frames[idx] for idx in kept_indices]
            timestamps = [timestamps[idx] for idx in kept_indices]
        if not timestamps:
            if len(frames) <= 1:
                timestamps = [round(start_sec, 1)]
            else:
                step = (end_sec - start_sec) / max(len(frames) - 1, 1)
                timestamps = [round(start_sec + i * step, 1) for i in range(len(frames))]

        return frames, timestamps, (start_sec, end_sec)

    @staticmethod
    def _subsample_indices(total: int, limit: int) -> List[int]:
        if total <= limit:
            return list(range(total))
        if limit <= 1:
            return [0]
        return [round(i * (total - 1) / (limit - 1)) for i in range(limit)]
