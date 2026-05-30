from __future__ import annotations

import re

THINK_ANSWER_SYS_PROMPT = (
    "Output your reasoning process within the <think> and </think> tags.\n"
    "Your reasoning must be grounded in visual evidence from the video. Whenever you mention an object, person, "
    "or specific visual element that is relevant to the question, attach its visual grounding in the following "
    "format:\n"
    "<obj>object_name</obj><box>bounding_box</box> at <t>time_in_seconds</t>s.\n"
    "During reasoning, adaptively decide whether additional visual observation is needed. If the currently "
    "observed evidence is insufficient, ambiguous, or requires a closer inspection of a specific video segment, "
    "you may request additional visual information by outputting:\n"
    '<grounding>{"temporal_segment": [t0, t1], "sampling_strategy": "medium"}</grounding>\n'
    "Here, t0 and t1 are the start and end times in integer seconds within the full video. The value of "
    'sampling_strategy must be one of ["coarse", "medium", "fine"]. Choose the sampling strategy '
    'adaptively according to the difficulty of the segment: use "coarse" for broad context, "medium" for '
    'normal inspection, and "fine" for detailed or ambiguous visual evidence.\n'
    "Do not call the grounding tool unnecessarily. If the available visual evidence is already sufficient to "
    "answer the question confidently, directly integrate the observed clues and provide the answer.\n"
    "Once you have gathered enough visual evidence and can determine the correct answer, output the correct "
    "option letter within the <answer> and </answer> tags."
)


VIDEO_O3_GENERIC_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question based on the provided video.\n" + THINK_ANSWER_SYS_PROMPT
)


VIDEO_O3_MC_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's multiple-choice question based on the provided video.\n"
    + THINK_ANSWER_SYS_PROMPT
    + "The following is a example of the thinking process and the final answer:\n"
    + " - When you want to examine a specific clue segment of a video more closely, produce exactly: "
    + "'<think>your thinking process here</think>\n"
    + '<grounding>{"temporal_segment": [START_TIMESTAMP, END_TIMESTAMP], "sampling_strategy": '
    + '"medium"}</grounding>\n\'.\n'
    + " - When you believe the current information is sufficient to give an answer, produce exactly: "
    + "'<think>your thinking process here</think>\n<answer>Option Letter</answer>\n'."
)


def is_multiple_choice_prompt(text: str) -> bool:
    lowered = text.lower()
    if "options:" in lowered or "option:" in lowered:
        return True
    return bool(re.search(r"(?m)^\s*[A-D][\.\):]\s+", text))


def wrap_initial_user_prompt(text: str) -> str:
    if "<video>" in text:
        return text
    return f"Here is the original full video (Observation 0):\n<video>\n{text}"


def build_observation_message(
    observation_idx: int,
    start_sec: float,
    end_sec: float,
    sampling_strategy: str,
    timestamps: list[float],
) -> str:
    lines = [
        f"After the above Action {observation_idx}, here is the refined video clip (Observation {observation_idx}):"
    ]
    for i, ts in enumerate(timestamps):
        lines.append(f"Frame {i + 1} at {ts:.1f}s: <image>")
    if not timestamps:
        lines.append(f"Frame 1 at {start_sec:.1f}s: <image>")
    lines.append(
        "Continue your reasoning process inside <think> and </think>. If needed, you can keep selecting temporal "
        "segments from the original video by outputting <grounding> and </grounding> as before. Once you are ready "
        "to provide the final answer, put it inside <answer> and </answer>."
    )
    return "\n".join(lines)
