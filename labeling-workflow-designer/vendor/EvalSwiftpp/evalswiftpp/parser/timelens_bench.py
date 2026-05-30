from typing import Tuple

from evalswiftpp.parser.answer_parsing import AnswerParsing
from evalswiftpp.registry import ANSWER_PARSER_REGISTRY, AnswerParsers


@ANSWER_PARSER_REGISTRY.register(name=AnswerParsers.timelens_bench_parser)
class TimeLensBenchAnswerParser:
    def __call__(self, text: str) -> Tuple[Tuple[float, float], bool]:
        parsed = AnswerParsing(text).strip_think_blocks().extract_answer_block()

        timestamps = parsed.parse_time_ranges(allow_hyphen=True, allow_to=True, allow_angle_seconds=True, max_ranges=3)

        if len(timestamps) > 1:
            timestamps = timestamps[:1]
        elif len(timestamps) == 0:
            timestamps = [(-100.0, -100.0)]

        return timestamps[0], parsed.is_truncated
