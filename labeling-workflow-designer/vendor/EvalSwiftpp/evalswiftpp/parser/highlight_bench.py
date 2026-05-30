from typing import List

from evalswiftpp.parser.answer_parsing import AnswerParsing
from evalswiftpp.registry import ANSWER_PARSER_REGISTRY, AnswerParsers


@ANSWER_PARSER_REGISTRY.register(name=AnswerParsers.highlight_bench_parser)
class HighlightBenchAnswerParser:
    def __call__(self, text: str) -> List[List[float]]:
        parsed = AnswerParsing(text).strip_think_blocks().extract_answer_block()
        ranges = parsed.parse_time_ranges(allow_hyphen=True, allow_to=True, allow_angle_seconds=True, max_ranges=3)
        if ranges:
            return [[start, end] for start, end in ranges]

        ts = parsed.find_single_angle_second()
        if ts is not None:
            return [[ts, ts + 20.0]]

        return [[-1, -1]]
