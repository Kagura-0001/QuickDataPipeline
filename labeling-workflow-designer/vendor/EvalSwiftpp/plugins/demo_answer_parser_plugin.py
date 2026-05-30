import re
from typing import List, Tuple

from evalswiftpp.parser.answer_parsing import AnswerParsing
from evalswiftpp.registry import ANSWER_PARSER_REGISTRY


@ANSWER_PARSER_REGISTRY.register(name="external_highlight_bench")
class ExternalHighlightBenchAnswerParser:
    BRACKET_CLOCK_RANGE_PATTERN = re.compile(r"\[\s*(\d{1,2}:\d{2}(?:\.\d+)?)\s*[,\-]\s*(\d{1,2}:\d{2}(?:\.\d+)?)\s*\]")
    TIMESTAMP_SECOND_RANGE_PATTERN = re.compile(
        r"\[\s*timestamp:\s*(\d+(?:\.\d+)?)\s*seconds\s*-\s*timestamp:\s*(\d+(?:\.\d+)?)\s*seconds\s*\]",
        flags=re.IGNORECASE,
    )

    @staticmethod
    def _find_bracket_clock_ranges(text: str) -> List[Tuple[float, float]]:
        ranges: List[Tuple[float, float]] = []
        for match in ExternalHighlightBenchAnswerParser.BRACKET_CLOCK_RANGE_PATTERN.finditer(text):
            start_time = AnswerParsing.parse_time_token(match.group(1))
            end_time = AnswerParsing.parse_time_token(match.group(2))
            if start_time < end_time:
                ranges.append((start_time, end_time))
        return ranges

    @staticmethod
    def _find_timestamp_second_ranges(text: str) -> List[Tuple[float, float]]:
        ranges: List[Tuple[float, float]] = []
        for match in ExternalHighlightBenchAnswerParser.TIMESTAMP_SECOND_RANGE_PATTERN.finditer(text):
            start_time = float(match.group(1))
            end_time = float(match.group(2))
            if start_time < end_time:
                ranges.append((start_time, end_time))
        return ranges

    @staticmethod
    def _merge_ranges(ranges: List[Tuple[float, float]]) -> List[List[float]]:
        return [[min(start for start, _ in ranges), max(end for _, end in ranges)]]

    def __call__(self, text: str) -> List[List[float]]:
        parsed = AnswerParsing(text).strip_think_blocks().extract_answer_block()
        cleaned_text = parsed.text

        ranges = self._find_bracket_clock_ranges(cleaned_text)
        if ranges:
            return self._merge_ranges(ranges)

        ranges = self._find_timestamp_second_ranges(cleaned_text)
        if ranges:
            return self._merge_ranges(ranges)

        ranges = parsed.parse_time_ranges(allow_hyphen=True, allow_to=True, allow_angle_seconds=True, max_ranges=3)
        if ranges:
            return self._merge_ranges(ranges)

        ts = parsed.find_single_angle_second()
        if ts is not None:
            return [[ts, ts + 20.0]]

        return [[-1, -1]]
