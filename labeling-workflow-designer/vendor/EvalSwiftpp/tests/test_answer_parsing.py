import sys
from argparse import Namespace
from pathlib import Path
from typing import List, Tuple

from swift.utils import import_external_file

import evalswiftpp.parser  # noqa: F401
from evalswiftpp.datasetpp.base import BaseDatasetPP
from evalswiftpp.datasetpp.highlight_bench import HighlightBench
from evalswiftpp.datasetpp.timelens_bench import TimeLensBench
from evalswiftpp.datasetpp.video_mme import VideoMME
from evalswiftpp.parser import AnswerParsing
from evalswiftpp.registry import ANSWER_PARSER_REGISTRY, AnswerParsers, DataSets

TEST_PLUGIN_PATH = Path(__file__).resolve().parents[1] / "plugins" / "demo_answer_parser_plugin.py"


def _import_test_answer_parser_plugin() -> None:
    sys.modules.pop("demo_answer_parser_plugin", None)
    import_external_file(str(TEST_PLUGIN_PATH))


class TestAnswerParsing:
    def test_extract_answer_and_ranges(self) -> None:
        parsed = AnswerParsing("prefix <answer>12秒-34秒</answer>").extract_answer_block()
        assert parsed.text == "12秒-34秒"
        assert parsed.parse_time_ranges(allow_hyphen=True, allow_to=False) == [(12.0, 34.0)]

    def test_tracks_truncated_think(self) -> None:
        parsed = AnswerParsing("<think>unfinished").strip_think_blocks()
        assert parsed.is_truncated is True
        assert parsed.text == ""

    def test_parse_time_token_supports_seconds_suffix(self) -> None:
        assert AnswerParsing.parse_time_token("12秒") == 12.0
        assert AnswerParsing.parse_time_token("12.5秒") == 12.5

    def test_parse_time_token_supports_clock_format(self) -> None:
        assert AnswerParsing.parse_time_token("01:23.5") == 83.5

    def test_strip_think_blocks_removes_balanced_block(self) -> None:
        parsed = AnswerParsing("<think>reasoning</think> 12 - 34").strip_think_blocks()
        assert parsed.text == " 12 - 34"
        assert parsed.is_truncated is False

    def test_strip_think_blocks_detects_unclosed_block(self) -> None:
        parsed = AnswerParsing("<think>unfinished").strip_think_blocks()
        assert parsed.text == ""
        assert parsed.is_truncated is True

    def test_strip_think_blocks_detects_stray_closing_tag(self) -> None:
        parsed = AnswerParsing("12 - 34 </think>").strip_think_blocks()
        assert parsed.text == ""
        assert parsed.is_truncated is True

    def test_find_single_angle_second_returns_last_match(self) -> None:
        parsed = AnswerParsing("<1 seconds> x <12.5 seconds>")
        assert parsed.find_single_angle_second() == 12.5


class TestAnswerParserPluginLoading:
    def teardown_method(self) -> None:
        ANSWER_PARSER_REGISTRY._obj_map.pop("external_highlight_bench", None)

    def test_load_answer_parser_plugin_registers_class(self) -> None:
        _import_test_answer_parser_plugin()
        parser_cls = ANSWER_PARSER_REGISTRY.get("external_highlight_bench")
        assert parser_cls.__name__ == "ExternalHighlightBenchAnswerParser"

    def test_without_manual_plugin_load_keeps_default_parser(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("12 - 34") == [[12.0, 34.0]]


class TestBaseDatasetAnswerParserResolution:
    class DummyDataset(BaseDatasetPP):
        dataset_name = DataSets.highlight_bench
        answer_parser = AnswerParsers.highlight_bench_parser

    def teardown_method(self) -> None:
        ANSWER_PARSER_REGISTRY._obj_map.pop("external_highlight_bench", None)

    def test_prefers_explicit_answer_parser(self) -> None:
        @ANSWER_PARSER_REGISTRY.register(name="external_highlight_bench")
        class ExternalHighlightBench:
            def __call__(self, _: str, **__: object) -> List[List[float]]:
                return [[90.0, 120.0]]

        dataset = self.DummyDataset(
            Namespace(dataset_pp=DataSets.highlight_bench, answer_parser="external_highlight_bench")
        )
        assert dataset.parse_answer("ignored") == [[90.0, 120.0]]

    def test_falls_back_to_dataset_answer_parser(self) -> None:
        dataset = self.DummyDataset(Namespace())
        assert dataset.parse_answer("12 - 34") == [[12.0, 34.0]]


class TestHighlightAnswerParsing:
    def teardown_method(self) -> None:
        ANSWER_PARSER_REGISTRY._obj_map.pop("external_highlight_bench", None)

    def test_parse_module_default_matches_dataset_default(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("12 - 34") == [[12.0, 34.0]]

    def test_parse_angle_seconds_range(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("<answer><12 seconds> - <34 seconds></answer>") == [[12.0, 34.0]]

    def test_parse_seconds_to_range(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("12 seconds to 34 seconds") == [[12.0, 34.0]]

    def test_parse_numeric_range(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("12 - 34") == [[12.0, 34.0]]

    def test_parse_chinese_seconds_range(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("12秒-34秒") == [[12.0, 34.0]]

    def test_parse_decimal_chinese_seconds_range(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("12.5秒-34.5秒") == [[12.5, 34.5]]

    def test_single_angle_second_fallback(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("<12 seconds>") == [[12.0, 32.0]]

    def test_invalid_range_returns_sentinel(self) -> None:
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench))
        assert bench.parse_answer("34 - 12") == [[-1, -1]]

    def test_dispatch_uses_external_answer_parser_when_selected(self) -> None:
        _import_test_answer_parser_plugin()
        bench = HighlightBench(Namespace(dataset_pp=DataSets.highlight_bench, answer_parser="external_highlight_bench"))
        assert bench.parse_answer("ignored") == [[-1, -1]]


class TestTimeLensAnswerParsing:
    def teardown_method(self) -> None:
        ANSWER_PARSER_REGISTRY._obj_map.pop("external_timelens_bench", None)

    def test_parse_module_default_matches_dataset_default(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("12 - 34") == ((12.0, 34.0), False)

    def test_parse_numeric_range(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("12 - 34") == ((12.0, 34.0), False)

    def test_parse_clock_range(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("01:02 - 01:10") == ((62.0, 70.0), False)

    def test_parse_chinese_seconds_range(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("12秒-34秒") == ((12.0, 34.0), False)

    def test_parse_decimal_chinese_seconds_range(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("12.5秒-34.5秒") == ((12.5, 34.5), False)

    def test_strip_balanced_think_and_parse(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("<think>reasoning</think> <answer>12 - 34</answer>") == ((12.0, 34.0), False)

    def test_detect_unclosed_think(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("<think>unfinished") == ((-100.0, -100.0), True)

    def test_detect_stray_closing_think(self) -> None:
        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench))
        assert bench.parse_answer("12 - 34 </think>") == ((-100.0, -100.0), True)

    def test_dispatch_uses_override_when_registered(self) -> None:
        @ANSWER_PARSER_REGISTRY.register(name="external_timelens_bench")
        class ExternalTimeLensBench:
            def __call__(self, _: str, **__: object) -> Tuple[Tuple[float, float], bool]:
                return (((5.0, 6.0)), True)

        bench = TimeLensBench(Namespace(dataset_pp=DataSets.timelens_bench, answer_parser="external_timelens_bench"))
        assert bench.parse_answer("12 - 34") == (((5.0, 6.0)), True)
        ANSWER_PARSER_REGISTRY._obj_map.pop("external_timelens_bench", None)


class TestVideoMMEAnswerParsing:
    def test_parse_module_default_matches_dataset_default(self) -> None:
        bench = VideoMME(Namespace(dataset_pp=DataSets.video_mme))
        assert bench.parse_answer("A") == "A"

    def test_parse_parenthesized_letter(self) -> None:
        bench = VideoMME(Namespace(dataset_pp=DataSets.video_mme))
        assert bench.parse_answer("(B)") == "B"

    def test_parse_answer_tag(self) -> None:
        bench = VideoMME(Namespace(dataset_pp=DataSets.video_mme))
        assert bench.parse_answer("<answer>C</answer>") == "C"

    def test_parse_answer_prefix(self) -> None:
        bench = VideoMME(Namespace(dataset_pp=DataSets.video_mme))
        assert bench.parse_answer("Answer: D") == "D"

    def test_parse_candidate_text_fallback(self) -> None:
        bench = VideoMME(Namespace(dataset_pp=DataSets.video_mme))
        candidates = ["red car", "blue bus", "green bike", "yellow train"]
        assert bench.parse_answer("blue bus", candidates=candidates) == "B"

    def test_parse_invalid_text_returns_empty_string(self) -> None:
        bench = VideoMME(Namespace(dataset_pp=DataSets.video_mme))
        assert bench.parse_answer("I am not sure") == ""
