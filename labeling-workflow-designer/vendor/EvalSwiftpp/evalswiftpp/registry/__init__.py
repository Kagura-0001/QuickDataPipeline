from enum import Enum

from evalswiftpp.registry.registry import Registry

DATASET_REGISTRY = Registry("DATASET")
ANSWER_PARSER_REGISTRY = Registry("ANSWER_PARSER")


class AnswerParsers(str, Enum):
    timelens_bench_parser = "timelens_bench_parser"
    highlight_bench_parser = "highlight_bench_parser"
    video_mme_parser = "video_mme_parser"


class DataSets(str, Enum):
    timelens_bench = "timelens_bench"
    highlight_bench = "highlight_bench"
    video_mme = "video_mme"
