from typing import Any, List, Optional, TypeAlias, Union

from swift.utils import get_logger, is_master, read_from_jsonl

from evalswiftpp.arguments.eval import EvalArguments
from evalswiftpp.datasetpp import BaseDatasetPP
from evalswiftpp.pipelines.infer import SwiftInfer
from evalswiftpp.registry import DATASET_REGISTRY

logger = get_logger()


class SwiftEval(SwiftInfer):
    args_class: TypeAlias = EvalArguments
    args: args_class

    def _calc_metric(self) -> None:
        if not is_master():
            return

        if not self.args.dataset_pp:
            logger.warning("[EvalSwift++] No dataset_pp specified, skipping metric calculation.")
            return super()._calc_metric()

        assert self.jsonl_writer is not None, (
            "[EvalSwift++] Error: jsonl_writer is None, cannot calculate metrics without inference results."
        )
        dataset_pp: BaseDatasetPP = DATASET_REGISTRY.get(self.args.dataset_pp)(self.args)
        data_list = read_from_jsonl(self.jsonl_writer.fpath)

        metrics = dataset_pp.calc_metric(data_list)
        dataset_pp.print_metric(metrics, self.args.dataset_pp)


def eval_main(args: Optional[Union[List[str], EvalArguments]] = None) -> Any:
    return SwiftEval(args).main()
