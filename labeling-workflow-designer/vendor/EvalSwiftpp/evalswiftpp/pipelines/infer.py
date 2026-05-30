# Copyright (c) ModelScope Contributors. All rights reserved.
from copy import deepcopy
from typing import Any, Dict, List, Optional, TypeAlias, Union

import numpy as np
from datasets import Dataset as HfDataset
from swift.dataset import DatasetLoader, load_dataset, sample_dataset
from swift.infer_engine import AdapterRequest, InferRequest, RequestConfig, TransformersEngine
from swift.metrics import InferStats, MeanMetric, compute_rouge_bleu
from swift.pipelines.export import merge_lora
from swift.pipelines.infer.utils import InferCliState
from swift.pipelines.utils import get_cached_dataset, prepare_model_template
from swift.utils import JsonlWriter, get_dist_setting, get_logger, is_dist, is_master, read_from_jsonl
from tqdm import tqdm

from evalswiftpp.arguments.infer import InferArguments
from evalswiftpp.pipelines.base import SwiftPipeline

logger = get_logger()


class SwiftInfer(SwiftPipeline):
    args_class: TypeAlias = InferArguments
    args: args_class

    def __init__(self, args: Any) -> None:
        super().__init__(args)
        args = self.args

        if args.merge_lora:
            merge_lora(args, device_map="cpu")
        self.infer_kwargs = {}
        if args.infer_backend in {"vllm", "video_o3_vllm"} and args.adapters:
            self.infer_kwargs["adapter_request"] = AdapterRequest("_lora", args.adapters[0])

        if args.infer_backend == "transformers":
            model, self.template = prepare_model_template(args)
            self.infer_engine = TransformersEngine(model, template=self.template, max_batch_size=args.max_batch_size)
            logger.info(f"model: {self.infer_engine.model}")
        else:
            self.template = args.get_template()
            self.infer_engine = self.get_infer_engine(args, self.template)
        self.random_state = np.random.RandomState(args.data_seed)

    def __getattr__(self, key: str) -> Any:
        """
        e.g. self.infer is a method of self.infer_engine, so we need to return it.

        when use vllm, self.infer is self.infer_engine is swift.infer_engine.VLLMEngine ...
        """
        try:
            return super().__getattr__(key)
        except AttributeError:
            if "infer_engine" in self.__dict__:
                return getattr(self.infer_engine, key)
            raise

    @staticmethod
    def get_infer_engine(args: InferArguments, template: Any = None, **extra_kwargs: Any) -> Any:
        infer_backend = extra_kwargs.pop("infer_backend", None) or args.infer_backend
        kwargs: Dict[str, Any] = {
            "model_id_or_path": args.model,
            "model_type": args.model_type,
            "revision": args.model_revision,
            "torch_dtype": args.torch_dtype,
            "template": template,
        }
        if infer_backend in {"transformers", "vllm", "video_o3_vllm"}:
            kwargs["reranker_use_activation"] = args.reranker_use_activation
        if infer_backend == "transformers":
            infer_engine_cls = TransformersEngine
            kwargs.update(args.get_model_kwargs())
            if hasattr(args, "max_batch_size"):
                kwargs.update({"max_batch_size": args.max_batch_size})
        elif infer_backend in {"vllm", "video_o3_vllm"}:
            if infer_backend == "video_o3_vllm":
                from evalswiftpp.infer_engine import VideoO3VllmEngine

                infer_engine_cls = VideoO3VllmEngine
                engine_kwargs = deepcopy(kwargs.get("engine_kwargs") or {})
                media_io_kwargs = deepcopy(engine_kwargs.get("media_io_kwargs") or {})
                video_io_kwargs = deepcopy(media_io_kwargs.get("video") or {})
                video_io_kwargs.setdefault("num_frames", args.video_o3_initial_num_frames)
                media_io_kwargs["video"] = video_io_kwargs
                engine_kwargs["media_io_kwargs"] = media_io_kwargs
                kwargs["engine_kwargs"] = engine_kwargs
                kwargs.update(
                    {
                        "video_o3_max_rounds": args.video_o3_max_rounds,
                        "video_o3_sampling_fps_coarse": args.video_o3_sampling_fps_coarse,
                        "video_o3_sampling_fps_medium": args.video_o3_sampling_fps_medium,
                        "video_o3_sampling_fps_fine": args.video_o3_sampling_fps_fine,
                        "video_o3_max_frames_per_round": args.video_o3_max_frames_per_round,
                    }
                )
            else:
                from swift.infer_engine import VllmEngine

                infer_engine_cls = VllmEngine
            kwargs.update(args.get_vllm_engine_kwargs())
            if infer_backend == "video_o3_vllm" and not kwargs.get("limit_mm_per_prompt"):
                # Reserve enough encoder cache for a long initial video plus follow-up observation images.
                kwargs["limit_mm_per_prompt"] = {"video": 2, "image": max(args.video_o3_max_frames_per_round, 64)}
            seed = args.seed
            if is_dist():
                # Ensure that different data-parallel processes have different seeds.
                seed += get_dist_setting()[0] // args.vllm_tensor_parallel_size
                kwargs["distributed_executor_backend"] = "external_launcher"
            kwargs["seed"] = seed
        else:
            raise ValueError(
                f"[EvalSwift++] Inference backend `{infer_backend}` is not supported. "
                "Please use one of: transformers | vllm | video_o3_vllm "
            )
        kwargs.update(extra_kwargs)
        return infer_engine_cls(**kwargs)

    def run(self) -> List[Dict[str, Any]]:
        args = self.args
        self.jsonl_writer = JsonlWriter(args.result_path) if args.result_path else None
        if args.eval_human:
            result = self.infer_cli()
        else:
            result = self.infer_dataset()
        if args.result_path:
            logger.info(f"The inference results have been saved to result_path: `{args.result_path}`.")
        return result

    @staticmethod
    def parse_data_from_response(response: Any) -> Optional[str]:
        if hasattr(response, "choices"):
            return response.choices[0].message.content
        elif hasattr(response, "data"):
            emb = response.data[0].embedding
            shape = len(emb)
            sample = str(emb)
            if len(emb) > 6:
                sample = str(emb[:3])[:-1] + ", ..., " + str(emb[-3:])[1:]
            return f"Embedding(shape: [1, {shape}]): {sample}"
        return None

    def infer_single(self, infer_request: Union[InferRequest, Dict[str, Any]], request_config: RequestConfig) -> str:
        res_or_gen = self.infer([infer_request], request_config, use_tqdm=False, **self.infer_kwargs)[0]
        if request_config and request_config.stream:
            response = ""
            for res in res_or_gen:
                delta = res.choices[0].delta.content
                print(delta, end="", flush=True)
                response += delta
            print()
        else:
            response = self.parse_data_from_response(res_or_gen) or ""
            print(response)
        print("-" * 50)
        return response

    def infer_cli(self) -> List[Dict[str, Any]]:
        args = self.args
        template = self.template
        request_config = args.get_request_config()
        logger.info(f"request_config: {request_config}")

        logger.info("Input `exit` or `quit` to exit the conversation.")
        logger.info("Input `multi-line` to switch to multi-line input mode.")
        logger.info("Input `reset-system` to reset the system and clear the history.")
        support_multi_round = template.template_meta.support_multi_round
        if support_multi_round:
            logger.info("Input `clear` to clear the history.")
        else:
            logger.info("The current template only supports single-round dialogues.")

        infer_state = InferCliState()
        result_list: List[Dict[str, Any]] = []
        while True:
            if not support_multi_round:
                infer_state.clear()
            query = infer_state.input_text()
            if query.strip().lower() in {"exit", "quit"}:
                break
            query = infer_state.check_query(query)
            if query is None:
                continue
            infer_state.add_query(query)
            if args.model_meta.is_multimodal:
                infer_state.input_mm_data()
            if args.model_meta.is_reward or args.task_type == "prm":
                # reward model
                response = infer_state.input_text()
                infer_state.add_response(response)
                data = infer_state.to_dict()
                response = self.infer_single(data, request_config)
                data = {"response": response, **data}
            else:
                data = infer_state.to_dict()
                response = self.infer_single(data, request_config)
                infer_state.add_response(response)
                data["messages"].append({"role": "assistant", "content": response})
                data = {"response": response, **data}
            result_list.append(data)
            if self.jsonl_writer:
                self.jsonl_writer.append(data)

        return result_list

    def _prepare_val_dataset(self) -> HfDataset:
        args = self.args
        dataset_kwargs = args.get_dataset_kwargs()
        if args.cached_dataset or args.cached_val_dataset:
            _, val_datasets = get_cached_dataset(self.args)
        else:
            val_datasets = []
        if len(args.val_dataset) > 0:
            dataset_kwargs.pop("interleave_prob", None)
            _, val_dataset = load_dataset(
                args.val_dataset, split_dataset_ratio=1.0, shuffle=args.val_dataset_shuffle, **dataset_kwargs
            )
            val_datasets.append(val_dataset)
        elif args.dataset:
            _, val_dataset = load_dataset(
                args.dataset,
                split_dataset_ratio=args.split_dataset_ratio,
                shuffle=args.dataset_shuffle,
                **dataset_kwargs,
            )
            val_datasets.append(val_dataset)
        assert len(val_datasets) > 0
        val_dataset = DatasetLoader.concat_datasets(val_datasets)
        val_dataset = sample_dataset(val_dataset, args.val_dataset_sample, args.dataset_shuffle, self.random_state)
        return val_dataset

    def _calc_metric(self) -> None:
        """
        override in eval pipeline
        """
        args = self.args
        if not is_master():
            return
        assert self.jsonl_writer is not None
        data_list = read_from_jsonl(self.jsonl_writer.fpath)
        preds: List[str] = []
        labels: List[str] = []
        for data in data_list:
            preds.append(data["response"])
            labels.append(data["labels"])
        res: Dict[str, Any] = {}
        if args.metric == "acc":
            mean_metric = MeanMetric()
            for pred, label in zip(preds, labels, strict=False):
                mean_metric.update(pred == label)
            res = {"acc": mean_metric.compute()["value"]}
        elif args.metric == "rouge":
            res = compute_rouge_bleu(preds, labels)
        logger.info(res)

    def infer_dataset(self) -> List[Dict[str, Any]]:
        args = self.args
        request_config = args.get_request_config()
        logger.info(f"request_config: {request_config}")

        val_dataset = self._prepare_val_dataset()
        logger.info(f"val_dataset: {val_dataset}")

        self.infer_kwargs["metrics"] = [InferStats()]
        if request_config and request_config.stream:
            result_list = []
            for data in val_dataset:
                labels = InferRequest.remove_response(data["messages"])
                query = data["messages"][-1]["content"]
                print(f"[QUERY] {query}")
                if labels:
                    print(f"[LABELS] {labels}")
                print("[RESPONSE] ", end="")
                response = self.infer_single(data, request_config)
                data["messages"].append({"role": "assistant", "content": response})
                data = {"response": response, "labels": labels, **data}
                result_list.append(data)
                if self.jsonl_writer:
                    self.jsonl_writer.append(data)
            metrics = self.infer_kwargs.pop("metrics")
            print(metrics[0].compute())
        else:
            if args.write_batch_size <= 0:
                args.write_batch_size = len(val_dataset)
            if args.write_batch_size < len(val_dataset) and args.result_path:
                logger.info(f"args.result_path: {args.result_path}")
            prog_bar = tqdm(
                total=len(val_dataset), dynamic_ncols=True, disable=args.write_batch_size >= len(val_dataset)
            )
            result_list = []
            idx = 0
            while idx < len(val_dataset):
                shard_size = min(args.write_batch_size, len(val_dataset) - idx)
                shard_dataset = val_dataset.select(range(idx, idx + shard_size))
                result = self._batch_infer(shard_dataset, request_config)
                if self.jsonl_writer:
                    self.jsonl_writer.append(result, gather_obj=True)
                result_list += result
                idx += shard_size
                prog_bar.update(shard_size)
            prog_bar.close()
            metrics = self.infer_kwargs.pop("metrics")
            if result_list:
                metric = metrics[0].compute()
                print(f"[rank{args.rank}] {metric}" if args.rank >= 0 else str(metric))
        if args.metric is not None:
            self._calc_metric()
        return result_list

    def _batch_infer(self, val_dataset: HfDataset, request_config: RequestConfig) -> List[Dict[str, Any]]:
        args = self.args
        result_list: List[Dict[str, Any]] = []
        if args.infer_backend in {"vllm", "video_o3_vllm"}:
            rank = args.rank // args.vllm_tensor_parallel_size if args.rank >= 0 else -1
            data_parallel_size = args.global_world_size // args.vllm_tensor_parallel_size
        else:
            rank, data_parallel_size = args.rank, args.global_world_size
        # The dataset is insufficient for DP partitioning
        if len(val_dataset) < data_parallel_size:
            if rank >= len(val_dataset):
                return []
            data_parallel_size = len(val_dataset)
        if rank >= 0 and data_parallel_size > 1:
            val_dataset = val_dataset.shard(data_parallel_size, rank, contiguous=True)
        val_dataset = list(val_dataset)
        labels_list = []

        # hack: pop "pp_meta" from data, and add it back to result after infer.
        pp_meta_list = []
        for data in val_dataset:
            if args.task_type == "causal_lm":
                labels = InferRequest.remove_response(data["messages"])
            else:
                labels = data.pop("label", None)
            labels_list.append(labels)
            pp_meta_list.append(data.pop("pp_meta", {}))

        resp_list = self.infer(val_dataset, request_config, use_tqdm=True, **self.infer_kwargs)
        if not (
            args.infer_backend in {"vllm", "video_o3_vllm"}
            and rank >= 0
            and args.rank % args.vllm_tensor_parallel_size != 0
        ):  # DP & TP
            for data, resp, labels, pp_meta in zip(val_dataset, resp_list, labels_list, pp_meta_list, strict=False):
                response = resp.choices[0].message.content
                data["messages"].append({"role": "assistant", "content": response})
                data = {
                    "response": response,
                    "labels": labels,
                    "logprobs": resp.choices[0].logprobs,
                    **data,
                    "pp_meta": pp_meta,
                }
                result_list.append(data)
        return result_list


def infer_main(args: Optional[Union[List[str], InferArguments]] = None) -> Any:
    return SwiftInfer(args).main()
