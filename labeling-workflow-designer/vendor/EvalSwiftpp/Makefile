GPU_NUMS = 8

.DEFAULT_GOAL := default

test:
	uv run --no-sync pytest --cov=evalswiftpp --cov-report=xml --cov-report=html

lint:
	uv run --no-sync pre-commit install --install-hooks 2>/dev/null || true
	uv run --no-sync pre-commit run --all-files

build:
	uv build --wheel


vllm:
	uv run --no-sync vllm serve \
	--model Qwen/Qwen3.5-2B \
	--generation-config vllm \
	--served-model-name ppp \
	--trust-remote-code \
	--gpu-memory-utilization 0.80 \
	--data-parallel-size $(GPU_NUMS) \
	--max-model-len 12500 \
	--port 8801


infer:
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp infer \
	--model Qwen/Qwen3.5-2B \
	--use_hf True \
	--infer_backend vllm \
	--val_dataset gsm8k \
	--val_dataset_sample 16 \
	--temperature 0 \
	--vllm_gpu_memory_utilization 0.80 \
	--vllm_tensor_parallel_size 1 \
	--vllm_max_model_len 32768 \
	--write_batch_size 8


eval:
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp eval \
	--model Qwen/Qwen3.5-2B \
	--use_hf True \
	--infer_backend vllm \
	--val_dataset_sample 16 \
	--dataset_pp timelens_bench \
	--use_evalswiftpp_cache True \
	--val_dataset_shuffle True \
	--temperature 0 \
	--vllm_gpu_memory_utilization 0.80 \
	--vllm_tensor_parallel_size 1 \
	--vllm_max_model_len 32768 \
	--vllm_engine_kwargs '{"max_num_batched_tokens": 30000}' \
	--write_batch_size 8


eval2:
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp eval \
	--model /mnt/bn/strategy-mllm-train/user/tanyue/models/posttrain_models/Qwen3VL_4B_lora32_batch1245_epoch4/ \
	--model_type qwen3_vl \
	--load_args False \
	--use_hf True \
	--infer_backend vllm \
	--dataset_pp highlight_bench \
	--use_evalswiftpp_cache True \
	--val_dataset_shuffle True \
	--temperature 0 \
	--vllm_gpu_memory_utilization 0.80 \
	--vllm_tensor_parallel_size 1 \
	--vllm_max_model_len 32768 \
	--vllm_engine_kwargs '{"max_num_batched_tokens": 30000}' \
	--write_batch_size 1024


eval3:
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp eval \
	--model Qwen/Qwen3.5-2B \
	--use_hf True \
	--infer_backend vllm \
	--val_dataset_sample 128 \
	--dataset_pp video_mme \
	--use_evalswiftpp_cache False \
	--val_dataset_shuffle True \
	--temperature 0 \
	--vllm_gpu_memory_utilization 0.80 \
	--vllm_tensor_parallel_size 1 \
	--vllm_max_model_len 64000 \
	--vllm_engine_kwargs '{"max_num_batched_tokens": 30000}' \
	--write_batch_size 64

eval_audio:
	HIGHLIGHT_BENCH_USE_AUDIO=True \
	HIGHLIGHT_BENCH_USER_PROMPT=./prompts/highlight_bench_with_audio.txt \
	VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp eval \
	--model /mnt/bn/strategy-mllm-train/user/tanyue/models/posttrain_models/qwen3omni_30b_a3b_base_highlight_debug_batch1_1epoch_audio_0_2_fps/checkpoint-478-merged/ \
	--load_args False \
	--use_hf True \
	--infer_backend vllm \
	--dataset_pp highlight_bench \
	--use_evalswiftpp_cache True \
	--val_dataset_shuffle True \
	--temperature 0 \
	--max_new_tokens 512 \
	--vllm_gpu_memory_utilization 0.80 \
	--vllm_tensor_parallel_size 1 \
	--vllm_max_model_len 32768 \
	--vllm_engine_kwargs '{"max_num_batched_tokens": 30000}' \
	--write_batch_size 1024

eval2_external_parser:
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp eval \
	--model Qwen/Qwen3.5-2B \
	--use_hf True \
	--infer_backend vllm \
	--dataset_pp highlight_bench \
	--use_evalswiftpp_cache True \
	--val_dataset_shuffle True \
	--temperature 0 \
	--vllm_gpu_memory_utilization 0.80 \
	--vllm_tensor_parallel_size 1 \
	--vllm_max_model_len 32768 \
	--vllm_engine_kwargs '{"max_num_batched_tokens": 30000}' \
	--write_batch_size 1024 \
	--external_plugins ./plugins/demo_answer_parser_plugin.py \
	--answer_parser external_highlight_bench


eval2_transformers:
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp eval \
	--model /mnt/bn/strategy-mllm-train/user/tanyue/models/posttrain_models/Qwen3VL_4B_lora32_batch1245_epoch4/ \
	--model_type qwen3_vl \
	--load_args False \
	--use_hf True \
	--infer_backend transformers \
	--val_dataset_sample 16 \
	--dataset_pp highlight_bench \
	--use_evalswiftpp_cache True \
	--val_dataset_shuffle True \
	--temperature 0 \
	--max_model_len 32768 \
	--max_new_tokens 2048 \
	--write_batch_size 8


view:
	uv run --no-sync evalswiftpp view \
	--dataset_pp highlight_bench \
	--result_path ./evalswiftpp_result/Qwen3VL_4B_lora32_batch1245_epoch4/eval_result/20260424-092200.jsonl


view_external_parser:
	uv run --no-sync evalswiftpp view \
	--dataset_pp highlight_bench \
	--result_path ./evalswiftpp_result/Qwen3VL_4B_lora32_batch1245_epoch4/eval_result/20260424-092200.jsonl \
	--external_plugins ./plugins/demo_answer_parser_plugin.py \
	--answer_parser external_highlight_bench


video_o3:
	VIDEO_MIN_TOKEN_NUM=16 \
	VIDEO_MAX_TOKEN_NUM=384 \
	FPS=1 \
	FPS_MAX_FRAMES=16 \
	NPROC_PER_NODE=$(GPU_NUMS) \
	uv run --no-sync evalswiftpp eval \
	--model /mnt/bn/strategy-mllm-train/user/jiahao/ckpts/Qwen3_VL_4B_MIX_OpenO3_STGR_and_VideoO3_Seeker_MultiImage_0513_10K_RefineSYS_FROM_OMTGSFT/v0-20260518-091845/checkpoint-621 \
	--load_args False \
	--infer_backend video_o3_vllm \
	--dataset_pp video_mme \
	--val_dataset_sample 128 \
	--val_dataset_shuffle False \
	--use_evalswiftpp_cache True \
	--temperature 0 \
	--vllm_gpu_memory_utilization 0.80 \
	--vllm_tensor_parallel_size 1 \
	--vllm_max_model_len 32768 \
	--vllm_engine_kwargs '{"max_num_batched_tokens": 30000}' \
	--video_o3_initial_num_frames 16 \
	--video_o3_max_rounds 3 \
	--video_o3_max_frames_per_round 16 \
	--write_batch_size 32
