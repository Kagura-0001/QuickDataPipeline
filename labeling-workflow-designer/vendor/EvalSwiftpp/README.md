# EvalSwift++

One-click eval MLLMs with [ms-swift](https://github.com/modelscope/ms-swift).

EvalSwift++ is a scalable and flexible evaluation framework for MLLMs. It works with vLLM (DP & TP) and can be easily extended to support custom benchmarks. EvalSwift++ is decoupled from upstream ms-swift, allowing it to track the latest MLLM model support without being blocked by upstream updates.

## [Lark Documentation](https://bytedance.larkoffice.com/wiki/QQ05wvjjFi5LJdkcK9YccOSvnFf?from=from_copylink)

## Installation

YOU MUST USE UV TO INSTALL EvalSwift++!!! We fixed some bugs on ms-swift and merged into latest version of ms-swift, so you should use our uv venv.

Believe me, once you get used to uv, you will love it and never want to go back to conda or venv.

```bash
pip install uv
uv sync
```

## CLI

EvalSwift++ provides three commands:

| Command | Description |
|---------|-------------|
| `evalswiftpp infer` | Run inference on provided dataset. Compatible with ms-swift's interface, with modified functionality. |
| `evalswiftpp eval` | Evaluate on custom benchmarks. |
| `evalswiftpp view` | Re-compute metrics from existing inference result files. |

## Quick Start

```bash
make eval
```

## Notes

- https://github.com/modelscope/ms-swift/issues/8445

## Tips

- EvalSwift++ will set DP automatically, so you only need set GLOBAL_WORLD_SIZE (NPROC_PER_NODE * NNODES).

- ms-swift will patch some env vars to qwen-vl-utils(qwen-omni-utils), see:
  https://github.com/modelscope/ms-swift/blob/main/swift/model/models/qwen.py#L659

In the latest qwen-vl-utils version, we suggest these env vars to align your implementation:

```python (qwen-vl-utils)
MAX_RATIO = 200
SPATIAL_MERGE_SIZE = 2
IMAGE_MIN_TOKEN_NUM = 4
IMAGE_MAX_TOKEN_NUM = 16384
VIDEO_MIN_TOKEN_NUM = 128
VIDEO_MAX_TOKEN_NUM = 768

FPS = 2.0
FRAME_FACTOR = 2
FPS_MIN_FRAMES = 4
FPS_MAX_FRAMES = 768
MAX_NUM_WORKERS_FETCH_VIDEO = 8 #<- this var cannot be overridden by ms-swift's patch

MODEL_SEQ_LEN = int(float(os.environ.get('MODEL_SEQ_LEN', 128000))) #<- this var can be overridden
logger = logging.getLogger(__name__)
```
