# DeepInfer

**Ascend 950DT reproduction** · [Docker 完整流程](doc/reproduction/docker-ascend-950.zh-CN.md) · [裸机与 Docker 命令对照、卡数与公开基线](doc/reproduction/ascend-950.zh-CN.md) · [中文架构分析](doc/reproduction/architecture.zh-CN.md)

## Ascend 950DT Docker 快速开始

在 Linux aarch64 的 950DT 服务器上执行。宿主机准备 Docker、可用的 Ascend 驱动和固件。容器提供 CANN、Python 和 DeepInfer。下面按一台 8 卡服务器编排。已有仓库时从 `git pull --ff-only` 开始。

```bash
git clone https://github.com/stevesong-wfp/deepinfer-reproduction.git
cd deepinfer-reproduction
npu-smi info

# 第一次构建，或源码、容器依赖发生变化后重建
bash scripts/repro/docker-build.sh
bash scripts/repro/docker-run.sh --devices 0,1,2,3,4,5,6,7 -- check

# 一次准备权重。已有官方 checkpoint 时，将目录改为现有路径并跳过下载
export DEEPINFER_HF_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
mkdir -p "$DEEPINFER_HF_MODEL_DIR"
docker run --rm --init --mount "type=bind,source=$DEEPINFER_HF_MODEL_DIR,target=/download" \
  deepinfer:ascend950 bash scripts/repro/setup.sh weights /download

# 每次测试只启动所需任务，重复跑性能时更换 tag
bash scripts/repro/docker-run.sh -- smoke
bash scripts/repro/docker-run.sh -- perf prefill --tag prefill-01
```

镜像可反复使用。构建已调用上游 `build.sh`，容器入口会自动加载 CANN 和 venv。`check` 在新机器、首次构建后或更换驱动／镜像后运行。默认使用宿主机注册的 `ascend` runtime，未注册时给 `docker-run.sh` 加 `--runtime manual`。每次 NPU 评测会挂载权重和宿主机结果目录。多机镜像分发及验证状态见 [Docker 完整流程](doc/reproduction/docker-ascend-950.zh-CN.md)。原有裸机安装、16 卡回归、64 卡 Decode 和质量评测的两套命令，以及数据与结果路径，见 [Ascend 运行指南](doc/reproduction/ascend-950.zh-CN.md#裸机与-docker-命令对照)。

DeepInfer is the high-performance inference framework that powers DeepSeek's large-scale production services. This open-source release provides offline inference with the core features needed for serving at scale.

Supported models:

- DeepSeek-V4.1-Flash

Supported features:

- Optimized kernels, model and sampler runtime
- Parallelism: Attention DP / balanced CP, MoE EP + EPLB
- DSpark and confidence-scheduled verification
- SWA bounded replay
- Asynchronous scheduling (zero-overhead batch scheduler)
- Batch-invariant inference
- Deterministic sampling
- Structured outputs

<details>
<summary>Feature details and configuration</summary>

- **Optimized kernels:** [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [DeepEP](https://github.com/deepseek-ai/DeepEP), [TileKernels](https://github.com/deepseek-ai/TileKernels), [DeepSelect](https://github.com/deepseek-ai/DeepSelect), and custom [TileLang kernels](deepinfer/model_executor/layers/tilelang_ops).
- **DSpark and confidence-scheduled verification:** accelerate decoding with draft tokens and use confidence estimates to schedule verification. Set `DEEPINFER_ENABLE_MTP_VARLEN=1`; `DEEPINFER_USE_NEXTN_DECODE` controls the maximum draft length (default: 5).
- **Decoder SWA bounded replay:** reduce decoder prefill work by replaying only a bounded suffix. Set `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` and `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140` for the default V4.1 settings; the retained suffix must cover the SWA window plus the maximum backtracking length.
- **Asynchronous scheduling:** overlap CPU batch scheduling with device execution. Enabled by default.
- **Batch-invariant inference:** keep model results identical across different batch compositions. Enable with `DEEPINFER_BATCH_INVARIANT=1`.
- **Deterministic sampling:** produce identical outputs for identical input tokens and sampling parameters. Set `DEEPINFER_BATCH_INVARIANT=1 DEEPINFER_ENABLE_MTP_VARLEN=0` and pass a fixed `seq_seed` to `SamplingParams`.
- **Structured outputs:** constrain generation to a regex, JSON schema, or EBNF grammar. Pass `so_args={"schema_type": ..., "schema": ...}` to `SamplingParams`; see [examples](examples/_structured_output.py).

</details>

Supported hardware:

- NVIDIA SM100 GPUs
- Huawei Ascend 950 NPUs with aarch64 hosts

Required for a complete inference service (not included in this release):

- A KV cache system
- VE/Prefill/Decode disaggregation (most required engine functionality is already implemented)
- Load balancing across data-parallel replicas for both prefill and decode

See the [inference deployment Q&A](doc/inference_deployment_qa.md) for production architecture and deployment details.

## News

- **[2026.11.28]** DeepSeek-V4.1-Flash performance update: systematic optimizations for Ascend 950DT NPUs and substantial decode performance gains on SM100 GPUs.
  - **Ascend 950DT NPUs:** add fused attention, Mega Gate, Mega-MHC, FP8 einsum output, native DeepSelect, batch-invariant inference, and deterministic sampling; optimize EPLB expert shuffling with UDMA and KV cache allocation with hugepages.
  - **Runtime:** capture target sampling and verification in device graphs with fused pinned-host I/O, overlap prefill post-processing with model execution, and optimize CP, SWA, EPLB, and startup.
  - **Vision encoder:** fuse GEMM epilogues on NVIDIA GPUs and optimize image metadata preparation and downsampling.
  - **Benchmarks:** add Ascend 950DT and refresh SM100 [prefill and decode results](#performance-benchmarks).

## Getting started

### Prerequisites

- Linux
- GCC >= 13.0
- Python 3.12
- CUDA >= 13.2 (NVIDIA only)
- CANN 9.3 (Ascend only)

### Build from source

Before building DeepInfer, please create and activate an empty Python 3.12 environment.

``` bash
# Use `ascend` instead for the Ascend platform
# Keep it exported in the environment where you run DeepInfer
export DEEPINFER_ACCELERATOR=nvidia
./build.sh
```

### Offline inference

The default checkpoint, [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), is
downloaded into the Hugging Face cache on the first run; set `DEEPINFER_HF_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017` to
run from a local copy instead.

``` bash
python examples/offline_inference.py
```

See [examples](examples/README.md) for details.

## Performance benchmarks

| Hardware | Prefill | Decode |
| :---: | :---: | :---: |
| SM100 GPUs | [![Prefill: non-cached input throughput vs. latency](doc/images/prefill_pareto.png)](doc/images/prefill_pareto.png) | [![Decode: output throughput vs. per-user speed](doc/images/decode_pareto.png)](doc/images/decode_pareto.png) |
| Ascend 950 NPUs | [![Prefill: non-cached input throughput vs. latency](doc/images/prefill_pareto_ascend.png)](doc/images/prefill_pareto_ascend.png) | [![Decode: output throughput vs. per-user speed](doc/images/decode_pareto_ascend.png)](doc/images/decode_pareto_ascend.png) |

SM100 benchmarks use 4 GPUs for prefill and 64 for decode. Ascend 950 benchmarks use 8 NPUs for prefill and 64 for decode. Each configuration runs within one scale-up domain. To reproduce the benchmarks, see the [sweep instructions](examples/README.md#sweeps-and-pareto-curves).

## Evaluation benchmarks

See [eval/README.md](eval/README.md).

## License

DeepInfer is released under the Apache License 2.0. See [LICENSE](LICENSE) for details.

## Acknowledgments

DeepInfer was originally built primarily on [vLLM](https://github.com/vllm-project/vllm), with additional inspiration from [SGLang](https://github.com/sgl-project/sglang) and [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM). We thank their developers.

## Citation

```bibtex
@misc{deepinfer2026,
  title = {DeepInfer: High-performance, large-scale inference framework for DeepSeek models},
  author = {DeepSeek-AI},
  year = {2026},
  publisher = {GitHub},
  howpublished = {\url{https://github.com/deepseek-ai/DeepInfer}},
}
```
