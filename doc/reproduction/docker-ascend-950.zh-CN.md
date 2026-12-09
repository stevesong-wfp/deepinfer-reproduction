# Ascend 950DT Docker 复现流程

这套 Docker 配方在 ARM64 CANN 开发镜像中编译当前 Git 提交和固定的 DeepInfer 子模块。模型与结果通过挂载保存在服务器。Docker 启动脚本调用原来的推理、性能、PPL 和质量评测脚本。迁移已有命令或复用已有结果目录时，见 [裸机与 Docker 命令和路径对照](ascend-950.zh-CN.md#裸机与-docker-命令对照) 和[各项官方参考结果](ascend-950.zh-CN.md#deepseek-公布的结果)。[Dockerfile](../../docker/ascend950/Dockerfile) · [上游 Ascend 构建要求](../../README.md#getting-started)

## 什么时候执行

| 操作 | 执行频率 |
| --- | --- |
| 检查宿主机驱动、固件、Docker 和卡 | 第一次接入服务器，或驱动、固件和设备分配变化后。容器中的 CANN 使用宿主机驱动。 |
| `docker-build.sh` | 每个待部署的软件版本构建一次。同一 image ID 可保存并发到其他同架构节点。修改源码、Dockerfile、CANN 基础镜像或编译依赖后重建。 |
| `docker-run.sh -- check` | 新服务器、新镜像或设备映射变化时先做。逐卡执行小张量运算并导入 DeepInfer C++ 扩展，正式 smoke 再验证多卡组网和完整权重加载。多机作业环境下，在每台节点以 `RANK=0 WORLD_SIZE=1` 单独运行检查。 |
| 下载 `DeepSeek-V4.1-Flash-1017`、运行 `weights-check` | 每份权重存储准备一次。更换挂载目录时重新检查索引和分片。节点可共享同一份只读目录。 |
| `docker-run.sh -- smoke` 或具体评测命令 | 每次需要推理或跑分时执行。镜像编译会复用，启动新推理进程仍会加载权重并可能执行 JIT。 |

容器封装了 `source set_env.sh`、Python venv 和上游依赖、vendor、原生扩展构建步骤。`docker-build.sh` 和构建后的镜像文件检查只需要 Linux aarch64 Docker 环境，`check` 和推理评测才使用宿主机 NPU。首次构建会下载数 GB 基础层、编译 GCC 13.4 与 vendor 算子。模型之外的 Docker 数据目录也要留足空间。GPUWorks 的参考编译镜像未压缩约 18 GiB，当前配方使用不同基础层，构建空间按实际 `docker system df` 核对。[上游构建入口](../../build.sh) · [GPUWorks 构建说明](https://www.zstack.io/brand-news/news/product-news/7101.html)

## 第一次在服务器运行

宿主机安装与设备匹配的 Ascend 驱动、固件和 Docker。使用以下命令的账号需要 Docker 权限。默认使用已经注册的 Ascend Docker Runtime。`docker info` 里没有 `ascend` runtime 时，可用本页后面的 `--runtime manual` 模式。[Ascend Docker Runtime 与 950DT 映射](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html)

```bash
git clone https://github.com/stevesong-wfp/deepinfer-reproduction.git
cd deepinfer-reproduction

uname -m
npu-smi info
docker version
docker info --format '{{json .Runtimes}}'
```

确认 `uname -m` 是 `aarch64`、`npu-smi info` 显示分配的 NPU、`docker version` 能返回 `Server` 信息。Docker daemon 的 `Experimental: false` 是可用配置。脚本在检测到 Buildx 时使用 `--load`，明确将镜像加载到当前 Docker context。Buildx 不可用时自动使用经典构建器。旧版本拒绝 Buildx 或 `--platform` 时，可直接使用下面的 `--legacy` 命令。它在 ARM64 daemon 上执行原生单架构 `docker build`，无需开启实验功能。[Docker 镜像导入行为](https://docs.docker.com/build/exporters/) · [Docker 经典构建器](https://docs.docker.com/reference/cli/docker/image/build/)

```bash
# 默认构建，脚本自动保存日志。旧 Docker 用下一行替换它
bash scripts/repro/docker-build.sh --jobs 8
# bash scripts/repro/docker-build.sh --legacy --jobs 8

# 看到 [PASS] IMAGE READY 后，再用同一个账号和 context 核对
docker image inspect --format '{{.Id}} {{.Os}}/{{.Architecture}}' deepinfer:ascend950 && \
  RANK=0 WORLD_SIZE=1 bash scripts/repro/docker-run.sh --devices 0,1,2,3,4,5,6,7 -- check
```

| 构建阶段 | 成功标志 |
| --- | --- |
| `1/4 Host and Docker` | 打印目标 context、daemon 版本与架构、所选构建器，随后输出 `PASS`。 |
| `2/4 Git build input` | Git bundle 验证通过且 HEAD 与输入提交一致。 |
| `3/4 Build and export command` | 日志中能定位系统依赖、GCC、Python、源码、vendor 和 DeepInfer 原生扩展步骤，构建命令成功返回。镜像是否出现在本地由下一步验证。 |
| `4/4 Local image verification` | 当前 daemon 可查到 `deepinfer:ascend950`，镜像平台是 `linux/arm64`，提交标签正确，容器内 CPU 检查通过。终端打印 `[PASS] IMAGE READY` 和镜像 ID。 |
| 启动后设备检查 | 8 卡命令打印 `[PASS] 8 visible NPUs`，并确认每卡可执行小张量运算及导入 DeepInfer C++ Scheduler。 |

如果中途退出，看第一条失败命令和脚本打印的 `logs/ascend-docker-build-*.log`。`1/4` 的连接或权限拒绝要核对账号、Docker context 和 daemon。`3/4` 出现编译错误时看对应的 CANN、vendor 或 Python 步骤。旧日志只有 `No output specified` 且没有本地镜像时，更新脚本再构建，Buildx 路径会显式导入已构建的结果。`4/4` 才失败时，核对同账号和同 context 下的镜像、平台或容器文件检查信息。先看到设备检查 `PASS`，再继续加载模型。

```bash
# 已有匹配的 checkpoint 时设置现存目录并跳过下面的 mkdir 和 docker run
export DEEPINFER_HF_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
mkdir -p "$DEEPINFER_HF_MODEL_DIR"
docker run --rm --init --mount "type=bind,source=$DEEPINFER_HF_MODEL_DIR,target=/download" \
  deepinfer:ascend950 bash scripts/repro/setup.sh weights /download

export RANK=0 WORLD_SIZE=1
bash scripts/repro/docker-run.sh -- weights-check && \
  bash scripts/repro/docker-run.sh -- smoke && \
  bash scripts/repro/docker-run.sh -- perf prefill --tag prefill-01 && \
  test -s sweeps/docker/sweeps/prefill-01/results.jsonl && \
  test -s sweeps/docker/sweeps/prefill-01/summary.txt
```

`weights` 下载固定的官方模型 revision，约 510 GB。`weights-check` 无需 NPU，会检查配置、encoder、索引和各分片文件是否存在。模型目录在评测容器中为只读。`smoke` 完成后打印 `PASS` 和文本／图像样例、PPL、草稿接受率、结构化输出检查。Prefill 完成后终端会汇总指标，最后两条 `test` 会检查 rank 0 的结果文件非空。`--dry-run` 可以预览启动和构建命令。[模型文件及大小](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518) · [Docker 启动脚本](../../scripts/repro/docker-run.sh)

手动映射模式使用实际 `/dev/davinci*` 和管理设备，并挂载宿主机驱动。950DT 的 UB 通信还需要可见 `ummu`、`uburma` 和宿主机对应库。存在站点专用路径时，可用 `--docker-arg` 补充挂载或设备参数。使用前以 `--dry-run` 查看映射。[AscendHub 950DT 容器设备示例](https://www.hiascend.com/developer/ascendhub/detail/17da20d1c2b6493cb38765adeba85884)

```bash
bash scripts/repro/docker-run.sh --runtime manual --devices 0,1,2,3,4,5,6,7 -- check
bash scripts/repro/docker-run.sh --runtime manual -- smoke
```

## 每次重跑性能或质量

默认宿主机结果目录是当前仓库的 `sweeps/docker/`，也可以用 `--output-dir /data/deepinfer-results`。性能 JSONL 和日志在结果目录的 `sweeps/<tag>/`，扫描模式同时生成 Pareto 图，模型质量结果在 `eval/outputs/<benchmark>/<run>/`。每次跑扫点换一个 tag。用 `--output-dir "$PWD"` 可沿用裸机的结果目录，用 `--data-dir "$PWD/eval/data"` 可复用裸机数据。[路径对照](ascend-950.zh-CN.md#路径对照)

```bash
# 8 卡官方 Prefill 扫描、8 卡单点轨迹、单卡视觉编码
bash scripts/repro/docker-run.sh --output-dir /data/deepinfer-results -- perf prefill --tag prefill-01
bash scripts/repro/docker-run.sh --output-dir /data/deepinfer-results -- perf point --profile --tag trace-01
bash scripts/repro/docker-run.sh --output-dir /data/deepinfer-results -- perf encoder --tag encoder-01

# 第一次准备数据集，只运行一次。已有可读 JSONL 时可直接使用该目录
export EVAL_DATA=/data/deepinfer-eval-data
mkdir -p "$EVAL_DATA"
bash scripts/repro/docker-run.sh --devices none --data-dir "$EVAL_DATA" -- \
  shell -c 'python scripts/repro/prepare_data.py aime'

# 8 卡 AIME 快速评测，默认本地规则判分
bash scripts/repro/docker-run.sh --data-dir "$EVAL_DATA" -- \
  quality aime --smoke
```

GPQA、HLE 准备数据时同样调用 `prepare_data.py`，访问受限数据需在 Hugging Face 接受条款并在宿主机设置 `HF_TOKEN`，同时给启动脚本加 `--env HF_TOKEN`。在宿主机设置 `EVAL_JUDGE_BASE_URL`、`EVAL_JUDGE_MODEL`、`EVAL_JUDGE_API_KEY` 后，`quality <任务> --reference` 使用 LLM judge，终端会打印 Pass@1。HLE 也可 `--generate-only` 保存回复后再做判分。[质量评测与参考分数](ascend-950.zh-CN.md#跑模型质量评测)

## 多机分发与运行

所有节点运行相同镜像、模型 revision 和兼容的驱动固件。可以构建一次，然后通过内部镜像仓库，或用下面的方式保存和导入。跨节点任务使用相同 `MASTER_ADDR`、`WORLD_SIZE`、tag，并给每台机器不同的节点 `RANK`。`MASTER_ADDR` 应为节点 0 上其他节点可达的地址。16 卡 PPL 用两台 8 卡节点，官方 64 卡 Decode 需要同一 scale-up 互联域。

```bash
# 构建机执行一次，随后把归档文件传到其他节点
docker image save -o deepinfer-ascend950.tar deepinfer:ascend950
sha256sum deepinfer-ascend950.tar

# 其他节点核对 SHA 后执行，并和构建机比较 image ID
docker image load -i deepinfer-ascend950.tar
docker image inspect --format '{{.Id}}' deepinfer:ascend950
```

```bash
# 在每台节点设置模型路径。用实际节点地址和编号替换这两个例值
export DEEPINFER_HF_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
export MASTER_ADDR=192.0.2.10 NODE_RANK=0

# 16 张卡，NODE_RANK 在两台主机上分别取 0、1
RANK="$NODE_RANK" WORLD_SIZE=2 bash scripts/repro/docker-run.sh -- \
  regression all --tag ppl-16-01

# 64 张卡，另一次任务，各主机的 NODE_RANK 取 0 至 7
RANK="$NODE_RANK" WORLD_SIZE=8 MASTER_PORT=29500 bash scripts/repro/docker-run.sh -- \
  perf decode --tag decode-64-01
```

如果服务器为 HCCL／Gloo 指定通信网卡，可在宿主机设置 `HCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME`，启动脚本会转发。上游端口映射和 PPL 注意事项见[多节点运行说明](ascend-950.zh-CN.md#多节点运行)。

## 镜像与真机验证状态

- 本配方的默认基础层是 Docker Hub 上已核对 ARM64 manifest 的 **Ascend CANN 9.3.0 beta.2 950 开发镜像**。使用 `docker-build.sh` 时会编译仓库当前 Git 提交。源码、vendor 固定版本及运行时产物在镜像内保持一致。`--base` 可改用站点已经验证的 Ubuntu 22.04 / ARM64 / Python 3.12 的 CANN 9.3 开发镜像，也可指定同镜像的可访问镜像仓库。[Ascend 基础镜像](https://hub.docker.com/r/ascendai/cann/tags?name=9.3.0-beta.2-950-ubuntu22.04-py3.12-devel)
- 有 8×950DT 的独立真机运行记录，使用上游 `70081482`、CANN 9.3 和本地 Engram、GemmSyrk、Bisheng/JIT 兼容调整。该报告验证了离线文本 prefill 和 decode，运行镜像未公开。社区另有可拉取的 `quay.io/gpuworks/deepinfer:7008148-950-rc1`，发布方验证到编译和导入，尚未验证 950DT 推理，软件版本也不同。[八卡运行记录](https://github.com/ai-v5/LLMDeploy/blob/main/docs/deployments/a5/950dt/deepinfer-topologies.md) · [GPUWorks 发布记录](https://www.zstack.io/brand-news/news/product-news/7101.html)
- 当前仓库验证到基础镜像元数据、构建脚本和 Docker 启动参数。镜像构建和 NPU 验收由上述命令在服务器上完成。遇到 `stl_pair.h`、`GemmSyrk` 或 `HcommChannelGetRemoteMems` 构建错误，先保留脚本打印的日志和基础镜像 digest，并核对站点 CANN/驱动版本。`--base` 用于切换到已有兼容验证的开发镜像。[DeepInfer 上游 Bisheng 讨论](https://github.com/deepseek-ai/DeepInfer/discussions/308)
