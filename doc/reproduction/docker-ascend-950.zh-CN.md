# Ascend 950DT Docker 复现流程

这套 Docker 配方在 ARM64 CANN 开发镜像中编译当前 Git 提交和固定的 DeepInfer 子模块。模型与结果通过挂载保存在服务器。Docker 启动脚本调用原来的推理、性能、PPL 和质量评测脚本。迁移已有命令或复用已有结果目录时，见 [裸机与 Docker 命令和路径对照](ascend-950.zh-CN.md#裸机与-docker-命令对照) 和[各项官方参考结果](ascend-950.zh-CN.md#deepseek-公布的结果)。[Dockerfile](../../docker/ascend950/Dockerfile) · [上游 Ascend 构建要求](../../README.md#getting-started)

## 什么时候执行

| 操作 | 执行频率 |
| --- | --- |
| 检查宿主机驱动、固件、Docker 和卡 | 第一次接入服务器，或驱动、固件和设备分配变化后。容器中的 CANN 使用宿主机驱动。 |
| `docker-build.sh` | 每个待部署的软件版本在联网 Linux ARM64 主机上构建一次。修改源码、Dockerfile、CANN 基础镜像或编译依赖后重建。 |
| `docker-image.sh save` / `load` | 需要向其他节点部署时，构建机导出一次，每个目标节点导入并校验一次。同一归档可用于多台同架构节点。 |
| `docker-run.sh -- check` | 新服务器、新镜像或设备映射变化时先做。逐卡执行小张量运算并导入 DeepInfer C++ 扩展，正式 smoke 再验证多卡组网和完整权重加载。多机作业环境下，在每台节点以 `RANK=0 WORLD_SIZE=1` 单独运行检查。 |
| 下载和转运 `DeepSeek-V4.1-Flash-1017`、运行 `weights-check` | 每份权重存储准备一次。离线节点使用已经准备或转入的权重。更换挂载目录时重新检查索引和分片。节点可共享同一份只读目录。 |
| `docker-run.sh -- smoke` 或具体评测命令 | 每次需要推理或跑分时执行。镜像编译会复用，启动新推理进程仍会加载权重并可能执行 JIT。 |

容器封装了 `source set_env.sh`、Python venv 和上游依赖、vendor、原生扩展构建步骤。`docker-build.sh` 和构建后的镜像文件检查只需要 Linux aarch64 Docker 环境，`check` 和推理评测才使用宿主机 NPU。首次构建会下载数 GB 基础层、编译 GCC 13.4 与 vendor 算子。模型之外的 Docker 数据目录也要留足空间。GPUWorks 的参考编译镜像未压缩约 18 GiB，当前配方使用不同基础层，构建空间按实际 `docker system df` 核对。[上游构建入口](../../build.sh) · [GPUWorks 构建说明](https://www.zstack.io/brand-news/news/product-news/7101.html)

## 第一次在服务器运行

构建机准备 Linux ARM64、Docker 和访问镜像、Python 包及 Git 源的网络。推理节点准备 Linux ARM64、Docker 和与 950DT 配套的驱动、固件。使用脚本的账号需要连接目标 Docker daemon。推理默认使用已经注册的 Ascend Docker Runtime，未注册时可用后面的 `--runtime manual`。[Ascend Docker Runtime 与 950DT 映射](https://docs.vllm.ai/projects/ascend/en/main/getting_started/installation.html)

### 联网构建

在联网构建机准备仓库。已经克隆的仓库可用 `git pull --ff-only` 更新。推理节点也能访问各依赖源时，可以在推理节点直接执行这一段。

```bash
git clone https://github.com/stevesong-wfp/deepinfer-reproduction.git
cd deepinfer-reproduction

uname -m
docker version

# 从 Quay 获取固定的 ARM64 CANN 基础镜像，编译当前 Git 提交
bash scripts/repro/docker-build.sh --quay --jobs 8
# 旧版 Docker 可改用 bash scripts/repro/docker-build.sh --quay --legacy --jobs 8
```

确认 `uname -m` 是 `aarch64`，`docker version` 能返回 `Server` 信息。`--quay` 使用与默认 Docker Hub 基础镜像相同的 ARM64 manifest digest。构建仍要访问 GitHub、PyPI、PyTorch、Ubuntu 软件包源和 GNU GCC 下载源。Docker daemon 可保留 `Experimental: false`。脚本在检测到 Buildx 时使用 `--load` 将镜像加载到当前 Docker context。Buildx 不可用时会使用 ARM64 daemon 的经典构建器，旧版也可显式加 `--legacy`。[Docker 镜像导入行为](https://docs.docker.com/build/exporters/) · [Docker 经典构建器](https://docs.docker.com/reference/cli/docker/image/build/)

| 构建阶段 | 成功标志 |
| --- | --- |
| `1/4 Host and Docker` | 打印目标 context、daemon 版本与架构、所选构建器，随后输出 `PASS`。 |
| `2/4 Git build input` | Git bundle 验证通过且 HEAD 与输入提交一致。 |
| `3/4 Build and export command` | 日志中能定位系统依赖、GCC、Python、源码、vendor 和 DeepInfer 原生扩展步骤，构建命令成功返回。镜像是否出现在本地由下一步验证。 |
| `4/4 Local image verification` | 当前 daemon 可查到 `deepinfer:ascend950`，镜像平台是 `linux/arm64`，提交标签正确，容器内 CPU 检查通过。终端打印 `[PASS] IMAGE READY` 和镜像 ID。 |

如果中途退出，看第一条失败命令和脚本打印的 `logs/ascend-docker-build-*.log`。`1/4` 的连接或权限拒绝要核对账号、Docker context 和 daemon。`3/4` 出现编译错误时看对应的 CANN、vendor 或 Python 步骤。旧日志只有 `No output specified` 且没有本地镜像时，更新脚本再构建，Buildx 路径会显式导入已构建的结果。`4/4` 才失败时，核对同账号和同 context 下的镜像、平台或容器文件检查信息。

### 离线导入完整镜像

目标推理节点无法访问包源时，先在联网构建机完成上一节，看到 `[PASS] IMAGE READY` 后导出。把归档和它的 SHA-256 校验文件一起转入各目标节点。目标节点还需要同一版本的仓库脚本和已准备的模型权重。镜像归档与约 510 GB 的 checkpoint 分开保存和传输。

```bash
# 联网构建机
bash scripts/repro/docker-image.sh save deepinfer:ascend950 /data/deepinfer-ascend950.tar.gz

# 如可通过 SSH 访问目标节点，用实际账号、地址和可写目录替换示例
scp /data/deepinfer-ascend950.tar.gz /data/deepinfer-ascend950.tar.gz.sha256 user@950-server:/data/

# 转入 deepinfer-ascend950.tar.gz 和 deepinfer-ascend950.tar.gz.sha256 后，
# 在目标节点的仓库根目录执行
bash scripts/repro/docker-image.sh load deepinfer:ascend950 /data/deepinfer-ascend950.tar.gz
```

`save` 输出 `[PASS] ARCHIVE READY` 后再传输。`load` 先校验归档的 SHA-256，再核对导入的镜像层、`linux/arm64` 平台、Git 提交和容器内构建产物。看到 `[PASS] IMAGE LOADED` 后，推理节点可直接使用本地镜像。修改源码、基础镜像或编译依赖时，在联网构建机生成新归档，再统一更新参与节点。[镜像归档脚本](../../scripts/repro/docker-image.sh)

### 通过私有 GitHub Release 下载镜像归档

如果服务器能访问 GitHub Release 的附件下载地址，而且你的 CANN 授权允许在私有 GitHub 仓库托管这份镜像，可以用 Release 传输。当前源码仓库是公开的，完整归档包含 CANN 软件，使用已获准存放镜像的私有仓库。GitHub 的普通 Git 文件上限为 100 MiB，Release 每个附件必须小于 2 GiB。把归档切为 1900 MiB 分片，原始 `.sha256` 单独上传。分片只在上传时生成一次，每台服务器每个版本下载和导入一次。[CANN 许可第 3 节](https://www.hiascend.com/en/legal/cannua-download?isNewCon=true) · [Git 文件限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github) · [Release 附件限制](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas)

构建机完成 `docker-image.sh save` 后，用已经登录且可写入私有仓库的 `gh` 上传。把 `OWNER/PRIVATE-ARTIFACT-REPO` 换成实际仓库，并为每次构建使用一个新 tag。

```bash
artifact_repo=OWNER/PRIVATE-ARTIFACT-REPO
tag=ascend950-build-01
archive=/data/deepinfer-ascend950.tar.gz
parts=$(mktemp -d /data/deepinfer-release.XXXXXX) && \
  test "$(gh repo view "$artifact_repo" --json isPrivate --jq .isPrivate)" = true && \
  test -s "$archive.sha256" && \
  split -b 1900M -d -a 3 "$archive" "$parts/${archive##*/}.part-" && \
  gh release create "$tag" --repo "$artifact_repo" --title "DeepInfer Ascend 950DT $tag" \
    --notes 'Concatenate the numbered parts and verify the original SHA-256 before importing.' \
    "$parts/"*.part-* "$archive.sha256"
```

950DT 服务器用对该私有仓库有读取权限的 `gh`，在 DeepInfer 源码仓库根目录运行以下命令。填入与上传端相同的仓库和 tag。下载可能重定向到 GitHub 的附件地址，能 `git clone` 的服务器也需要能访问那个地址。`/data` 要能同时容纳下载的分片和合并后的归档。[GitHub 附件下载 API](https://docs.github.com/en/rest/releases/assets#get-a-release-asset) · [`gh release download`](https://cli.github.com/manual/gh_release_download)

```bash
artifact_repo=OWNER/PRIVATE-ARTIFACT-REPO
tag=ascend950-build-01
name=deepinfer-ascend950.tar.gz
download=$(mktemp -d /data/deepinfer-download.XXXXXX) && \
  gh release download "$tag" --repo "$artifact_repo" --dir "$download" \
    --pattern "$name.part-*" --pattern "$name.sha256" && \
  (export LC_ALL=C
   cat "$download/$name".part-* >"$download/$name") && \
  bash scripts/repro/docker-image.sh load deepinfer:ascend950 "$download/$name"
```

导入脚本会先核对原始 SHA-256。缺片、分片顺序错误或下载损坏都会在加载前报错。看到 `[PASS] IMAGE LOADED` 后继续[核对设备与权重](#核对设备与权重)。

### 仅转运 CANN 基础镜像

这条路径适用于目标节点能访问软件包源和源码仓库，但拉取 CANN 镜像不便的情况。基础镜像来自同一个固定的 Quay ARM64 manifest。导入后仍要在该节点编译完整的 DeepInfer，完全离线时使用上一节的完整构建产物。

```bash
# 能访问 Quay 的 Linux ARM64 Docker 主机
bash scripts/repro/docker-image.sh fetch-base /data/deepinfer-cann-base.tar.gz

# 转入 .tar.gz 和 .tar.gz.sha256 后，在目标节点的仓库根目录执行
bash scripts/repro/docker-image.sh load deepinfer-cann-base:9.3.0-beta.2-950-arm64 /data/deepinfer-cann-base.tar.gz
bash scripts/repro/docker-build.sh --local-base deepinfer-cann-base:9.3.0-beta.2-950-arm64
```

`--local-base` 复用当前 Docker daemon 已导入的基础镜像，使用可读取该本地镜像的 Docker 构建器。经典构建器同样可用，可加 `--legacy`。最终还是以 `[PASS] IMAGE READY` 为构建验收。

### 核对设备与权重

在每台 950DT 推理节点检查宿主机与容器内的实际设备。8 卡命令应打印 `[PASS] 8 visible NPUs`，并确认每卡可以执行小张量运算和导入 DeepInfer C++ Scheduler。

```bash
npu-smi info
docker info --format '{{json .Runtimes}}'
RANK=0 WORLD_SIZE=1 bash scripts/repro/docker-run.sh --devices 0,1,2,3,4,5,6,7 -- check
```

设备检查通过后，再核对权重并运行端到端 smoke。完全离线时把 `DEEPINFER_HF_MODEL_DIR` 设为已转入或共享的模型目录，下载命令只在能访问 Hugging Face 的机器上执行。

```bash
export DEEPINFER_HF_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
# 仅当需要联网下载模型时执行下面的 mkdir 和 docker run
mkdir -p "$DEEPINFER_HF_MODEL_DIR"
docker run --rm --init --runtime runc --mount "type=bind,source=$DEEPINFER_HF_MODEL_DIR,target=/download" \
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

所有节点运行相同镜像、模型 revision 和兼容的驱动固件。构建一次后，按[完整镜像离线导入流程](#离线导入完整镜像)把同一归档和校验文件转入每台节点。跨节点任务使用相同 `MASTER_ADDR`、`WORLD_SIZE`、tag，并给每台机器不同的节点 `RANK`。`MASTER_ADDR` 应为节点 0 上其他节点可达的地址。16 卡 PPL 用两台 8 卡节点，官方 64 卡 Decode 需要同一 scale-up 互联域。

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

- 本配方使用固定 ARM64 manifest 的 **Ascend CANN 9.3.0 beta.2 950 开发镜像**，默认源为 Docker Hub，`--quay` 使用同摘要的 Quay 镜像。`--base` 可指定站点已验证的 Ubuntu 22.04 / ARM64 / Python 3.12 / CANN 9.3 开发镜像。GitHub 提供构建和验收脚本。CANN 条款限制基础镜像的再分发，复现所用归档可在自己的联网构建机上生成并复制到推理节点。[昇腾官方容器项目](https://github.com/Ascend/cann-container-image) · [CANN 镜像和许可](https://hub.docker.com/r/ascendai/cann)
- 有 8×950DT 的独立真机运行记录，使用上游 `70081482`、CANN 9.3 和本地 Engram、GemmSyrk、Bisheng/JIT 兼容调整。该报告验证了离线文本 prefill 和 decode，运行镜像未公开。社区另有可拉取的 `quay.io/gpuworks/deepinfer:7008148-950-rc1`，发布方验证到编译和导入，尚未验证 950DT 推理，软件版本也不同。[八卡运行记录](https://github.com/ai-v5/LLMDeploy/blob/main/docs/deployments/a5/950dt/deepinfer-topologies.md) · [GPUWorks 发布记录](https://www.zstack.io/brand-news/news/product-news/7101.html)
- 当前仓库验证到基础镜像元数据、构建脚本和 Docker 启动参数。镜像构建和 NPU 验收由上述命令在服务器上完成。遇到 `stl_pair.h`、`GemmSyrk` 或 `HcommChannelGetRemoteMems` 构建错误，先保留脚本打印的日志和基础镜像 digest，并核对站点 CANN/驱动版本。`--base` 用于切换到已有兼容验证的开发镜像。[DeepInfer 上游 Bisheng 讨论](https://github.com/deepseek-ai/DeepInfer/discussions/308)
