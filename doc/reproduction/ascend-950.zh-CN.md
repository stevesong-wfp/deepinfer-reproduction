# 在 Ascend 950DT 上复现 DeepInfer

仓库保留上游 `deepseek-ai/DeepInfer` 的 Git 历史。复现脚本基于 `68f0edbe7f273b2465303b014a5b763b0d3643df`，保留六个算子子模块的固定版本。模型使用官方 `DeepSeek-V4.1-Flash-1017`，模型目录可在各节点共享，也可各节点预放相同版本。脚本运行的是离线引擎和离线基准。[上游提交](https://github.com/deepseek-ai/DeepInfer/commit/68f0edbe7f273b2465303b014a5b763b0d3643df) · [模型文件](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518)

## 需要几张卡

| 目标 | Ascend 950DT 数量 | 运行入口 |
| --- | ---: | --- |
| 视觉编码吞吐与时延 | 1 | `perf.sh encoder` |
| 图文生成、结构化输出、读实测草稿接受率 | 8，同一节点 | `regression.sh smoke` |
| 快速性能单点、可选性能轨迹 | 8，同一节点 | `perf.sh point`，可加 `--profile` |
| 官方 128K Prefill 曲线 | 8，同一节点，EP8/DP8 | `perf.sh prefill` |
| AIME、GPQA、HLE 模型质量 | 8，同一节点，默认 EP8/DP8 | `quality.sh` |
| 官方短、长 PPL 精确回归 | 16，EP16/CP8/DP2，官方示例为两节点各 8 张 | `regression.sh short` / `long` / `all` |
| 官方 128K Decode 曲线 | 64，同一 scale-up 互联域，EP64/DP64 | `perf.sh decode` |

手头有一台 8 卡 950DT 时，先验证图文与结构化输出，再复现官方 Prefill 曲线。`perf.sh point` 在 8 卡上也有 Decode 数据，和官方 64 卡曲线对应不同 EP 拓扑。`perf.sh encoder` 的单卡测试只加载视觉编码路径。[官方硬件与基准](../../README.md) · [官方扫描与回归配置](../../examples/README.md)

## 安装与加载模型

准备 Linux aarch64、Ascend 950DT 驱动和固件、CANN 9.3、GCC/G++ ≥ 13、Python 3.12。`setup.sh check` 列出卡、检查编译器与 Python。构建从上游固定版本初始化子模块和 SHMEM。在每个参与节点准备相同环境。私有 GitHub 仓库需要账号、SSH key 或 deploy key 的读权限。

```bash
git clone git@github.com:stevesong-wfp/deepinfer-reproduction.git
cd deepinfer-reproduction

# 使用服务器提供的 CANN 9.3 绝对环境脚本路径
export CANN_ENV_FILE=/usr/local/Ascend/ascend-toolkit/set_env.sh
bash scripts/repro/setup.sh check
bash scripts/repro/setup.sh build

# 已有相同的 checkpoint 时，直接设置下面的环境变量即可
bash scripts/repro/setup.sh weights /data/models/DeepSeek-V4.1-Flash-1017
export DEEPINFER_HF_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
bash scripts/repro/setup.sh check "$DEEPINFER_HF_MODEL_DIR"
```

官方权重约 **510 GB**，还需为下载缓存、编译和输出留空间。所有下列运行命令都在同一仓库根目录执行。每个新 shell 加载 CANN 与编译时用的虚拟环境。`DEEPINFER_VENV` 只在需要自定义虚拟环境位置时设置。[官方 checkpoint 文件与大小](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/main) · [上游构建入口](../../build.sh)

```bash
source "$CANN_ENV_FILE"
source .venv/bin/activate
export DEEPINFER_ACCELERATOR=ascend
export DEEPINFER_HF_MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-1017
```

## 单节点运行

功能测试和 Prefill 扫描在 8 卡节点上运行，视觉编码可在单卡运行。脚本会显示实际设备映射。若设备由平台分配，先带 `--dry-run` 查看计划，运行时会按上游 rank 映射检查可见设备。

```bash
export RANK=0 WORLD_SIZE=1
bash scripts/repro/regression.sh smoke
bash scripts/repro/perf.sh point --tag npu-point-01
bash scripts/repro/perf.sh prefill --tag npu-prefill-01
bash scripts/repro/perf.sh encoder --tag npu-encoder-01

# 可选。另开一个 tag 跑 trace，稳态曲线与 profiler 分开评估
bash scripts/repro/perf.sh point --profile --tag npu-trace-01
```

`smoke` 直接打印生成文本、输出 token 数、实际草稿接受率、生成序列 PPL，并检查 regex、JSON、EBNF 和 EOS。`perf.sh` 在终端打印每个点的汇总，并保存 `sweeps/<tag>/results.jsonl`、`summary.txt`、日志和 Pareto 图。开启 `point --profile` 会另存 Chrome Trace JSON。视觉扫描用 `800×800` 图像，打印每批毫秒数、images/s/NPU 和按视觉 token 折算的吞吐。[示例指标定义](../../examples/README.md#benchmark)

若模型成功加载后报没有可用的 KV blocks，查日志里的 `KV cache 1G` 与各 rank 的可用页。昇腾版本按 1 GiB 对齐 KV 预算，并以最少可用 1 GiB 页的 rank 为分配上限。在硬件和固件匹配的前提下，仍需等待参与设备上的现有任务释放显存，或按报错检查 `max_model_len` 和显存预算。[KV 容量计算](../../deepinfer/worker/base.py)

## 多节点运行

`RANK` 是节点编号，`WORLD_SIZE` 是节点数。在所有节点使用同一 checkout、模型、CANN 版本和相同 `MASTER_ADDR`，后者是其他节点可达的 rank 0 地址。先在每台节点执行上面的环境激活。每次只跑一组使用同一端口的任务。下例分别从各节点的 shell 发起，`NODE_RANK` 设为节点编号。

```bash
# 16 卡精确回归示例。两个 8 卡节点，NODE_RANK 分别为 0 和 1
export NODE_RANK=0  # 在另一节点改为 1
export MASTER_ADDR=192.0.2.10  # 改成 rank 0 节点真实、可达的地址
RANK="$NODE_RANK" WORLD_SIZE=2 bash scripts/repro/regression.sh all

# 64 卡 Decode 扫描示例。8 个可组成同一 scale-up 域的 8 卡节点
export NODE_RANK=0  # 每台改为自己的 0..7
RANK="$NODE_RANK" WORLD_SIZE=8 MASTER_PORT=29500 \
    bash scripts/repro/perf.sh decode --tag npu-decode-01
```

Decode 各节点用相同的新 tag，rank 0 负责打印最终汇总和输出图，每个节点有独立日志。上游用 `MASTER_PORT - 50` 创建 TCP rendezvous，每个扫点递增 1。上游短回归固定用端口 23283。精确回归沿用上游测试和固定黄金值，短回归打印 PPL 并验证结构化输出和 EOS，长回归按 16,389 输入 token 和 4,096 输出 token 核对。Ascend 初次编译算子会增加启动时间。`regression.sh goldens` 可直接查看上游参考值。[原始 PPL 数据](../../tests/models/offline_decode_ppl.json) · [上游测试拓扑](../../examples/README.md#decode-ppl-regression)

## 跑模型质量评测

原始数据集单独获取。`prepare_data.py` 生成上游所需 JSONL，HLE 和官方 GPQA 数据需要先在 Hugging Face 接受访问条件并登录，也可以通过 `DATA_FILE` 指向已经准备的 JSONL。准备数据只需一台机器，8 卡节点负责生成回复。`--smoke` 缩小采样量和任务量，方便先检查链路。

```bash
python -m pip install 'datasets==4.4.1'
python scripts/repro/prepare_data.py aime
bash scripts/repro/quality.sh aime --smoke

python scripts/repro/prepare_data.py gpqa
bash scripts/repro/quality.sh gpqa

python scripts/repro/prepare_data.py hle
bash scripts/repro/quality.sh hle --generate-only
```

AIME 和 GPQA 默认用本地规则判分。要按 DeepSeek 参考协议评测，配置兼容的 LLM judge（下面为上游示例服务），再运行 `--reference`。LLM 模式会将题目、参考答案和模型回复发送到所选 judge。`EVAL_JUDGE_API_KEY` 从服务器环境注入。HLE 的官方协议只支持 LLM 判分。已有完整推理输出时，可用 `OUT_DIR=/path/to/run bash scripts/repro/quality.sh hle --score-only --judge llm` 只重跑判分。[上游评分协议、数据与输出格式](../../eval/README.md)

```bash
export EVAL_JUDGE_BASE_URL=https://api.deepseek.com
export EVAL_JUDGE_MODEL=deepseek-v4-flash
# 先在当前 shell 中配置 EVAL_JUDGE_API_KEY
bash scripts/repro/quality.sh aime --reference
bash scripts/repro/quality.sh gpqa --reference
bash scripts/repro/quality.sh hle --reference
```

评分结束时会打印 Pass@1 和覆盖率，完整结果写到 `eval/outputs/<benchmark>/<run>/summary.json`。对照参考值时核对 `coverage_complete=true`，以及数据、采样、checkpoint 和 judge 协议。Judge 回答解析失败会被判错，可在日志及 `judge_unparsed`、`judge_verdict_unparsed` 核对。AIME 30 题×32 份，GPQA 198 题×8 份，HLE 2,500 题×1 份，包含 342 道图像题。GPQA 原始选项用确定性顺序生成，DeepSeek 公开评测未提供其使用的选项排列。质量评测涉及较长输出，全量耗时由实际生成长度和并发决定。

## DeepSeek 公布的结果

| 质量评测 | 官方 Pass@1 |
| --- | ---: |
| AIME 2026 | 99.9% |
| GPQA Diamond | 93.4% |
| HLE-Full | 42.6% |

[官方参考结果](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/eval/README.md#L208-L221)

以下为上游 PNG 的近似读数，实测以 `summary.txt` 和 JSONL 为准。官方 Prefill 的 context 是 131,072，未缓存后缀为 4,096，`chunk` 指每 DP rank 的每步 batch token 预算。

| Prefill chunk / rank | 每 NPU 非缓存输入吞吐 | 每步延迟 |
| ---: | ---: | ---: |
| 2,048 | 约 25.8k tok/s | 约 80 ms |
| 4,096 | 约 27.5k tok/s | 约 149 ms |
| 8,192 | 约 29.8k tok/s | 约 275 ms |
| 16,384 | 约 31.2k tok/s | 约 524 ms |
| 32,768 | 约 31.8k tok/s | 约 1,031 ms |

[官方 Ascend Prefill 图](../images/prefill_pareto_ascend.png)

| Decode 请求 / rank | 每 NPU 输出吞吐 | 每用户速度 |
| ---: | ---: | ---: |
| 8 | 约 2.67k tok/s | 约 332 tok/s |
| 16 | 约 4.72k tok/s | 约 295 tok/s |
| 32 | 约 6.8k tok/s | 约 213 tok/s |
| 64 | 约 8.4k tok/s | 约 131 tok/s |
| 128 | 约 9.1k tok/s | 约 71 tok/s |
| 256 | 约 9.9k tok/s | 约 39 tok/s |

Decode 图按 `nextn=3` 和 **假设**每个草稿 token 有 75% 接受率换算，每步有效输出 `τ = 1 + 3×0.75 = 3.25`。`perf.sh decode` 打印同口径结果；仓库底层 benchmark 的原始 Decode 字段按全接受计，直接与官方图比会偏高。真实接受率可通过 `regression.sh smoke` 的离线样例观察。上游顶层发布图提供 Prefill 和 Decode 曲线，视觉编码在示例说明给出复现参数。[官方 Ascend Decode 图](../images/decode_pareto_ascend.png) · [归一化公式](../../examples/sweep/plot_pareto.py)
