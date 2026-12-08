# DeepInfer 架构与源码阅读指南

截至 2026 年 12 月 8 日，本文基于 DeepSeek 官方 `deepseek-ai/DeepInfer` 的 `main` 提交 `68f0edbe7f273b2465303b014a5b763b0d3643df`。本复现仓库保留了该提交所对应的官方 Git 源码及子模块版本。本文追踪仓库里的离线推理入口，并用官方部署 Q&A 标注线上系统的边界。[固定提交](https://github.com/deepseek-ai/DeepInfer/commit/68f0edbe7f273b2465303b014a5b763b0d3643df) · [仓库说明](../../README.md) · [部署 Q&A](../../doc/inference_deployment_qa.md)

DeepInfer 的执行可以分成三层。Python `LLMEngine` 管请求生命周期和驱动 worker，C++ `Scheduler` 管每步批次与缓存块，设备 worker 把批次元数据转成张量并执行模型、采样和草稿验证。这个版本的公开模型入口是 **DeepSeek-V4.1-Flash**，默认 checkpoint 是 `deepseek-ai/DeepSeek-V4.1-Flash-1017`。同一个离线引擎内即可跑文本和图像输入。[LLMEngine](../../deepinfer/engine/llm_engine.py) · [Scheduler](../../csrc/engine/scheduler.hpp) · [Worker](../../deepinfer/worker/worker.py) · [离线示例](../../examples/offline_inference.py)

## 目录地图

### 仓库根目录

| 目录 | 职责与阅读入口 |
| --- | --- |
| [`deepinfer/`](../../deepinfer/) | 推理主包。对外 Python API、引擎、worker、模型、设备算子和采样逻辑都从这里进入。 |
| [`csrc/`](../../csrc/) | `deepinfer._C` 原生扩展。`engine/` 管序列、调度、块分配、输出和 ZOS，`engine/input_metadata/` 生成请求张量的准备计划，`eplb/asc/` 包含昇腾 UDMA 权重搬运，`graph_timer/` 是双后端的设备图计时，`utils/` 是锁、日志和对象池。根目录还包含共享内存广播、拷贝流和平台工具。 |
| [`deep_cluster/`](../../deep_cluster/) | Linux 设备与 CPU 拓扑发现、rank 设备分配和 NUMA/CPU 亲和性。`hardware/` 查可见设备及硬件信息，`topology/` 按设备选择并绑定本地 CPU 核。 |
| [`examples/`](../../examples/) | `offline_inference.py` 是完整离线入口，`_launch.py` 启动 DP 进程，`_config.py` 解析模型和设备配置。`benchmark.py` 测 prefill/decode，`sweep/` 做参数扫描、视觉编码测量和 Pareto 图，`yoco/` 验证限长重放等价性，`images/` 存图文样例。 |
| [`doc/`](../../doc/) | 官方线上部署 Q&A。`images/` 有生产拓扑和两个硬件平台的基准曲线。 |
| [`eval/`](../../eval/) | 模型质量评估。`run_eval.py` 负责生成，`score.py` 负责评分，`aime/`、`gpqa/`、`hle/` 是任务入口，`common/` 管数据、输出、判分和 Pass@k。 |
| [`scripts/`](../../scripts/) | 编译原生扩展、构建第三方 wheel 和 Ascend SHMEM、生成 Python 类型存根、格式化 C++。根目录 `build.sh` 依次安装平台依赖、构建 vendor、编译主扩展，`setup.py` 选择 CUDA 或 NPU 扩展。 |
| [`tests/`](../../tests/) | `engine/` 测序列、分块和结构化输出，`distributed/` 测共享内存和专家置换，`models/` 测端到端生成、PPL、批次不变性和采样，`ve/` 测多模态元数据，`worker/` 测缓存状态和通信缓冲，`unit/` 测拓扑、共享内存和 YoCo 边界。 |
| [`vendor/`](../../vendor/) | 六个 Git 子模块。DeepSelect、FlashMLA 两平台共用；DeepEP、DeepGEMM 提供 NVIDIA 路径，两者各有 `-Ascend` 版本。固定提交的源码归档保留了目录占位，子模块源码随 Git checkout 初始化。[子模块清单](../../.gitmodules) · [构建入口](../../scripts/build_vendor.sh) |

### `deepinfer/` 推理主包

| 模块 | 职责与阅读入口 |
| --- | --- |
| [`entrypoints/`](../../deepinfer/entrypoints/) | `LLM.generate()` 接收 prompt 或 token ID、采样参数和多模态数据。负责批量提交、驱动引擎循环、按输入顺序合并输出。 |
| [`engine/`](../../deepinfer/engine/) | `llm_engine.py` 创建 worker、缓存与 scheduler，接入请求，调度并处理结果。`arg_utils.py` 生成配置，`engine_type.py` 定义阶段类型。`profile_server.py` 是可选的 profiling 控制接口。 |
| [`worker/`](../../deepinfer/worker/) | `base.py` 初始化设备和分布式组、加载模型，`worker.py` 编排每步执行，`model_runner.py` 准备张量并跑模型和采样，`cache_engine.py` 划分设备 KV/state 内存，图执行相关文件负责主模型、DFlash、目标采样的捕获和重放。 |
| [`model_executor/`](../../deepinfer/model_executor/) | `model_loader.py` 选模型和载入权重，`input_metadata/` 把长度、位置、块表和草稿状态整理成张量，`layers/` 提供通用层、采样和 TileLang 算子，`models/` 定义 V4.1 模型，`parallel_utils/` 负责 DP/CP/EP 等组和通信，`eplb/` 负责专家布局与权重重排。 |
| [`model_executor/models/`](../../deepinfer/model_executor/models/) | `deepseek.py` 是文本骨干和语言模型包装，`deepseek_vl.py` 把图像 embedding 接入 token 流。`v4_modules/` 组装 Attention、MoE、mHC、Engram 和 YoCo，`mtp/` 实现 DFlash 草稿模型，`vision_encoder/` 实现 ViT、降采样和投影。 |
| [`model_executor/layers/tilelang_ops/`](../../deepinfer/model_executor/layers/tilelang_ops/) | Python 算子入口按平台选择 `cuda/` 或 `asc/`。覆盖分页 KV 读写、SWA 索引、压缩、输入元数据、采样、DFlash 和 EPLB 调度等热路径。 |
| [`distributed/`](../../deepinfer/distributed/) | 本机进程间的共享内存广播包装。跨 rank 的设备通信与组定义继续看 `model_executor/parallel_utils/`。 |
| [`hugging_face/`](../../deepinfer/hugging_face/) | 读取 Hugging Face config、tokenizer、processor 和 safetensors，适配 checkpoint 参数名与运行时张量布局。 |
| [`ve/`](../../deepinfer/ve/) | 图文请求的 CPU 预处理、调度器可消费的多模态元数据。`processor/` 放图像、文本和组合处理，设备上的 ViT 在 `models/vision_encoder/`。 |
| [`structure_output/`](../../deepinfer/structure_output/) | 用 XGrammar 把 regex、JSON Schema 或 EBNF 编译为 matcher，推进匹配状态并在采样时屏蔽不合法的 token。 |
| [`npu_ops/`](../../deepinfer/npu_ops/) | 昇腾算子适配和导入补丁，包括 ViT attention 入口。主模型的后端分派同时经过 `platform.py` 和 TileLang 包装层。 |
| [`_C/`](../../deepinfer/_C/) | C++ 扩展的 `.pyi` 类型接口。真正实现从 `csrc/pybind.cpp`、`csrc/engine/pybind*.cpp` 进入。 |

主包根文件中，`config.py` 和 `environ.py` 是配置与环境变量入口，`sequence.py` 和 `sampling_params.py` 定义跨引擎、worker 和 sampler 传递的 Python 数据结构，`platform.py` 选择设备后端，`shared_memory.py` 管本机共享内存池。可先把 `SamplingParams`、`Sequence`、`SequenceMetadata`、`InputMetadata` 和 `RequestOutput` 看成五个关键数据接口。[采样参数](../../deepinfer/sampling_params.py) · [序列数据](../../deepinfer/sequence.py) · [张量元数据](../../deepinfer/model_executor/input_metadata/input_metadata.py)

## 启动与进程布局

1. `offline_inference.py` 解析 `--ep`、`--dp`、`--cp`。示例默认 EP8、CP1，未传 `--dp` 时推得 DP8。这里的设备 rank 数是 `DP × CP`，要求可整除 EP 组大小。示例启动层的环境变量 `RANK/WORLD_SIZE` 表示节点编号和节点数，设备进程组的 rank/world size 由引擎另算。[示例拓扑参数](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/examples/offline_inference.py#L10-L27) · [DP 启动器](../../examples/_launch.py)
2. `launch_dp()` 将当前节点负责的 DP rank 分配给本地进程。每个 DP rank 通过 `create_llm()` 先解析 checkpoint、设置可见设备，再导入 PyTorch 和 `LLM`。传本地 HF 目录时直接使用目录，传 HF 模型 ID 时调用 `snapshot_download`。[模型与设备初始化](../../examples/_config.py)
3. `LLMEngine` 中 CP rank 0 的 driver worker 与该 DP rank 的 Python 引擎同进程，其余 CP ranks 由 `_init_workers()` 起子进程。Worker 建立设备进程组并装载模型，随后按可用显存探测 KV blocks 并初始化缓存、预热模型和准备相应的设备图。[引擎初始化](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/llm_engine.py#L388-L481) · [Worker 初始化](../../deepinfer/worker/base.py)

## 一条请求的运行轨迹

```mermaid
flowchart TD
    A[文本或 token IDs 与采样参数] --> B[LLM.generate 批量提交]
    B --> C[LLMEngine.add_request 创建 Sequence]
    C --> D[C++ Scheduler 决定 Prefill 或 Decode 批次]
    D --> E[ModelRunner 整理元数据与缓存块表]
    E --> F[Worker 前向计算 更新设备 KV]
    F --> G[目标模型采样 可选 DFlash 草稿验证]
    G --> H[后处理 推进序列和输出 token]
    H -->|仍有工作| D
    H -->|完成并收齐在途结果| I[按输入顺序返回]
```

| 步骤 | 数据流与调试位置 |
| --- | --- |
| 入队 | `LLM._add_request()` 在需要时做 tokenization，将 token ID 转为 `int32` 并复制请求级的 `SamplingParams`。`LLMEngine.add_request()` 生成序列、登记多模态或 grammar 状态，将请求交给 C++ scheduler。[LLM](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/entrypoints/llm.py#L90-L180) · [add_request](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/llm_engine.py#L495) |
| 选批 | `LLMEngine.step()` 调用 C++ `Scheduler.schedule()`，根据等待队列、批 token 预算、上下文长度和缓存块可用量选批。`NORMAL` 下每个 DP 组同一步统一跑 prefill 或 decode，空闲 rank 用占位输入参与必要的集合通信。返回 `SchedulerOutputs` 及逐序列元数据，按需零填、克隆和回收缓存块。[step](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/llm_engine.py#L889-L978) · [Scheduler](../../csrc/engine/scheduler.hpp) |
| Prefill | 在分块模式下，把长 prompt 切成若干 chunk，每步处理当前 chunk，写入 KV/state；最后一块进入该请求的首 token 采样。图文输入先由 `ve/` 处理元数据，再由 `DeepseekVLForCausalLM.get_input_embeddings()` 在需要时跑视觉编码，并把图像 embedding 放回对应 token 位置。[目标采样 Prefill](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/layers/target_sampling.py#L211) · [图像 embedding](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/models/deepseek_vl.py#L198) |
| Decode | scheduler 取可解码的序列，`ModelRunner` 按 `InputMetadata` 和 KV 块表读历史上下文。每步前向计算可走设备图重放或普通模型调用。采样可同时验证多个草稿 token，成功验证的 token 由后处理正式追加到序列。[Scheduler decode](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/csrc/engine/scheduler.hpp#L603) · [ModelRunner](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/model_runner.py#L318-L378) |
| 输出 | 后处理提交采样结果，检查 EOS、模型上下文上限和请求的 `max_tokens`，随后由调度器回收已结束序列。`LLM._run_engine()` 复制池化 `RequestOutput`、按请求归并，并在结束时调用 `flush_inflight_reqs()`。API 可直接返回文本，离线示例指定 token 结果，再自行解码并计算输出 token PPL 和草稿接受率。[C++ 停止条件](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/csrc/engine/scheduler.hpp#L1129-L1145) · [归并与 flush](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/entrypoints/llm.py#L170-L197) · [示例输出](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/examples/offline_inference.py#L68-L104) |

举例，一条 prompt 如果占两个 prefill chunk，典型序列是 `P0 写第一段 KV → P1 写剩余 KV 并采出首 token → D0 利用 KV 生成后续 token → … → flush`。多个请求会合批，因此引擎的 step 编号与某条请求的 token 序号没有固定对应。启用投机解码时，同一个 decode step 可能确认多个 token。[Prefill 与 Decode 调度](../../csrc/engine/scheduler.hpp) · [目标采样](../../deepinfer/model_executor/layers/target_sampling.py)

跨过 C++ 和 Python 边界时，可从两个长度判断这一步在算什么。`seqlen_q` 是当前前向要处理的 token 数，`seqlen_k` 表示注意力可见上下文的长度，包含历史与本轮输入。C++ scheduler 生成批次长度和块 ID，`model_metadata_utils.py` 再按 prefill、同步 decode 或 ZOS decode 准备张量输入。ZOS 允许在途长度先进入调度估计，草稿接受结果回来后再修正。[序列长度生成](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/csrc/engine/scheduler.hpp#L744-L769) · [模型元数据构造](../../deepinfer/model_executor/model_metadata_utils.py)

**ZOS（Zero-Overhead Scheduling）** 把在途状态保存在 `WorkerStepState`。`Worker.execute_model_step()` 先提交第 N 步前向，再处理第 N−1 步结果，接着发起第 N 步采样。开启 ZOS 时第 N 步的后处理递延到下一步，因此 CPU 调度和后处理能与设备工作重叠。缓存、请求和输出对象的生命周期通过 event、延迟释放与结尾 flush 协调。未启用时，本步等待采样结束，在本步完成后处理。[每轮执行顺序](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/worker.py#L90-L197) · [延迟释放](../../deepinfer/engine/llm_engine.py) · [C++ ZOS](../../csrc/engine/zos.cpp)

## 模型、并行和算子

| 主题 | 代码怎样实现 |
| --- | --- |
| 模型装载 | 配置中的 `DeepseekV41ForCausalLM` 对应 `DeepseekVLForCausalLM`，图文和纯文本共用语言骨干。`V41Builder` 从模型配置组装 embedding、层、LM head 和 DFlash；`model_loader.py` 先构建 meta 模型，再适配 HF 权重到当前平台与并行布局。[模型注册表](../../deepinfer/model_executor/models/__init__.py) · [Builder](../../deepinfer/model_executor/models/v4_modules/builder.py) · [加载器](../../deepinfer/model_executor/model_loader.py) |
| 一层怎样计算 | `decoder_layer.py` 是阅读一层的入口。Attention 与 MoE 前后有 mHC 和 RMSNorm；部分层接入 Engram 的 n-gram embedding；指定层还给草稿模型提供中间特征。MoE 路径做 gate、分发 token、执行专家矩阵乘、合并结果。[Decoder layer](../../deepinfer/model_executor/models/decoder_layer.py) · [Engram](../../deepinfer/model_executor/models/v4_modules/engram.py) · [MoE 执行](../../deepinfer/model_executor/models/v4_modules/mlp.py) |
| Attention 与 YoCo | `V4Attention` 在 prefill 消费当前块和已有 KV，decode 用分页 KV、SWA（滑动窗口注意力）以及相应索引访问历史。`cross_layer.py` 描述哪些层生产或消费共享 KV。启用紧凑重放时，YoCo 的部分消费层把查询和后续计算缩到末尾保留区间，依然通过共享 KV 路径读取相应历史上下文。README 给出 `DEEPINFER_YOCO_PREFILL_TRUNCATION_MODE=compact` 和 V4.1 默认设置下的 `DEEPINFER_YOCO_PREFILL_KEEP_TOKENS=140`。[Attention](../../deepinfer/model_executor/models/v4_modules/attn.py) · [跨层共享](../../deepinfer/model_executor/models/v4_modules/cross_layer.py) · [YoCo 验证](../../examples/yoco/README.md) |
| DP、CP、EP、ENP | DP 将请求分给不同引擎实例。平衡 CP 在 prefill 沿序列维度切分，把前后段镜像分配到 CP ranks 来平衡因果注意力计算。EP 将 MoE 专家分布到设备，各 rank 通过 DeepEP 交换路由 token。ENP 将 Engram 词表按分片分配。设备进程组在 NVIDIA 使用 NCCL、Ascend 使用 HCCL，CPU 组使用 Gloo。[进程组](../../deepinfer/model_executor/parallel_utils/parallel_state.py) · [CP 输入元数据](../../deepinfer/model_executor/input_metadata/input_metadata.py) · [CP 镜像分片](../../deepinfer/model_executor/layers/tilelang_ops/cuda/prepare_cp_mirror.py) |
| EPLB | 专家负载均衡根据流量统计重映射逻辑专家，把冗余物理槽给热点专家使用，并置换权重。负载来自 MoE gate 选中的专家，动作对象是专家副本和槽位。[策略](../../deepinfer/model_executor/eplb/policy.py) · [权重置换](../../deepinfer/model_executor/eplb/shuffle.py) |
| 双设备后端 | Python 和大部分 C++ 调度共用。`platform.py`、`attention_backend.py` 与 TileLang 包装选择实现。算力热路径使用 FlashMLA 做 attention、DeepGEMM 做矩阵乘、DeepEP 做 MoE 通信，DeepSelect 和 TileLang 覆盖选取及其余热点。昇腾通过 `torch_npu` 适配，部分共享 Python 接口会保留 `torch.cuda` 或 `cuda_graph` 命名。[平台层](../../deepinfer/platform.py) · [Attention 后端](../../deepinfer/model_executor/layers/attention_backend.py) · [TileLang 分派](../../deepinfer/model_executor/layers/tilelang_ops/ops.py) |

### DSpark 怎样推进 Decode

1. 当前轮目标模型用上一轮保存在 `MTPInfoPool` 的候选及其采样信息做验证。接受草稿的连续前缀，采出一个目标 token。C++ 后处理更新实际确认的 token 数，缓存的逻辑进度按确认结果推进。[TargetSampling](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/layers/target_sampling.py#L469-L539) · [状态提交](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/csrc/engine/scheduler.hpp#L1020) |
2. DFlash 利用目标模型中间特征及刚确认的上下文生成下一轮草稿，同时可为候选给出置信度，写回每个请求的草稿状态。`DEEPINFER_USE_NEXTN_DECODE` 默认上限为 5，设为 `0` 关闭投机解码。[Sampler 调用顺序](../../deepinfer/model_executor/layers/sampler.py) · [DFlash 实现](../../deepinfer/model_executor/models/mtp/dflash.py) · [草稿池](../../deepinfer/model_executor/layers/mtp_info_pool.py) |
3. 额外启用 `DEEPINFER_ENABLE_MTP_VARLEN=1` 时，调度器根据估计的执行成本和草稿置信度在请求之间分配验证预算。ZOS 路径还会用设备侧置信度调整每条请求实际验证的长度。[C++ 预算](../../csrc/engine/mtp_varlen.hpp) · [Worker 长度修正](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/worker.py#L199) · [配置项](../../deepinfer/environ.py) |

采样时，结构化输出的 grammar mask 也会参与可选 token 的过滤。若要复查确定性，官方示例给出批次不变性开启、置信度变长验证关闭、每请求固定 `seq_seed` 的配置；草稿预测长度上限和变长验证开关分别控制。[README 配置说明](../../README.md) · [结构化输出示例](../../examples/_structured_output.py)

## 开源引擎与线上系统的边界

| 关注点 | 当前仓库有的实现 | 官方线上部署描述 |
| --- | --- | --- |
| KV 缓存 | `worker/cache_engine.py` 分配设备张量并映射各层缓存视图，`csrc/engine/block_manager.hpp` 管块 ID、引用和生命周期。Benchmark 可在同一次引擎运行中复用推理前缀。 | 另有面向在线请求的 KV 持久化与复用服务，部署 Q&A 描述了主机侧 SWA cache、3FS 分页 KV 和过期回收。 |
| 阶段 | 离线默认 `NORMAL`，一个引擎推进图文、prefill 和 decode。还有 `PROMPT` 和 `COMPLETION` 枚举及 `init_pd_split()` 等扩展接口。 | 服务按视觉编码、Prefill、Decode 分开部署和调度，另设存储节点。完整的阶段间服务编排在开源说明列为外部能力。 |
| 负载均衡 | C++ scheduler 在引擎内选择批次，MoE EPLB 在 EP 组内调整专家布局。 | 线上还有跨 DP 副本的 prefill/decode 请求路由和视觉编码负载均衡。Q&A 描述的线上配置里，Prefill 通常是 EP/DP 2–8，Decode 是 EP/DP 64–128，并说明当时未启用 CP/TP。 |
| API 协议 | `LLM.generate()` 是离线 Python API。仓库的 HTTP 代码用于控制 profiling。 | API 编解码由独立的 `deepseek-recipe` 处理，将外部 API 消息映射成模型 token 序列。 |

[开源范围](../../README.md) · [部署 Q&A](../../doc/inference_deployment_qa.md) · [官方生产拓扑图](../../doc/images/architecture_overview.png) · [独立协议库](https://github.com/deepseek-ai/deepseek-recipe)

## 如何核对调用链和采集实际时间线

本机已验证仓库解压一致性以及 `python3 -B examples/offline_inference.py --help` 可执行。此处是 macOS arm64，官方支持的推理环境为 Linux、Python 3.12、GCC ≥ 13，搭配 NVIDIA SM100 与 CUDA ≥ 13.2，或 aarch64 上的 Huawei Ascend 950 与 CANN 9.3。因此本文的调用链来自源码静态核对，本机未构建扩展、下载模型权重或跑设备推理。[硬件与构建前置条件](../../README.md)

本地源码归档可直接用于阅读。上游构建脚本通过 Git 初始化 `vendor`，在符合条件的 Linux 机器上可用同一提交的 Git checkout 复现。以下是 NVIDIA 例子，设备数量按实际环境设置。

```bash
git clone https://github.com/deepseek-ai/DeepInfer.git DeepInfer-runtime
cd DeepInfer-runtime
git checkout 68f0edbe7f273b2465303b014a5b763b0d3643df
export DEEPINFER_ACCELERATOR=nvidia
./build.sh

export DEEPINFER_HF_MODEL_DIR=/path/to/DeepSeek-V4.1-Flash-1017
export RANK=0 WORLD_SIZE=1 CUDA_VISIBLE_DEVICES=0,1,2,3
python examples/offline_inference.py --ep 4 --check_structured_output
PROFILE=1 python examples/benchmark.py --ep 4
```

`benchmark.py` 在 rank 0 生成 Chrome Trace JSON，默认输出到 `tracing/`。单条导出时间线拼接 **2 个完整 prefill step 和 3 个稳态 decode step**。可通过 Perfetto 查看模型、MoE 通信、采样、后处理和设备图执行。官方说明 profiler 会改变 step 时长，吞吐应使用脚本在采集窗口之外打印的稳态指标。另外，报告的 decode tokens/s 使用草稿全接受的计量口径，真实接受率可结合离线示例输出理解。[Benchmark 采集与指标](../../examples/README.md#benchmark) · [Trace 导出](../../examples/_trace.py)

按代码定位最短路径，可依次打开 [`offline_inference.py`](../../examples/offline_inference.py)、[`entrypoints/llm.py`](../../deepinfer/entrypoints/llm.py)、[`engine/llm_engine.py`](../../deepinfer/engine/llm_engine.py)、[`csrc/engine/scheduler.hpp`](../../csrc/engine/scheduler.hpp)、[`worker/worker.py`](../../deepinfer/worker/worker.py)、[`worker/model_runner.py`](../../deepinfer/worker/model_runner.py) 和 [`models/deepseek.py`](../../deepinfer/model_executor/models/deepseek.py)。追性能时，从 `Worker.execute_model_step()` 区分 forward、sample 和 post-process，再进入对应的算子和通信路径。

## 混合长度请求怎样利用昇腾 950

调度让各 rank 拿到耗时接近的工作，变长算子按各请求的有效范围运行，异步执行缩短设备等待主机和通信的时间。算子融合改善单个 step 的执行效率，负载均衡改善所有 rank 一起推进时的尾部耗时。Decode 还会受 HBM 带宽、专家通信和同步制约，因此吞吐提升不能直接换算成 NPU 矩阵单元利用率。[部署调度与算子说明](../../doc/inference_deployment_qa.md) · [双平台运行时更新](../../README.md)

| 环节 | 如何控制不同长度造成的浪费 |
| --- | --- |
| 线上 Prefill 调度 | 先按总上下文长度分为 `<16K`、`16–64K`、`64–256K` 和 `≥256K` 四档，各档动态获得引擎额度。DP rank 按剩余计算配额接活。单 rank 依据拟合耗时 `cost(q,c)` 选择 chunk，其中 `q` 是本轮新算 token，`c` 是已经计算的前缀，同时受 32,768 token 和剩余时间预算约束。举例，同为 4K 新 token，已有 64K 前缀的请求和冷启动请求的 attention 工作量可能不同。这里的拟合时间策略来自线上说明。 |
| 公开版 Prefill 调度 | `_schedule_prefill()` 受剩余 batch token、序列数、总 `seqlen_k`、KV 块和对齐等约束切 chunk，图文还要保护图像边界。公开实现可直接看到这些容量约束和每条序列的 `q/k` 元数据。 |
| Decode | 线上路由同时平衡活跃请求数和总 KV 长度。前者影响每步的 MoE/GEMM 批规模，后者近似反映历史 attention 负载。设备侧通过 KV 分页、SWA 窗口与稀疏索引读取各自相关位置。投机解码启用变长验证时，按草稿置信度把验证 token 预算分给不同请求。 |
| Ascend 设备执行 | 变长 prefill 把本轮 query 在 token 维拼接，给每条请求保留长度和位置元数据，避免把上下文统一填充至最长请求。设备图、CP 和算子布局仍可能有各自的对齐。融合 Attention/Norm/RoPE/量化、Mega Gate、Mega-mHC、原生 DeepSelect 等减少算子启动和中间内存流量，ZOS 把一部分 CPU 后处理与设备执行重叠。 |

[线上 DP 路由和配额](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md#L133-L161) · [公开 Prefill 调度](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/csrc/engine/scheduler.hpp#L486-L546) · [变长稀疏 Attention](../../deepinfer/model_executor/layers/attention_backend.py) · [Ascend 950DT 更新](../../README.md#news)

昇腾的 `prepare_v4_decode_metadata.py` 按每条请求的 `seqlens_q`、`seqlens_k` 和块偏移构造有效 token 位置及 SWA 范围，`load_paged_kv_cache.py` 用源块和起止偏移搬对应的数据行。设备图可能将实际 token 数向上对齐到最近的捕获尺寸，gate 使用 `valid_token_mask` 处理补齐位置。[Ascend decode 元数据](../../deepinfer/model_executor/layers/tilelang_ops/asc/prepare_v4_decode_metadata.py) · [Ascend 分页 KV 读](../../deepinfer/model_executor/layers/tilelang_ops/asc/load_paged_kv_cache.py) · [设备图选择](../../deepinfer/worker/model_runner.py)

平衡 CP 是公开版可配能力，为长 prefill 把前、后片段镜像分配到多个 rank。官方 Q&A 描述的线上配置当时采用 DP+EP，说明 CP 虽能改善部分长请求的尾部延迟，也会增加通信、调度与 MoE 负载均衡成本。[线上并行取舍](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md#L45-L69) · [公开 CP 分片](../../deepinfer/model_executor/layers/tilelang_ops/asc/prepare_cp_mirror.py)

## V4.1 的 KV 生命周期与 P/D 交接

| 状态 | 在哪保存 | 在哪使用 |
| --- | --- | --- |
| 正在用的块 KV 和序列 state | Prefill 或 Decode 的设备 HBM。C++ 管 block ID 与生命周期，`GPUCacheInterface` 把物理张量切成各层缓存视图。 | 当前请求每步 attention 与压缩状态更新。 |
| 跨请求复用的全局分页 KV | **生产环境的专用 3FS SSD 集群**，由上层 `kvcache-store` 管读写与查找。内容包括压缩主 KV 和 indexer K。 | 入口先做前缀匹配，再读给 Prefill。官方披露的保留期按流量区分，Agent 约 72 小时，聊天约 7 天。 |
| 跨请求复用的 SWA KV | 产生它的机器的主机 DRAM。入口维护分片目录，远端命中可跨机拉取。只保留有复用价值的窗口，V4.1 的 decoder SWA 由 bounded replay 恢复并供当前请求使用。 | 主要服务活跃会话的短期复用。全局 KV 命中但 SWA 缺失时，回退一个 128-token 块做有界重放，保留可用的全局前缀。技术报告说明该重放恢复的是近似 SWA 状态。 |

[设备 KV 与状态视图](../../deepinfer/worker/cache_engine.py) · [存储与 SWA 命中规则](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md#L163-L245) · [V4.1 技术报告](https://arxiv.org/html/2609.19969v1#S3.SS2)

```mermaid
flowchart LR
    E[Entrypoint 做前缀元数据匹配] --> P[Prefill 计算缺失后缀]
    S[3FS 中的旧会话全局分页 KV] --> H[主机共享内存]
    H -->|按层换入| P
    W[近端或远端主机 DRAM 的 SWA] -->|命中时复用| P
    P -->|同一请求的全局块 KV 与 SWA| D[Decode 接续生成]
    D -->|新全局 KV 异步 write-back| S
```

1. **跨请求读前缀。** Entrypoint 对 `kvcache-store` 做 hash-chain 前缀匹配，命中长度参与路由。独立进程随后将命中的块从 3FS 读到主机共享内存，engine 尽量按层换入 HBM、与前向重叠。官方 Q&A 对 NVIDIA 路径明确写了这一段使用 GPUDirect RDMA 来搬细粒度块。主机共享内存在这里承担暂存，线上长期分页缓存的后端是 3FS。[前缀匹配与换入](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md#L173-L195)
2. **同一请求 P → D。** Prefill 对未命中的后缀补算，并准备当前请求的滑窗状态。官方拓扑画出 Prefill Service 到 Decode Service 的 KV 数据边，Q&A 进一步确认 **分页全局 KV 和 SWA KV 共用这条 P→D 路径**。Decode 接续时需要可用的完整 attention 上下文，网络实际发送的块是否可省掉接收端已有的部分，取决于交接实现。生成中的新全局 KV 可 write-back 到 3FS，供以后请求命中。[官方拓扑图](../../doc/images/architecture_overview.png) · [P→D 交接和本地 SWA](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md#L213-L231)
3. **源码给出了接续状态的布局。** `StateBlock` 分为可复用 SWA 与额外运行态两段。`select_state_slice_to_store(TO_CE=True)` 取完整 state，包括 decoder 侧 YoCo consumer SWA、`ca_state` 和 `ica_state` 压缩累积状态，允许在任意合法 token 边界交接。`TO_CE=False` 只取可复用 SWA，按 128-token 边界快照。Q&A 中 `20 × 134 × 528 B = 1,415,040 B` 是一个主机 SWA 快照的口径，完整交接还包含额外 state 与分页 KV。[StateBlock 布局](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/cache_engine.py#L160-L179) · [两条 state 切片路径](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/cache_engine.py#L709-L762)
4. **传输编排仍在公开范围之外。** `init_pd_split()`、`copy_decode_states()`、`send_processed_prompts()` 是公开引擎的预留接口。同一引擎里，最后 prefill 到首个 decode 的设备输入交接可从 ZOS 看到。线上 P→D 的 push/pull 选择、目标块地址交换、传输完成通知和 Ascend 的卡间协议，当前公开代码和 Q&A 未给出足够细节。[P/D 接口](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/engine/llm_engine.py#L816-L878) · [ZOS 描述](../../doc/inference_deployment_qa.md#asynchronous-scheduling-zero-overhead-batch-scheduler)

**DualPath 是一份可把传输机制读到更细的研究实现。** 论文里的 P-read 走 `存储 → P 主机 → P HBM`，P 逐层计算后把命中与新增 KV 交给 D 缓冲。D-read 走 `存储 → D 主机 → 经计算网 RDMA 给 P`，此时 D 已持有命中 KV，P 算完后只补传缺失部分。在两条路径中，D 凑齐后再进入 decode。论文基于 DeepSeek-V3.2 工作负载，V4.1 Q&A 明确引用的是其 Decode 负载均衡思路。论文的数据平面可用来理解一种可实现的路径，V4.1 生产是否沿用全部步骤仍需独立证据。[DualPath §4.1 与 §5](https://arxiv.org/html/2602.21548v1#S4.SS1) · [V4.1 的引用位置](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md#L133-L161)

## 3FS、Mooncake、HiCache、LMCache 的位置

| 组件 | 负责哪一层 | 与 DeepSeek 这套部署的对应关系 |
| --- | --- | --- |
| 3FS | 通用分布式文件系统，提供共享 SSD 空间、高带宽 I/O 与存储冗余。 | 给 V4.1 的 `kvcache-store` 提供长期分页 KV 存储。前缀匹配、SWA 命中和 P/D 调度属于上层。 [3FS 官方仓库](https://github.com/deepseek-ai/3FS) |
| Mooncake Store | 面向 KV 等对象的分布式存储，提供对象目录、位置、分片、副本与淘汰，常用分布式 DRAM 热路径，也可扩展至 SSD、分布式文件系统或对象存储。 | 功能上更接近共享缓存服务。Mooncake 文档支持把 `hf3fs` 配成 Store 的一个 DFS 后端。 [Store 架构](https://kvcache-ai.github.io/Mooncake/design/store/mooncake-store.html) · [后端实现](https://kvcache-ai.github.io/Mooncake/design/store/ssd-offload.html) |
| Mooncake Transfer Engine | 注册缓冲区之间的批量传输库，根据拓扑支持 RDMA 等传输，可单独用于 P/D 交接。 | 与 P/D 的数据传输层对应。SGLang 可以同时用 Transfer Engine 搬本次请求的 KV，用 Mooncake Store 保存跨请求的分页 KV。 [Transfer Engine](https://kvcache-ai.github.io/Mooncake/design/architecture.html) · [SGLang 集成](https://kvcache-ai.github.io/Mooncake/deployment/integrations/sglang/) |
| SGLang HiCache | SGLang 内建的 Radix 前缀与分层缓存管理。L1 是设备内存，L2 是主机内存，L3 可选外部存储。上层负责前缀查找、预取、写入和淘汰。 | 对应引擎层缓存管理，可连接 `mooncake` 或 `hf3fs` 等 L3 backend。DeepSeek 的主机 SWA 池保存的是具有短时复用价值的特定状态。 [HiCache 设计](https://docs.sglang.io/docs/advanced_features/hicache_design) · [L3 后端](https://sgl-project.github.io/advanced_features/hicache_storage_runtime_attach_detach.html) |
| LMCache | 通过 connector 接入推理引擎的 KV 复用与搬运层。支持 CPU、磁盘与远端存储，也提供 CacheBlend 和 P/D 传输。 | 可使用 Mooncake Store 做后端，也有 NIXL 的 `HF3FS` 存储适配。官方 P/D 示例走 NIXL，跨请求缓存与 P/D 传输可以配置为不同路径。 [LMCache 概览](https://docs.lmcache.ai/) · [HF3FS 后端](https://docs.lmcache.ai/dev/kv_cache/storage_backends/nixl.html) · [P/D 例子](https://docs.lmcache.ai/getting_started/quickstart/disaggregated_prefill.html) |

Mooncake 的原始 Kimi 系统论文还包含全局调度器 Conductor，将已有前缀所在位置、Prefill 计算负载和首 token 延迟一起考虑。V4.1 Q&A 描述的 3FS 策略让任意 Prefill 机都能获取全局分页 KV，Prefill 组可按计算配额取活，降低对前缀所在计算节点的依赖。[Mooncake 原始论文](https://www.usenix.org/conference/fast25/presentation/qin) · [DeepSeek Prefill 路由](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/doc/inference_deployment_qa.md#L133-L143)

同一模型也可以接不同传输与存储组件。以 vLLM Ascend 的 V4.1-Flash 部署示例为例，`MultiConnector` 组合 Mooncake connector 做 P→D 和 `AscendStoreConnector` 接 Memcache 做跨请求前缀池。这是另一套明确公开的昇腾部署方案。[vLLM Ascend 部署指南](https://docs.vllm.ai/projects/ascend/en/v0.32.0rc/tutorials/models/DeepSeek-V4.1-Flash.html)

## MoE 怎样降低昇腾的计算和通信瓶颈

- **把 token 送给专家，并减少来回搬运。** 每层先执行 gate/top-k，再将 token 激活 dispatch 到专家所在 rank，运行分组 GEMM，最后按路由权重 combine。昇腾走 DeepEP-Ascend 与 DeepGEMM-Ascend。参考配置下路由专家用 MXFP4 权重并支持 FP8 activation。满足低精度类型和同一 scale-up 域条件时可用 MegaMoE 融合专家计算与通信，NPU decode 对该路径开启 `low_latency`。分步路径按各专家实际收到的 token 数运行 grouped GEMM，其中 NPU prefill 可为按实际收到的数量分配通信缓冲主动同步一次。[MoE 分派](../../deepinfer/model_executor/models/v4_modules/mlp.py) · [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend) · [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend)
- **按阶段用不同 EP 规模。** Prefill 一次处理大量 token，较小 EP 已能形成有效的专家批，同时缩小通信域。Decode 每步 token 较少，宽 EP 减少单卡驻留和每步读取的专家权重，让带宽瓶颈缓解。再扩大 EP 时，跨 rank 通信和同步会吞掉一部分收益。官方部署给出的量级分别为 EP2–8 与 EP64–128，属于其线上配置描述。[EP 配置和拐点](../../doc/inference_deployment_qa.md)
- **让热门专家有多个物理槽。** gate 仍选原来的逻辑专家。EPLB 统计各专家收到的 token，把冗余槽分给热门专家，再把同一逻辑专家的路由分到物理副本。Ascend 的组内专家权重搬运可用 SHMEM UDMA。`moe_lb` 看最忙 rank 相对平均值的负载，可以与请求长度路由分开观察。[逻辑到物理专家映射](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/model_executor/models/v4_modules/mlp.py#L190-L211) · [EPLB 策略](../../deepinfer/model_executor/eplb/policy.py) · [Ascend 权重搬运](../../deepinfer/model_executor/eplb/shuffle.py)

MoE 层里的 EP dispatch/combine 搬 **新 token 的激活**，EPLB 重排时搬 **专家权重**，P/D 交接搬 **attention KV 和序列状态**。三个流量的时机和参与者不同。P 和 D 可以采用不同的 EP 规模，各自由阶段内的专家组路由激活。DeepSeek 技术报告给 V4.1 的全局 KV 口径约为 **890 B/token**，可反映压缩对跨阶段数据量的影响。整次交接的实际字节还取决于 SWA、块布局、协议和接收端已有状态。[V4.1 技术报告](https://arxiv.org/html/2609.19969v1) · [官方 P/D 拓扑](../../doc/images/architecture_overview.png)
