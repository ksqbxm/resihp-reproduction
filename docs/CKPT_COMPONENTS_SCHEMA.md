# ckpt_components.json v1

[运行顺序、分配与回传](CKPT_COMPONENTS.md)。本文件解释 CPU 校验器从分项实测重建的字段。未完成整套试验不会生成有效总表。C1 独立验收，不参与 14B 汇总。

## C1–C4 运行前核对

**C1** 固定 aab2667506498562c0cae83e16112265ad03cc38。原版 32 卡 nofault、single 的量级对照由 compare_ckpt_c1.py 写出每个分量的原值、Megatron 参考秒数、差值、比值、读写分布与源文件 SHA-256。未上机前没有实测值。

**C2** 核对依据是 SOFT 75c136c733e0a659442d044837e0457e4e921e1e 的 experiments/e2e_eval/chain_planner.py、config.py，和本仓 qwen、parallel/pp、qwen_state、component_contract。这里使用链式工作负载的初始拓扑；旧版 atomic256 的 14B 预设不能直接代用。

| 项目 | 当前 ckpt 实现与差异 |
|---|---|
| 模型 | Qwen3-14B，40 层，hidden 5120，FFN 17408，40 头，8 组，kv 128，GQA、Q/K RMSNorm、RoPE 1e6、SwiGLU、词嵌入与输出不共享，TP8 填充词表 152576。按本仓 Qwen 实现、随机初始化，内核与随机数实现不保证跟 Megatron 逐位相等。|
| 并行 | 256 卡 TP8×PP4×DP8，四段各 10 层，GBS128，mbs 1，seq 2048，bf16。DP8、4、2、1 时每副本分别 16、32、64、128 个 microbatch。缩容只改变 DP，保持每次更新的全局样本序列。|
| 重算与通信 | 每个 Transformer block 全重算，对应 full/uniform/1。关闭梯度重叠、sequence parallel、性能计时器，TORCH_COMPILE_DISABLE=1。梯度按逻辑分片阻塞归约，保留真实进程组建立与预热。测量使用步骤边界、现有提交和 I/O 事件。|
| 优化器 | 双方均不用 distributed optimizer。Adam 解耦权重衰减 0.01，本仓 torch.optim.AdamW。β 为 0.9/0.999，eps 1e-8，clip 1，FP32 主参数、梯度、两个矩，初始 std 0.02，dropout 0.1。梯度不写盘。每个 DP 副本有完整优化器状态，只存副本 0，加载时由新逻辑 rank 直接读自己的切片并恢复步号。|
| LR | 无 warmup，18 步 cosine，1e-5 至 1e-6。记录实际每步 LR。第 i 步按 min(i−1,18) 代入 cosine，19、20 步保持下限。M1/M4 的 20 步数据窗口比 18 步标准导出长，M2 做 6 次更新，M3 从第 6 步恢复并做 8 次更新。|
| 数据 | /public/home/qianyj1/yuhui/data/qwen-alpaca/alpaca_text_document，tokenizer 为 /public/home/qianyj1/yuhui/models/Qwen3-8B，seed 1234，split 98,1,1。只读共享样本，不启用评估，核验原始文件、元数据、五数组、前八样本锚点。样本数至少 2560，若发布更多只取相同前缀。|

**C3** agent 对真实子进程调用 poll，首次读到目标进程退出即为检测，轮询周期 20 ms，实际延迟还含调度和轮询开销。无需等待 NCCL 超时。通知控制器和清理另计。第 0 节点的 rank 7 通过本地 CPU/Gloo 双进程测试覆盖，正式 M3 仍只注入冻结事件 rank 34。

**C4** 14,774,860,800 个独立参数，每参数 2+4+4+4 字节，共 206,848,051,200 字节。索引记录与块尾预算 15,934,464 字节，合计估算 206,863,985,664。加 200,000,000,000 预留为 406,863,985,664，执行门槛取 410,000,000,000。达到门槛时预计写后至少 203,136,014,336 字节。每份实际字节用实测分片加索引，空间检查不保证其他作业不会同时占用空间。

## 数据结构

所有 *_s 时间量为秒，*_ns 为纳秒，*_bytes 为字节，吞吐为每秒全局样本数，CV 为总体标准差除以均值。物理编号从零开始，训练迭代和 fault_index 从一开始。各进程使用自身单调时钟，禁止将不同机器的本地时间戳相减。

| 字段 | 含义与约束 |
|---|---|
| schema_version、method、runtime | 1、ckpt_restart、resihp |
| provenance | commit 为 M2 及后续 GPU 分项的 SHA-40，soft_commit 为冻结合同来源。sources 按分项记录实际 commit、原始运行目录、相对文件和 SHA-256。仅允许修复前 63addc0 的 M5 和 M1 跨版本沿用。faults_sha256 含七份 JSON。evidence 保留输入和有效模型身份。|
| training_contract、training_fingerprint | 初始公共训练合同及其与输入哈希、有效模型、样本锚点的联合 SHA-256。实际 DP、节点、物理映射和 microbatch 数见 attempts。|
| baseline、scaled_training.m4dp4 / m4dp2 / m4dp1 | 各 20 步，累计 2560 样本。windows.all_20 是 SOFT 全部 20 步口径，windows.steady 为第 4–20 步。各含 iterations、median_s、mean_s、std_s、cv 和 samples_per_s。t0_all_20_s 和 t0_s 分别为两窗口中位数。|
| steps、checkpoint_training | 第一步从 rank 0 的 step_start 至 commit，此后 duration_s 从上次 commit 至本次 commit，含步间间隙。interval_start_ns、start_ns、end_ns 和 train_step_s 同时给出。另有 lr、loss、consumed_samples、effective_tokens、samples_sha256、128/duration_s 和按逻辑 rank 排列的峰值显存 peak_bytes_by_rank。显存取 torch.cuda.max_memory_allocated。M2 训练步含保存，不能代替 t0。|
| checkpoint_saves | 依次为 M2 第 4、5、6 步，前三步训练后连续同步保存，累计 768 样本。disk_space 保存两次 df 的结果与预算。retained 只有末次为真，记录 index_sha256。前两次另存 cleanup 计时及文件数，清理在保存计时外。|
| restarts.m3a / m3b | attempts 给出前后两代的物理节点与端口。preload 和 load 区分故障前加载与真正重启加载。相同 step-6 存档，恢复游标 768，提交第 7–14 步，新增 1024，累计 1792 样本。m3a 同节点复启模拟备用机，未测分配或换机等待。m3b 去掉物理节点 4，余下取前 16 个完好节点。|
| cache_effects | 给出实际写入节点、预读节点和偏差方向。各读取 rank 的 node_wrote_checkpoint、node_preloaded 标记节点是否参与过写、预读。approximate_age_s 用 Unix 时间粗估存档年龄，不用于恢复耗时。|
| shrink_paths | A-11、A-22、A-33、B-11 逐事件保留原字段，附 damaged_nodes、intact_nodes、active_nodes、dp、active_gpus、idle_hit、repeated_node_hit。按原物理 rank 除 8，累计去重损坏节点。取满足 4d ≤ 完好节点数且 d 整除 128 的最大 d，卡数 32d。从剩余节点按物理顺序选择，闲置或重复命中也记录。|
| validation | 状态、8 个分项和 114 个路径事件。独立 validation.json 另有提交、训练指纹、总表文件哈希。|

## 保存、加载和重启计时

NFSv3 修复后的 attempts[].endpoint 额外包含 transport=tcp、agents、bootstrap_port 和 exchange_s。控制器收到全部节点确认后才发布审计回执。exchange_s 是地址交换耗时，包含在进程启动中，不重复加入分段总和。旧版 M1 保留原有端口回执。

- ranks 数组含 physical rank（rank）、logical_rank、node、start_ns、end_ns、duration_s、bytes、index_bytes、tensor_bytes、bytes_per_s。I/O 汇总含 min_s、p50_s、p95_s、max_s、slowest_rank、bytes、bytes_per_s、effective_gb_s 及 effective_gib_s。
- 保存从发起到所有分片 fsync、原子重命名、rank 0 发布索引并通知完成。同步路径下 save_s、total_write_s 和 blocking_s 均为跨卡最大阻塞时间。rank 0 的 publish_from_start_s 单列至原子发布的本地时间。writer_active 只在物理 0–31 为真。移除前核对本次新建目录、文件白名单、inode、链接数和大小。永不递归删除。
- load_s 取各卡从读索引至完成状态安装和设备同步的最大时间。各副本读取所有 TP 共享 norm，单副本张量共 206,889,697,280 字节。DP8、DP4 张量各读 1,655,117,578,240、827,558,789,120 字节，另加每 rank 一次索引。有效带宽为累计应用字节除以跨卡最大耗时。logical_bytes_per_s 用一份去重张量作分子。两者均无法证明物理存储介质流量。by_writer_node 按写入节点分层统计。
- A-11 第一次故障在节点 4 本地卡 2。故障前预载结束并确认所有 worker 就绪后，以受害者步首为起点，目标偏移为 0.20239074186485384 × M1 第 4–20 步中位数。记录 target_fraction、actual_fraction、offset_error_s。实际分数也以同一参考步长为分母。故障打断的步无法观测完整时长。若首代提交第 7 步、早退或超过参考步长，拒收。
- clock.stages_ns 用故障主机同一个单调时钟。target_start、injected、detected 来自本机 worker 与 agent，核对 boot ID 和时间命名空间。其余为常驻 CPU 观察进程的 TCP 到达时刻，包含通知延迟。clock.sources_ns 留作诊断。phase_ns 和 phases_s 顺序分解为检测、通知、清理、启动进程、world、通信组、模型与优化器、加载、加载后就绪、8 个训练步和 7 个步间间隙。world 后的设备核对及布局建立归入 groups_init。加载阶段含跨卡进度确认和观察传输，和逐卡 load_s 的边界有差异。
- wall_s 为 injected 至 commit_14，phase_ns 总和必须与该纳秒差精确相等。time_to_first_commit_s 截至 commit_7。restart_init_s 为进程、world、组、模型与优化器之和。warmup 逐列给出前 3 步相对 steady（10–14 步中位数）的有符号增量，保留负值。它们和 step 时长重叠，不能再次加入墙钟。训练步统计一直用 rank 0 本地时钟，墙钟分解一直用观察时钟。
- 分项原始 measurements.json 的 steps[].workers 保存所有 rank 的训练证据及样本见证，attempts 含退出码、加载和恢复记录，storage 含保存、空间与清理记录。验收从原始证据重算，逐步查齐 rank、连续优化器步、128 个不重不漏的样本、有效 token、有限损失、显存和跨分项相同样本哈希。启动成功、done 文件或零退出码均不足以通过。

## 跨仓防复发检查

SOFT 的 handoff_rank0_dataloader.md 记录了 rank 0 缺 loader 导致 do_train=False 广播的静默空跑，相关修复为 54ffab8。ckpt 和 ResiHP 都从 Samples 的只读 mmap 按游标取数，无此布尔广播；Chameleon 的独立数据及控制流程也没有这条 Megatron 路径。四者仍可能因输入不足、配置或导出器只看结束状态而误收空跑。ckpt 强制核验实际更新数、样本和提交。其余三仓建议同样核对每段新增和累计样本。本次只读排查，未修改其他仓库。
