# ckpt_components.json v2

[运行顺序、分配与回传](CKPT_COMPONENTS.md)。本文件解释 CPU 校验器从分项实测重建的字段。小结果包的 validation.scope 为 small，完整包为 full。C1 独立验收，不参与 14B 汇总。

## C1–C4 运行前核对

**C1** 固定 aab2667506498562c0cae83e16112265ad03cc38。原版 32 卡 nofault、single 的量级对照由 compare_ckpt_c1.py 写出每个分量的原值、Megatron 参考秒数、差值、比值、读写分布与源文件 SHA-256。未上机前没有实测值。

**C2** 冻结故障和独立 Megatron 参考的来源均为 SOFT 5358fc663b423f0dee5a85ab2128abdc1b8bc2c0。64、128 卡各运行两套原生参考。native_tp4 与 ckpt 同布局，native_tp1 按 Chameleon 的 27 个单层段、4 个三层段、末尾 1 个单层段分配，词表整除参数为 1024。native_references 保存合同、指纹及逐步证据。入口为 HCU 适配的均匀 pretrain_gpt.py，保留原生训练路径。外层在数据集构建时接入验签缓存并按副本连续映射，在 forward_step 取样本见证，在 train_step 和 training_log 读取学习率、进度、时间和峰值，rank 0 发送就绪与最终提交信号。

| 项目 | 当前 ckpt 实现与差异 |
|---|---|
| 模型 | Qwen3-14B，40 层，hidden 5120，FFN 17408，40 头，8 组，kv 128，GQA、Q/K RMSNorm、RoPE 1e6、SwiGLU、词嵌入与输出不共享，显式词表 152576，等效于 TP4 下 Megatron 的 --make-vocab-size-divisible-by 256。按本仓 Qwen 实现、随机初始化，内核与随机数实现不保证跟 Megatron 逐位相等。|
| 并行 | 64、128、256 卡 TP4×PP8×DP2/4/8，八段各 5 层，GBS 256/512/1024，mbs 1，seq 2048，bf16。初始每副本 128 个微批，缩容后为原 GBS 除以实际 DP。|
| 重算与通信 | 每个 Transformer block 全重算，对应 full/uniform/1。关闭梯度重叠、sequence parallel、性能计时器，TORCH_COMPILE_DISABLE=1。梯度按逻辑分片阻塞归约，保留真实进程组建立与预热。测量使用步骤边界、现有提交和 I/O 事件。|
| 优化器 | ckpt 不用 distributed optimizer。Adam 解耦权重衰减 0.01，本仓 torch.optim.AdamW。β 为 0.9/0.999，eps 1e-8，clip 1，FP32 主参数、梯度、两个矩，初始 std 0.02，dropout 0.1。梯度不写盘。每个 DP 副本有完整优化器状态，只存副本 0，加载时由新逻辑 rank 直接读自己的切片并恢复步号。|
| LR | 64、128、256 卡固定衰减长度 L 为 92、164、308，独立于训练步数。预热 0，已提交 s 步时下一次更新使用 1e-6 + 4.5e-6 × (1 + cos(π × min(s/L, 1)))。lr 为本次实际使用值，learning_rate 为提交后的下一步值，ckpt 按合同推导，原生参考读取调度后参数。失败前缀不推进持久游标。|
| 数据 | /public/home/qianyj1/yuhui/data/qwen-alpaca/alpaca_text_document，tokenizer 为 /public/home/qianyj1/yuhui/models/Qwen3-8B，seed 1234，split 98,1,1。只读共享样本，不启用评估，核验原始文件、元数据、五数组、前八样本锚点。缓存合同为 1500 个 128 行源批次，训练按 192000 行循环读取。|

**C3** agent 对真实子进程调用 poll，首次读到目标进程退出即为检测，轮询周期 20 ms，实际延迟还含调度和轮询开销。无需等待 NCCL 超时。通知控制器和清理另计。第 0 节点的 rank 7 通过本地 CPU/Gloo 双进程测试覆盖，正式 M3 对应 rank 9、17、33。

**C4** 14,774,860,800 个独立参数，每参数 2+4+4+4 字节，共 206,848,051,200 字节。索引记录与块尾预算 15,934,464 字节，合计估算 206,863,985,664。加本轮 60,000,000,000 字节预留，M2 每次写入前要求至少 266,863,985,664 字节。M3a、M3b、M4 各需至少 60,000,000,000 字节。准备、M5、M1、原生参考和两类测量打包均需 30,000,000,000 字节。每份实际字节用实测分片加索引，空间检查不保证其他作业不会同时占用空间。

## 数据结构

所有 *_s 时间量为秒，*_ns 为纳秒，*_bytes 为字节，吞吐为每秒全局样本数，CV 为总体标准差除以均值。物理编号从零开始，训练迭代和 fault_index 从一开始。各进程使用自身单调时钟，禁止将不同机器的本地时间戳相减。

| 字段 | 含义与约束 |
|---|---|
| schema_version、method、runtime | 2、ckpt_restart、resihp |
| provenance | 完整包 commit 为 M2–M4 共用的 SHA-40。小包优先采用本版已完成的参考或 M1。M5、M1 和原生参考可沿用 2eb7513、82e1a2d 或 46cbee1，M5 和 M1 还可沿用 731d83d 或 dd6b0a1。soft_commit 为冻结故障来源。sources 按分项记录实际 commit、原始运行目录（含重试编号）、相对文件和 SHA-256。指定排除主机时，provenance.slurm 各阶段的 excluded_nodes 记录排除名单。不接受旧合同的分项。faults_sha256 含 v2 完整清单的十份 JSON。evidence 保留输入和有效模型身份。|
| provenance.slurm | 按阶段记录作业白名单 jobids、启动复查时刻 checked_at_ns 和 steps。每行的 nodes 共用该行的 jobid、step_id 和复查时 remaining_s（无限时为 null）。role 区分 train 与 observer，attempt 为 0、1 或计时进程的 null。原始 measurements 的 slurm.plan 保留主机归属和时限条件，原 jobid 表示首节点归属。旧版缺失的 step 不补造。|
| provenance.node_changes | 同一节点数下优先对照 M1，否则对照首个同节点数的阶段。reference 和 attempt 用阶段名及代号标识，removed、added 为主机差集。仅含旧版测量的包保留原格式。|
| training_contract、training_fingerprint | 初始公共训练合同及其与输入哈希、有效模型、样本锚点的联合 SHA-256。rank_map 按逻辑 rank 列出 [副本, PP 段, TP 内序号]，另存映射与 layout v2 的 SHA-256。每次启动的实际 DP、节点、physical_ranks 和 microbatch 数见 attempts，M2 对应 checkpoint_attempt。|
| baseline | M1 训练 20 步共 20 × GBS 条样本，batch_sha256 为首批完整摘要，step_2_20_s 为第 2–20 步原始时长。windows.all_20、from_2、steady 分别为 1–20、2–20、4–20 步。与 SOFT 比较用 from_2，故障注入用 steady。|
| scaled_training.m4dp4 / m4dp2 / m4dp1 | 只测小于初始 DP 的档位，每项 8 步共 8 × GBS 条样本。windows.all_8 含原始 8 步统计，from_2 为第 2–8 步，steady 为第 4–8 步。|
| windows | n、iterations、median_s、mean_s、std_s、cv。samples_per_s 为 GBS 除以中位数，window_samples_per_s 为总样本除以总时间。t0_s 使用 steady 的中位数。|
| steps、checkpoint_training | 第一步从 rank 0 的 step_start 至 commit，此后 duration_s 从上次 commit 至本次 commit，含步间间隙。interval_start_ns、start_ns、end_ns 和 train_step_s 同时给出。另有 commit_wall_ns（Unix 时间）、active_gpus、lr、learning_rate、loss、consumed_samples、effective_tokens、samples_sha256、GBS/duration_s 和按逻辑 rank 排列的峰值显存 peak_bytes_by_rank。显存取 torch.cuda.max_memory_allocated。M2 训练步含保存，不能代替 t0。|
| checkpoint_saves | 依次为 M2 第 4、5、6 步，前三步训练后连续同步保存，累计 6 × GBS 样本。disk_space 保存两次 df 的结果与预算。retained 只有末次为真，记录 index_sha256。前两次另存 cleanup 计时及文件数，清理在保存计时外。|
| restarts.m3a / m3b | attempts 给出前后两代的物理节点与端口。preload 和 load 区分故障前加载与真正重启加载。相同 step-6 存档，恢复游标 6 × GBS，提交第 7–14 步，新增 8 × GBS 样本。m3a 同节点复启模拟备用机，未测分配或换机等待。m3b 剔除目标所在节点后恢复至 32/64/128 卡。完整回滚步数 wasted_steps 和 rolled_back_s 均为 0，未提交的第 7 步耗时 interrupted_s 计入 wasted_s，与故障后的恢复墙钟分开。|
| cache_effects | 给出实际写入节点、预读节点和偏差方向。各读取 rank 的 node_wrote_checkpoint、node_preloaded 标记节点是否参与过写、预读。approximate_age_s 用 Unix 时间粗估存档年龄，不用于恢复耗时。|
| shrink_paths | 64、128 卡各两条，256 卡四条。每个事件仅从上次布局的活动物理卡映射。cumulative_lost 对完整物理目标去重，单卡故障只计一张物理损失。按原物理编号顺选完好节点，取满足 4d ≤ 完好节点数且 d 整除 GBS 的最大 d。DP=0 记 infeasible，后续事件保留为 not_run。|
| validation | 状态、范围、实际分项、事件总数、已映射数和无法继续的事件数。独立 validation.json 另有提交、训练指纹、总表文件哈希。|

## 数据循环与对比

- 以 s 表示已提交步数，第 i 个样本从 0 开始计，行号为 `(s × GBS + i) mod 192000`。按副本顺序拼接输入端见证，跨界时保留消费顺序。GBS1024 的第 188 步先取末尾 512 行再取前 512 行。累计样本与恢复游标不取模。
- evidence.export_effective_model 来自旧的 GBS128 样本导出，effective_model 表示实际训练。batch_sha256 是原始 1500 项摘要。逐步按 2、4 或 8 个 128 行块核验，再对全批完整见证计算 samples_sha256。每行见证含缓存 ID、有效标签数、tokens / labels / loss_mask 原始字节联合 SHA-256。
- M1 与原生参考的第 2–20 步对比由用户离线完成，运行中无性能放行门槛。
- M1 未采集梯度同步暴露时间。现有日志没有最后一次反向结束及 AdamW 开始两个时间戳，整步时间不能拆出该区间。

## 保存、加载和重启计时

NFSv3 修复后的 attempts[].endpoint 额外包含 transport=tcp、agents、bootstrap_port 和 exchange_s。控制器收到全部节点确认后才发布审计回执。exchange_s 是地址交换耗时，包含在进程启动中，不重复加入分段总和。每项都必须提供 TCP 会合证据。

- ranks 数组含 physical rank（rank）、logical_rank、node、start_ns、end_ns、duration_s、bytes、index_bytes、tensor_bytes、bytes_per_s。I/O 汇总含 min_s、p50_s、p95_s、max_s、slowest_rank、bytes、bytes_per_s、effective_gb_s 及 effective_gib_s。
- 保存从发起到所有分片 fsync、原子重命名、rank 0 发布索引并通知完成。同步路径下 save_s、total_write_s 和 blocking_s 均为跨卡最大阻塞时间。rank 0 的 publish_from_start_s 单列至原子发布的本地时间。writer_active 只在物理 0–31 为真。移除前核对本次新建目录、文件白名单、inode、链接数和大小。永不递归删除。
- load_s 取各卡从读索引至完成状态安装和设备同步的最大时间。各副本读取所有 TP 共享 norm，单副本张量共 206,865,899,520 字节。DP8、DP4 张量各读 1,654,927,196,160、827,463,598,080 字节，另加每 rank 一次索引。有效带宽为累计应用字节除以跨卡最大耗时。logical_bytes_per_s 用一份去重张量作分子。两者均无法证明物理存储介质流量。by_writer_node 按写入节点分层统计。
- 各规模 A-11 第一次故障分别在节点 1、2、4 的本地卡 1。故障前预载结束并确认所有 worker 就绪后，以受害者步首为起点，目标偏移为 0.20239074186485384 × M1 第 4–20 步中位数。记录 target_fraction、actual_fraction、offset_error_s。实际分数也以同一参考步长为分母。故障打断的步无法观测完整时长。若首代提交第 7 步、早退或超过参考步长，拒收。
- clock.stages_ns 用故障主机同一个单调时钟。target_start、injected、detected 来自本机 worker 与 agent，核对 boot ID 和时间命名空间。其余为常驻 CPU 观察进程的 TCP 到达时刻，包含通知延迟。clock.sources_ns 留作诊断。phase_ns 和 phases_s 顺序分解为检测、通知、清理、启动进程、world、通信组、模型与优化器、加载、加载后就绪、8 个训练步和 7 个步间间隙。world 后的设备核对及布局建立归入 groups_init。加载阶段含跨卡进度确认和观察传输，和逐卡 load_s 的边界有差异。
- wall_s 为 injected 至 commit_14，phase_ns 总和必须与该纳秒差精确相等。time_to_first_commit_s 截至 commit_7。restart_init_s 为进程、world、组、模型与优化器之和。warmup 逐列给出前 3 步相对 steady（10–14 步中位数）的有符号增量，保留负值。它们和 step 时长重叠，不能再次加入墙钟。训练步统计一直用 rank 0 本地时钟，墙钟分解一直用观察时钟。
- 分项原始 measurements.json 的 steps[].workers 保存所有 rank 的训练证据及样本见证，attempts 含退出码、加载和恢复记录，storage 含保存、空间与清理记录。验收从原始证据重算，逐步查齐 rank、连续优化器步、GBS 个不重不漏且顺序正确的样本、有效 token、有限损失、显存和跨分项相同样本哈希。启动成功、done 文件或零退出码均不足以通过。

## M3a、M3b 重启计时复核

含 `clock.timing_version = 1` 的新测量可直接查看 M3 的 `measurements/measurements.json` 中的 `recovery_timing`。完整包在 `restarts.m3a.recovery_timing` 和 `restarts.m3b.recovery_timing` 增补下列字段。旧包只有接收端分段，不能事后推断各项开销。M1、M2、M4、原生参考和固定版本的 C1 口径不变。

- `windows.commit_7` 与 `windows.commit_14` 分别从故障注入到首次恢复提交、最后一次提交。两者共用起点，不可相加。预读及其屏障、注入前这一步已经执行的时间、最后一条提交后的收尾、压包与校验均不在这两个窗口内。原始 `wall_s` 和 `time_to_first_commit_s` 仍含实际等待。
- 观察端相邻时间戳之差的和等于首尾之差，单凭这点无法检出内部漏计。独立分项和 `timers_ns` 只采用观察端的检测和通知，接着使用 supervisor 记录的事件写入与杀进程到回收、登录节点清理核验和重启准备、重启头节点容器内探测、会合和 rank 0 启动、rank 0 的各段操作和测量开销。不同主机之间只比较时长。每个计时区间均有原始起止时间，按本进程事件顺序校验，拒绝缺项、负时长和重叠。
- `wall_minus_timers_ns = wall_ns - timers_ns` 保留符号。它等于 `before_worker.drain_uncovered_ns + before_worker.launch_uncovered_ns + worker_uncovered_ns + receipt_delta_ns`。前两项主要覆盖旧容器和 Slurm step 排空、调度和新容器启动、日志收尾以及跨机通知边界差。第三项为 rank 0 发送端窗口内没有单列计时器的间隙。最后一项是接收端与发送端从 worker_ready 到该次提交的时长之差，可能为负。校验器核对这条等式，保留实际残差，不把残差填入训练时间。
- `prefix_ns` 为注入至 worker_ready 的观察端时长。`worker_ns` 为 rank 0 发送端从 worker_ready 到提交的时长，等于 `worker_operations_ns + worker_harness_ns + worker_uncovered_ns`。外层墙钟等于 `prefix_ns + worker_ns + receipt_delta_ns`。窗口关闭的那次 TCP 发送从发送端终点才开始，只有后续窗口计入它。
- `before_worker.kill_reap_ns` 从发出全停请求到 supervisor 确认所有旧进程退出。旧进程销毁设备上下文，没有单独的驱动显存释放完成事件，不能把此项当作纯显存释放耗时。`probe_to_spawn_ns` 从容器探测结束到拉起首个 worker，含会合。`rank0_bootstrap_ns` 从父进程调用 Popen 前到 worker_ready，含解释器导入、设备选择及初检。
- `rank0_ns` 给出本地主机调用时长。模型参数、优化器和 FP32 主副本、流水线、数据打开分别计入 model_build、optimizer_build、pipeline_build、samples_open。Adam 状态分配 adam_state_alloc 位于加载之内，与 index_read_parse、shards_read_install、install_sync 一起落在逐卡 load_s 的边界内。load_consensus 是安装之后的跨卡进度确认。不能把这些子项与 load_s 或观察端 load 叠加。未新增设备同步，异步设备工作可能在后续同步点才完成。
- `steps` 逐步给出发送端 step_start 到 commit 的操作、测量开销、未覆盖时间和接收时差。train、device_sync、commit_gather、commit_verify 对应训练调用、已有设备同步、提交进度与样本见证交换、提交校验。device_check_sync 是组建通信组前的设备信息交换。这些调用包含训练依赖或在等其他卡，全部保留并单列。不能把同步时长全部当作测试开销扣除。
- `worker_harness_ns` 只合计 rank 0 在窗口内的 TCP 标记发送、运行环境与布局取证、就绪通知和步起止取证。`harness` 另列控制端写事件、发送通知、登录端核验和准备、各节点退出回执与容器探测、逐卡延后刷新日志。节点数组按本次 attempt 的 nodes 顺序，逐卡数组按逻辑 rank。多节点写入与等待可以并行，不能对这些数组求和后从墙钟扣减。实测耗时无法直接还原完全移除测量代码的反事实时长。
- 原始区间保存在每次 M3 的 `measurements/measurements.json` 中，分别位于 attempts[0].reap_timing、slurm.restart_timing、两代 node_timing_ns 和 attempts[1].restart_timing。后者的 spans_ns 逐卡记录原始起止纳秒。新一代 worker 在 shutdown 后才打开并刷新事件文件，flush_ns 截至缓存事件写出，不含计时行本身。异常路径也尝试刷新，强杀可能丢失缓冲，证据不齐不能通过校验。故障前一代的 worker 日志仍即时写。

## 跨仓防复发检查

SOFT 的 handoff_rank0_dataloader.md 记录了 rank 0 缺 loader 导致 do_train=False 广播的静默空跑，相关修复为 54ffab8。ckpt 主运行时和 ResiHP 都从 Samples 的只读 mmap 按游标取数，无此布尔广播；Chameleon 的独立数据及控制流程也没有这条 Megatron 路径。原生参考要求 rank 0 有数据，且每个 rank 实际完成 20 次更新。四者仍可能因输入不足、配置或导出器只看结束状态而误收空跑。ckpt 强制核验实际更新数、样本和提交。其余三仓建议同样核对每段新增和累计样本。本次只读排查，未修改其他仓库。
