# ResiHP Qwen3端到端评测升级计划与执行指令

版本：2026-12-10 v1。状态：仅交付指令，当前未修改外部仓库。

配套：[SOFT主计划](soft_e2e_eval_plan.md)、[Chameleon计划](chameleon_e2e_eval_plan.md)。本文件可独立交给ResiHP仓库agent，A节公共合同不可省略。

## A. 三份计划共同遵守的完整实验合同

### A.1 来源、优先级与交付边界

合并原始soft_e2e_experiment_plan.md、已接受的主实验计划、外部基线升级指令及最后的Chameleon最小可行PP修正。用户后续要求优先于原始文档的旧模型、64卡默认值和预期性能。

当前只交付三份计划文档。SOFT分支exp/paper-eval，未来实现目录experiments/e2e_eval/；两个外部仓库只给指令，不切分支、不改代码、不启动实验。未来各自在feat/dcu-multinode之上建立feat/e2e-qwen3-eval。所有阶段保留用户已有修改，不自动提交、推送或申请集群资源。

不得修改SOFT核心恢复代码。用户已允许实验入口的观测包装，但必须保持原函数参数、返回值、异常、调用次数和计算通信语义。外部基线升级自己的模型、数据、配置及必要状态兼容，不移植SOFT恢复算法。当前tiny模型结果不能替代正式模型结果。

### A.2 公平性、差异与确认规则

正式对比对齐初始总卡数64/128、硬件和容器、完整模型结构、词表/padding、序列长度、精度与优化器、数据集/split/sample顺序、GBS、物理故障序列和测量口径。GBS在故障后仍保持。

不强制相同TP×PP×DP，也不要求外部基线支持TP。Chameleon可以TP=1的DP+PP正式参评；外部每副本microbatch数按GBS和DP计算，不强制16。故障后活动卡数可以不同，必须记录幸存、活动、闲置卡数与布局。

对其他不可运行原因，记录证据并向用户说明解决方案。不能自行换数据集、缩小模型/序列/GBS、换精度、替换恢复语义。允许在上述合同不变时尝试方法自身合法并行策略。实际OOM纳入汇总，不删除不利结果；预测不满足显存不能标作实测OOM。不能预设SOFT获胜、加速比单调增长或四次故障必定成功。

### A.3 集群、容器及环境

128卡默认：16节点×8卡；64卡兼容：8节点×8卡。标称64 GiB、实际约63.98 GiB HBM，以设备探测为准。记录实际torch、HIP/DTK、RCCL、网络插件和镜像身份，不凭镜像名宣称版本已经验证。

镜像：

~~~text
42.228.13.241:5000/jenkins/model_test_env/megatron:0.19.2-ubuntu22.04-dtk2610-py3.12-sf_b075-20261204-1146
~~~

使用已有allocation，每节点一个任务和一个容器，节点内8个训练worker：

~~~bash
srun --jobid="$JOBID" --overlap -w "$NODELIST" -N "$NNODES" --ntasks-per-node=1 ...
docker run --rm --init -e PYTHONUNBUFFERED=1 \
  --shm-size=64G --ipc=host --network=host --ulimit memlock=-1:-1 \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --group-add video --group-add render --privileged \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v /public/home/qianyj1:/public/home/qianyj1 ...
~~~

所有环境变量传入容器：

~~~bash
export PYTHONUNBUFFERED=1
export LAUNCH_BACKEND=torchrun
export NU_DISABLE_SPLIT_GROUP=1
export CUDA_DEVICE_MAX_CONNECTIONS=1
export HSA_FORCE_FINE_GRAIN_PCIE=1
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export NCCL_IB_HCA="shca_0:1,shca_1:1,shca_2:1,shca_3:1"
export NCCL_PXN_DISABLE=0
export NCCL_PLUGIN_P2P=ib
export NCCL_SOCKET_IFNAME=eno1
export GLOO_SOCKET_IFNAME=eno1
export NCCL_NET_PLUGIN=shca
export RCCL_PXN_GPU_BALANCE=1
export SHCA_DEBUG_MASK=0
export SHCA_CMR_LOG_LEVEL=1
export UCX_IB_NUM_PATHS=1
export NU_RECOVERY_WAVE_MB="${NU_RECOVERY_WAVE_MB:-64}"
export NU_RECOVERY_SYNC_WAVES="${NU_RECOVERY_SYNC_WAVES:-0}"
~~~

SOFT/Ckpt使用镜像Python执行python -m torch.distributed.run，显式配置nnodes、nproc-per-node=8、node-rank、master-addr/port。不能因通用模板而替换已验证运行时。任何torchrun入口都export LAUNCH_BACKEND=torchrun；遇到RANK=-1或tp group=-100先检查它，不做库内env-restore补丁。

外部基线可保留controller/agent机制，控制器放计算节点node0，可与agent共用容器。控制地址来自node0的eno1，不是登录节点IP。本机device-index不能用global rank替代；保留已有TCPStore与HIP/RCCL建组兼容策略。

预检节点数量、设备、端口、共享代码/数据/输出路径、镜像和参数合法性。清理仅针对当前run拥有的容器、进程和Slurm step，不取消整个allocation或杀其他作业。

### A.4 三档模型与真实数据

| 档位 | L | Hidden | FFN | Heads | GQA groups | KV channels | SOFT/Ckpt初始TP×PP | 128卡DP/GBS | 64卡DP/GBS |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| 8b Small | 36 | 4096 | 12288 | 32 | 8 | 128 | 4×4 | 8 / 128 | 4 / 64 |
| 14b Medium | 40 | 5120 | 17408 | 40 | 8 | 128 | 4×4 | 8 / 128 | 4 / 64 |
| 32b Large | 64 | 5120 | 25600 | 64 | 8 | 128 | 8×4 | 4 / 64 | 2 / 32 |

档位名称不是精确参数量，报告实际参数统计。32b废弃52 heads，显式kv_channels=128，其Q投影宽度8192，K/V宽度1024；不能用hidden/heads推导head_dim。

SOFT/Ckpt公共参数：

~~~bash
--use-mcore-models --transformer-impl local \
--no-persist-layer-norm --no-data-sharding \
--seq-length 2048 --max-position-embeddings 2048 \
--position-embedding-type rope --rotary-base 1000000 \
--swiglu --normalization RMSNorm --disable-bias-linear --qk-layernorm \
--untie-embeddings-and-output-weights \
--group-query-attention --num-query-groups 8 --kv-channels 128 \
--attention-softmax-in-fp32 \
--no-masked-softmax-fusion --no-gradient-accumulation-fusion \
--bf16 --micro-batch-size 1 --context-parallel-size 1 \
--eval-iters 0 --log-interval 1 \
--tokenizer-type HuggingFaceTokenizer \
--tokenizer-model /public/home/qianyj1/yuhui/models/Qwen3-8B \
--data-path /public/home/qianyj1/yuhui/data/qwen-alpaca/alpaca_text_document \
--split 98,1,1
~~~

模型目录用于tokenizer，不要求加载8b权重；默认随机初始化，不能用该目录8b config覆盖14b/32b结构。关闭CUDA Graph、VPP、CP>1和distributed optimizer；不额外引入sequence parallel或未经确认的优化。32b默认selective recompute，E2E_RECOMPUTE=0关闭并记录；8b/14b默认关闭。外部使用等价模型语义，不要求接受Megatron CLI字符串。

SOFT/Ckpt初始GA=16、GBS=16×DP，恢复后GBS不变；外部MBS=1，均匀DP下GA=GBS/DP。

其余默认沿用已检查日志：seed1234，Adam，betas=(0.9,0.999)，eps=1e-8，weight_decay=0.01，lr=1e-5，min_lr=1e-6，cosine，warmup_iters=0，clip_grad=1，init_std=0.02，attention/hidden dropout=0.1。不得只把某个baseline改成其他Qwen常用默认。RMS epsilon、vocab padding、loss mask、master/gradient/moment精度等由SOFT最终有效配置导出，外部逐项匹配；参数初始化seed和语义必须记录，不假设不同框架相同seed产生相同tensor。

同一sample ID须对应相同tokens、labels和loss mask，含文档拼接、EOS/padding、split和样本顺序。可以生成共同只读token缓存，保存来源bin/idx/tokenizer摘要、生成版本、seq/split/seed、ID与内容摘要，缓存仍写仓库外。不能重新分词得到不同数据或换随机token。实际有效token按loss mask计数，序列位置token=sample数×2048另列口径。

### A.5 故障映射、场景、重复与测量窗口

物理rank=初始node_index×8+local_device。保存节点顺序、物理设备、初始rank、副本、TP/PP位置，以及每次恢复后的逻辑rank/worker generation。SOFT/Ckpt用副本连续排列；Ckpt显式--use-tp-pp-dp-mapping，SOFT生成等价v2 layout。默认Megatron排列不能保证示例rank跨副本。

| case | 模型 | 物理故障集合 | 128/64卡物理幸存数 |
|---|---|---|---|
| no_fault | 三档 | 无 | 128 / 64 |
| single_gpu | 三档 | [13] | 127 / 63 |
| same_node_double | 14b | [12,13] | 126 / 62 |
| cross_node_double | 14b | [13,29] | 126 / 62 |
| node_failure | 14b | [8,9,10,11,12,13,14,15] | 120 / 56 |
| continuous4 | 三档 | 四次各一个不同设备 | 最多保有124 / 60 |

cross_node_double在SOFT参考14b布局跨副本；外部不同布局仅要求同一物理事件，不重新挑目标以强制跨其副本。保留卡数为物理上限，实际参与训练数以日志为准。

连续trace由统一fault_seed=1234、SOFT初始参考副本顺序轮转、每副本内确定性随机采样生成，排除node0和已失败卡。生成一次明确rank序列供所有方法导入，实际列表/摘要为准，不依赖其他语言重算随机结果。示例[13,29,45,61]只作映射fixture；32b/64只有两条初始副本，轮转选择不同设备。已退出分配设备上的后续事件记no_active_target，不重新选卡。

禁止杀node0的rank0–7以保护store/controller。统一故障边界是已提交step之后、下一步之前。SOFT用原生os._exit(0)，外部可保留SIGKILL，报告退出机制差异。节点故障指该节点八个训练进程移除，不声称主机掉电、任意mid-step硬件掉卡或网络链路故障已验证。

| 模式 | 触发点 | 用途 |
|---|---|---|
| smoke | 完成第3步后 | 仅启动/注入/恢复冒烟，不进入正式统计 |
| formal single | 完成第30步后 | 已有稳态窗口及checkpoint |
| formal continuous | 完成第30、50、70、90步后 | 四次连续故障 |
| no_fault | 无 | t0；Ckpt额外测保存成本 |

完成第n步指已提交逻辑进度n，下一步为n+1。Ckpt重放不能再次触发已执行事件，event_id跨attempt持久化。单故障默认到41步、连续到101步；不足窗口则延长或标incomplete。每个稳态阶段取10个有效普通step的后5个均值，排除恢复、回滚重放、跳步和异常；保存成本单独计时但端到端统计必须计入。NaN/Inf或不足有效步不能当成功。

正式重复3次，默认相同模型seed和trace，测运行波动，不宣称覆盖所有随机故障分布。额外fault seed单列测量，不把不同trace混成同一个样本。

### A.6 全部实验轴及图表

7.2.1单故障：
- 14b四种故障，Δ=1800s。
- 三档模型single_gpu，Δ=1800s。
- 14b single_gpu，Δ={600,1800,3600,7200,30960,78480}s，即10min/30min/1h/2h/8.6h/21.8h。

7.2.2连续故障：
- 三档模型continuous4，Δ=1800s。
- 14b continuous4，Δ={600,1800,3600,7200,30960}s。
- 默认W=5Δ，故障位于Δ、2Δ、3Δ、4Δ，初始区间用t0。单故障窗口从故障开始，W=Δ。

每world-size每方法基础矩阵是3无故障、6唯一单故障、3连续故障；重叠轴去重。SOFT/Ckpt的Δ无关测量可复用；Chameleon的策略依赖D时必须测对应策略，不跨D静默复用。

输出故障类型/模型规模/间隔的samples/s与tokens/s柱状图，相对无故障吞吐、指定基线加速比、连续实验累计有效token和阶段吞吐曲线，以及卡数、显存、恢复阶段、保存/加载/重放成本表。输出状态覆盖表，不只展示成功结果。保留逐重复CSV/JSON及汇总均值、样本标准差、n；单次无误差条。图为PNG/PDF。每alive-GPU吞吐若报告应单列，不能冒充总吞吐。

### A.7 正确计时与半模拟

现有SOFT的fault_detected在world rebuild/planner之后打印，elastic recovery complete又可能早于catch-up结束，不能把两者差值直接当完整净恢复时间。

观测注入入口、recovery entry/return、原生complete、step start/commit、有效样本high-watermark、checkpoint start/end、load ready、进程退出。每rank独立JSONL，进程内monotonic_ns计时；不同主机perf_counter不可相减。跨重启总停顿由持续监督进程统一时钟测量并记录采集/传输口径。

保存T_recovery_wall、T_recovery_net、catch-up有效工作、决策、建组、一致性、迁移、等待、保存、加载、重放、显存。SOFT无回滚需有提交进度证据，缺字段不能直接填0。

文档兼容公式：
~~~text
Steps_k = max(0, floor((Δ_k - T_rec_net_k - T_rollback_k) / t_k))
AvgSamplesPerSecond = sum(Steps_k * GBS) / W
SequenceTokensPerSecond = AvgSamplesPerSecond * 2048
~~~

若恢复区间R内已完成q个新的有效step，等效净损失=max(0,R-q×t_k)。区间总量可用等效公式，细粒度累计曲线按实测提交时刻回放，不能提前记账；保留R/q证据，不重复扣catch-up。回滚重放不是新增进度。

Ckpt回滚步数=故障前high-watermark−加载进度，优先用实际重放成本，否则用恢复后步速并标估算。原文(N_ckpt/2)×t0另保留document_estimate列。固定时间间隔不自然保证checkpoint中点，必须标注半模拟重用中点测量、稳态外推假设。

默认端到端结果计入checkpoint成本，纯文档公式也导出。以独立C_save和周期N摊销t_eff=t_compute+C_save/N，或完整trace按事件计入；模式明确且不能重复计费。ResiHP若每步保存则N=1，不能套Ckpt的20。

Abort后新增吞吐为0，之前进度保留；OOM/未运行/缺测的吞吐为空，不当零测量。单段成本超过窗口时完成步数为0；连续恢复跨下一次故障且没有重叠实测时，标超出适用范围，不合成未测恢复。

### A.8 CLI、文件、导入合同与状态

--world-size仅64|128，默认128；--output-dir必填、绝对路径、解析符号链接后仍在仓库外，所有节点/容器可见，默认挂载公共目录下的共享路径。日志、checkpoint、缓存、profile、生成配置、图表和临时文件都进入run目录；Git只收代码、预设、小fixture、测试和文档。

~~~text
OUTPUT/run_id/
  manifest.json
  configs/
  attempts/attempt_id/{controller.log,nodes/,ranks/,events/}
  checkpoints/
  data_cache/
  calibration/
  measurements/{events.jsonl,steps.csv,measurements.json}
  simulation/{per_repeat.csv,summary.csv,timeline.csv}
  figures/
~~~

schema_version=1起步，至少记录run/method/case/world/repeat/seed/fault_seed，源码commit/dirty，镜像/实际runtime，argv数组/环境白名单，完整模型/参数量/精度/优化器/recompute，dataset/tokenizer摘要，GBS/MBS，各代布局/物理placement/trace摘要/D，各阶段步数/样本数/t0/tk/恢复/I/O/回滚/显存，状态/错误/rank/退出码/原始日志位置/清理结果。

时间统一秒、容量整数bytes。事件键含run、attempt、generation、event、rank、sequence，避免重放与多rank重复计数。

| status | 语义 |
|---|---|
| ok | 合同及故障、恢复、稳态证据完整 |
| oom | 实测内存异常，有阶段、设备和日志证据 |
| aborted | 运行中不可恢复，保留已完成量 |
| failed | 程序/通信/数值等失败 |
| incomplete | 日志、计时或有效步不足 |
| blocked | 数据/功能/环境前置条件待解决或待确认 |
| unsupported | 适配能力报告，不能仅因无TP或布局不同使用 |
| estimated_infeasible | 估算不可行，非实测OOM |

导入模型/数据/GBS/world/物理trace/精度/测量语义不匹配时输出具体差异并拒绝静默混合。TP/PP/DP不同允许且公开。基线缺功能时确认修复或升级，不自行跳过、降规格或换tiny模型。OOM在状态表显示，不能参与数值加速比分母。

### A.9 通用验收

CPU覆盖完整配置矩阵、GBS/布局合法性、物理映射、数据sample一致性、故障顺序、重启event去重、日志去重/缺字段/单位、回滚只计一次、窗口边界、Abort/OOM及可手算公式。假进程验证监督状态机、退出码、超时和限定清理，不替代真实多卡验收。

观测包装证明原函数只调用一次，参数/返回值/异常不变，不引入额外collective。运行窄范围测试、Python编译、Shell语法和矩阵dry-run；SOFT新增Python导入按规范uv run isort。工具缺失、命令失败须报告，不能声称已通过。

先小型Qwen数值/恢复测试，再DCU单节点与多节点冒烟，再128卡主矩阵及64卡兼容。检查loss有限、有效optimizer更新、GBS/sample正确、故障worker确实退出、幸存者继续推进、全部状态恢复、峰值显存/活动卡数可追溯及清理成功。代码、CPU、DCU小规模、64卡和128卡验收分别报告。

## B. ResiHP独立仓库升级任务

### B.1 给执行agent的完整指令与边界

请在resihp-reproduction执行本文件A节完整合同和本节任务。开始先读仓库规范与实际代码、检查已有修改；从包含DCU多节点功能的feat/dcu-multinode创建feat/e2e-qwen3-eval。此前检查commit为ad8a7f8，重新核对HEAD，不擅自回退。当前主会话只交付此指令，不操作该仓库。

升级目的：真实Qwen3 8b/14b/32b、真实预处理数据、BF16、64/128卡、统一故障与测量。保持ResiHP自身TP/PP/DP重规划、donor收集与checkpoint fallback方法，不移植SOFT planner或恢复代码。升级只做所需模型/数据/状态/测量兼容；进度只更新已有docs/PROGRESS.md。

### B.2 已检查的现状与风险

- config.TrainConfig含model_dim/num_layers/num_heads/batch_size/MBS/seed/tp/pp/dp/iterations及可选memory_budget。
- train固定VOCAB_SIZE=256、SEQUENCE_LENGTH=16；故障表每event只接受一个failed_rank。
- 现模型是learned position embedding、LayerNorm、普通MHA和GELU MLP，head_dim由hidden/heads计算，不能仅填新尺寸冒充Qwen3。
- TP stage、shard_dims、恢复字段与内存估算硬编码旧参数结构；memory采用12H²+4H、FP32假设。
- 每step在safe point写完整checkpoint，故障发生于成功保存之后；恢复优先收集peer，缺失则checkpoint fallback，再做一致性检查。
- 全模型参考构造、完整logical state、all_gather_object状态收集和单文件checkpoint可能在大模型造成CPU/GPU暂存放大。
- 多节点已有controller/agent、node-major设备映射、TCPStore。主机/agent死亡不等同当前训练worker故障，不能声称实现真实节点掉电恢复。
- 过去Windows测试存在libuv/TCPStore环境失败及GPU跳过，不能用历史记录替代本次验证。

### B.3 配置和Qwen3实现

保留旧tiny配置兼容，新增明确model_family=qwen3配置分支。新增FFN、query_groups、kv_channels、rope_base、norm类型/epsilon、qk_norm、bias/tied embeddings、dtype、seq、vocab、recompute、数据源、优化器及测量字段。batch_size明确解释为GBS，消除本地batch歧义。

初始默认8b/14b TP4×PP4，32b TP8×PP4，DP按world推导；允许显式合法策略覆盖并生成新config_id。恢复保持GBS，算法选择沿用ResiHP规则。

新增真实Qwen3模块：
1. RoPE代替learned position embedding，Q/K独立RMSNorm与GQA，head_dim始终128。
2. Q输出heads×128、K/V输出groups×128，output投影从Q宽度回Hidden；验证32b的8192→5120。
3. SwiGLU gate/up/down使用FFN字段，RMSNorm无多余bias，untied embedding/lm_head。
4. FP32 softmax和与SOFT一致的精度/损失/梯度归约，selective recompute对应注意力子计算，不静默换成整层重计算。
5. BF16参数与目标优化器master/moment/gradient精度匹配。新增持久状态要纳入checkpoint、迁移、hash和恢复验证。
6. 只按本rank拥有的层和TP分片实体化，采用稳定全局层ID/参数名和可重现初始化。完整reference只用于小型数值测试，禁止每rank常驻完整32b oracle。

TP分片表扩展到Q/K/V不同宽度、output、gate/up/down、RMS/QK norm、embedding/lm_head。按真实tensor轴做TP合法性校验，包括heads、query groups、FFN、词表padding和tensor维度。新增参数或状态不得在reshard时遗漏；replicated scalar如optimizer step仍保留正确复制语义。

### B.4 数据、恢复、故障与内存

真实数据替换硬编码合成token stream，配置化tokenizer/seq/vocab/split，按共同sample ID获取input/target/mask。保存并恢复cursor/high-watermark，不能只恢复iteration却从头取样。证明同一ID的内容与SOFT一致。

故障schema扩展为failed_ranks集合，同时兼容旧failed_rank。一次双卡/整节点事件应在同一safe point形成一个故障集合、一个恢复版本；不能顺序调用多次单故障悄悄改变语义。支持四次连续事件和worker generation变化后的物理设备映射。触发前确认边界进度，退出后确认PID/exitcode，不以配置中的目标数当实测故障数。

更新内存模型，显式计算参数、master weights、moments、gradients、激活、inflight microbatch、endpoint、通信buffer和恢复重建暂存。不能继续套旧12H²公式或仅看BF16权重大小。

处理可避免的大模型实现性OOM：本地分片初始化、按需加载/流式临时tensor、释放无用副本，不让控制器保有完整GPU模型。若必须改变checkpoint格式，保留逻辑状态和兼容读取路径；若改变保存频率、恢复来源或一致性语义，先给用户方案确认。

保留现有每步保存行为作为初始默认并完整计入C_save（N=1），不能为了得到更好吞吐静默改成20步。若原实现无法扩展到目标档位，先明确阻塞原因；不能把功能/CPU内存问题简单标为“DCU缺TP的OOM”。

### B.5 启动、日志及导出

新入口接受--world-size 64|128、--model 8b|14b|32b、--config、--faults、--output-dir、--jobid、--nodelist、--dry-run。实际flags可与旧CLI做兼容映射，但上述能力必须具备，说明文档给出完整可运行命令。

计划命令外形：

~~~bash
python -m resihp.eval generate --world-size 128 --model 14b \
  --output-dir /public/home/qianyj1/resihp_e2e/paper128
bash scripts/launch_dcu.sh --world-size 128 --jobid "$JOBID" --nodelist "$NODELIST" \
  --config /public/home/qianyj1/resihp_e2e/paper128/config.json \
  --failures /public/home/qianyj1/resihp_e2e/paper128/faults.json \
  --output-dir /public/home/qianyj1/resihp_e2e/paper128/run01
python -m resihp.eval export --run-dir /public/home/qianyj1/resihp_e2e/paper128/run01
~~~

扩展旧--scale接口但不删除已有2/8/16/32/64调试用例。128卡16节点，64卡8节点，每节点Docker参数和环境完整复用A节。所有文件写外部run目录，旧RESIHP_CHECKPOINT_PATH落到该目录。

逐step输出耗时、保存成本、committed progress、samples/tokens、loss、布局；逐故障输出物理集合、检测/停机/决策/通信/迁移/加载/恢复完成、fallback来源、回滚、峰值和清理。原来的acceptance summary不能代替精细测量。异常仍写状态化measurement，非零退出不能被“consistent stop正常退出”掩盖。

### B.6 实现顺序与验收

1. 配置和模型结构 → 验证三档全字段、Q/K/V与FFN形状、词表、旧tiny兼容。
2. 小型Qwen reference与TP stage → FP32严检forward/loss/gradient/update，DCU BF16按有依据的容差测试；禁止仅放宽容差让失败消失。
3. 数据 → 同ID逐元素对齐tokens/labels/masks、split和恢复后cursor，计算真实effective tokens。
4. TP reshard与PP迁移 → TP1/2/4/8合法组合、小型异构边界、所有参数与master/moments/step、donor及checkpoint fallback、重复恢复。
5. 多worker故障与控制 → 同时故障一次恢复、连续事件、no_active_target、不可恢复停止。
6. 本地分片/峰值路径 → 验证不会无意构造每rank全模型；分阶段峰值与容量估算一致性。
7. 启动/导出 → 64/128 dry-run、全环境参数、物理映射、输出外置、错误状态及SOFT importer兼容。
8. 真机 → DCU小规模功能与数值、14b/128无故障及single、完整四场景/连续、8b/32b、64卡兼容。

回归旧tiny测试；历史Windows24失败/188通过/37跳过仅是旧日志，必须本次重跑所需范围并逐项报告。代码完成不等于64/128卡验收通过。

### B.7 交付物与遇阻处理

交付独立分支diff、配置生成器、真实模型/数据实现、启动与测量命令、事件schema、SOFT可导入measurement、测试结果、实际未验收项目和docs/PROGRESS.md。

若某方法/档位不可运行：列出model/world/topology/phase、异常证据、已尝试合法布局与是否真的OOM；给出修复或改变实验条件的具体选项，先向用户确认。不能擅自换数据集、降GBS或把tiny模型用于正式图。

## C. 与SOFT结果衔接的检查清单

- 三档结构与数据合同一致，允许并行策略不同。
- 原始物理trace完全一致，不因ResiHP副本归属变化改目标。
- GBS固定，任何未完成/重放样本不计有效新进度。
- 实际checkpoint频率及成本完整公开，零回滚需有证据。
- 保存成本不在step和额外开销里重复计算。
- OOM/Abort/缺测分开，原始证据可定位。
- 每配置重复3次；world/model/trace/topology变化生成新测量身份。
- 最终只导入匹配的正式结果；没有DCU实测不能生成“实测吞吐”。

