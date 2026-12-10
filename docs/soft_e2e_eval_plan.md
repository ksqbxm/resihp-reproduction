# SOFT 128/64卡端到端实验完整实施计划

版本：2026-12-10 v1。状态：计划文档，代码与DCU实验尚未执行。

配套：[ResiHP计划](resihp_e2e_eval_plan.md)、[Chameleon计划](chameleon_e2e_eval_plan.md)。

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

## B. SOFT主仓库实施方案

### B.1 分支、范围与已知接口

已检查nu-min-run基点f58def9（64 MiB恢复wave默认值）；实现前再次记录实际commit。本次计划文档所在分支exp/paper-eval。生产代码仅在experiments/e2e_eval/新增，最终diff不得包含SOFT恢复核心、其他仓库或用户原有未跟踪文件。

可复用：
- pretrain_gpt_nu.py：非均匀执行器。
- pretrain_gpt.py：原生均匀训练和checkpoint。
- nonuniform_feature：layout、prototype-elastic-config、recovery-engine=planner、recovery-calibration-root。
- training_nu：故障注入、recovery_decision_timing、recovery_decision、recovery_metrics、recovery_peak_memory及恢复事件。
- 原生checkpoint包含模型、优化器、调度器、RNG和consumed samples。

SOFT非均匀路径禁止save/load，不把Ckpt-Restart挂在该路径。SOFT明确使用--no-align-grad-reduce、planner及外部calibration路径；不调整核心capcheck或恢复算法来“跑过”实验。

### B.2 目录与公开入口

建议职责划分（避免为单用途增加框架）：

~~~text
experiments/e2e_eval/
  README.md
  eval.py                 # generate/run/parse/import-measurements/simulate/report
  config.py               # 模型、矩阵、参数、外部路径与manifest
  faults.py               # 物理trace与映射
  launch.sh
  run_node.sh             # login/node/container阶段
  entrypoint.py           # SOFT/Ckpt观测包装及基线注入
  checkpoint_runner.py    # 停机、选择副本、加载、事件索引
  parse_logs.py
  simulate.py
  report.py
  baseline_contract.py
  presets/
  tests/fixtures/
  .gitignore
~~~

底层函数和字段可按职责合并，CLI合同不变。CPU配置/统计模块不得import GPU-heavy Megatron初始化树。生成layout/fault YAML使用当前生产schema，不创造恢复核心尚不接受的字段。

计划CLI示例（实现完成前不是可执行交付）：

~~~bash
python experiments/e2e_eval/eval.py generate \
  --world-size 128 --suite all --repeats 3 --seed 1234 --fault-seed 1234 \
  --output-dir /public/home/qianyj1/e2e_runs/paper128

python experiments/e2e_eval/eval.py run \
  --manifest /public/home/qianyj1/e2e_runs/paper128/manifest.json \
  --method soft --model 14b --case single_gpu \
  --jobid "$JOBID" --nodelist "$NODELIST" --dry-run

python experiments/e2e_eval/eval.py run \
  --manifest /public/home/qianyj1/e2e_runs/paper128/manifest.json \
  --method ckpt_restart --model 14b --case single_gpu \
  --jobid "$JOBID" --nodelist "$NODELIST"

python experiments/e2e_eval/eval.py parse --run-dir /public/home/qianyj1/e2e_runs/paper128/RUN_ID
python experiments/e2e_eval/eval.py import-measurements \
  --input /public/home/qianyj1/external_baseline/measurements.json \
  --manifest /public/home/qianyj1/e2e_runs/paper128/manifest.json
python experiments/e2e_eval/eval.py simulate --manifest /public/home/qianyj1/e2e_runs/paper128/manifest.json
python experiments/e2e_eval/eval.py report --manifest /public/home/qianyj1/e2e_runs/paper128/manifest.json
~~~

generate支持--mode smoke|formal、--model、--method、--case，默认formal；无--case时按suite生成。--dry-run输出最终argv、环境、挂载、节点规划、文件位置，不启动srun/docker。64卡只改world-size及对应节点列表，不手工复制修改脚本。重复run使用唯一run_id，已有run不覆盖；恢复控制器需验证manifest指纹和event索引。

### B.3 SOFT测量与注入

1. 生成完整初始v2 layout，各stage层数分别为8b的9、14b的10、32b的16；TP组不跨初始节点，副本连续。
2. 有故障时生成inject_faults=true的fault YAML及planner参数；无故障只传layout，禁止空fault表。
3. 正式故障在逻辑完成30/50/70/90时触发。启动期检查非法rank/node0、重复设备、非法iteration、评估开启、vocab padding不一致等。
4. 包装故障调用入口记录真实测量起点，覆盖world rebuild和planner；同时记录原生complete和首个恢复后有效commit，区分恢复setup与catch-up。
5. 从原生decision/内存日志提取active_ranks、failed_ranks、reason、decide/world rebuild/agreement耗时和峰值显存；缺字段显式incomplete，不能解析失败后给零。
6. 观测只写元数据，不备份完整状态，不插入额外同步，不改变故障行为；逐rank文件避免多进程争写。
7. nofault t0与故障运行前稳态相互核对；不预设每次物理幸存卡都成功参与训练或四次恢复成功。

### B.4 Ckpt-Restart完整控制器

使用普通pretrain_gpt.py，原生同步--save/--load、--ckpt-format torch；不使用SOFT layout/planner，不使用distributed optimizer。完整恢复optimizer、scheduler、RNG及consumed samples，不能用finetune/no-load-optim伪装恢复。

正式checkpoint每20步；smoke采用2步周期，使第3步故障前有checkpoint。正式第30步故障对应最近20步checkpoint，回滚10步；第50/70/90同理，但以实际成功写入的tracker为准，不假设保存成功。

控制流程：
1. 启动attempt，确认checkpoint保存完成证据。
2. 在目标committed-step边界触发故障，记录物理事件和high-watermark。
3. 停止该attempt所有训练worker，收集退出码和停机时间。
4. 按初始物理副本集合移除受损副本，额外闲置的副本按编号从高到低剔除，保留较小编号完整副本。
5. 选择d=max{1≤d≤完整幸存副本数且GBS%d=0}，保持TP/PP不变；无d则Abort。
6. 将保留节点重新映射为重启逻辑rank，保护物理trace身份。允许训练master迁移；持续计时监督进程保持存活。
7. 加载最近完整checkpoint，确认iteration、consumed samples、optimizer/scheduler/RNG恢复。保存路径与attempt关联，未完成checkpoint不能加载。
8. 重放不计新增进度；已触发event_id不再执行。下一故障仍由目标逻辑high-watermark决定。
9. 新阶段采集稳态及保存成本，继续直到结束或不可恢复。

固定GBS的初次单卡故障示例：

| 初始world | 模型 | 初始DP/GBS | 最大剩余完整副本 | 合法新DP | 活动卡数 |
|---:|---|---|---:|---:|---:|
| 128 | 8b/14b | 8/128 | 7 | 4 | 64 |
| 128 | 32b | 4/64 | 3 | 2 | 64 |
| 64 | 8b/14b | 4/64 | 3 | 2 | 32 |
| 64 | 32b | 2/32 | 1 | 1 | 32 |

例如GBS128不能被DP7整除，所以不能声称128→112卡仍用原生固定GBS。64卡旧文档的48卡方案同样不满足GBS64/DP3；已由用户明确选择合法缩容方案替代。双故障和连续故障按实际完整副本集合计算，不硬编码表中的单故障结果。

### B.5 外部基线接入

本轮只准备导入/启动接口及两份升级指令，不改外部仓库。接受外部不同TP/PP/DP和Chameleon TP1；比较实际模型结构而非仅名称。导入failure_trace_hash、dataset/sample合同、GBS、dtype、world及measurement semantics。

Chameleon优先最小实测可行PP，PP8/16、PP16、PP32+recompute是候选而非固定下限。允许调布局不允许降数据规格；每个布局独立config_id，完整重测对应比较组，不拼接成一条曲线。D敏感策略按D记录，预计算成本与线上恢复成本分开。缺功能需确认，不把当前toy模型报作正式基线。

### B.6 开发顺序与验收

1. 配置/trace/manifest生成 → 验证两world×三模型维度、GBS、rank映射、全矩阵去重。
2. 启动和观测 → mock srun/docker与函数包装，验证环境/挂载/argv/退出码/清理。
3. SOFT解析 → fixture覆盖已有事件格式、前置planner时间、catch-up、峰值及缺日志。
4. Ckpt控制器 → fake workers验证加载、DP合法缩容、event持久化、重放和Abort。
5. 半模拟/导入/报告 → 可手算案例、失败状态、单位、每重复先模拟后汇总、不重复计成本。
6. 执行窄范围pytest、compileall、uv run isort、bash -n及full dry-run；不运行无关GPU全套测试。
7. DCU先小规模工具验证，再14b/128无故障、单卡、Ckpt保存重启，继而四故障与连续、8b/32b，最后64卡兼容。
8. 最终diff仅新增实验工具和本计划文档；检查没有日志、checkpoint、token缓存进入Git。

检查时已知本机uv不可用，Git Bash曾出现启动权限错误；这是先前观测，不代替实施时重试和记录。不得把无法执行的格式化、shell检查或GPU验收写成通过。

## C. 原始设计依据及被后续约束替代的部分

原始附件的论文信息及集群报告数字作为“用户提供、尚未在本任务独立核验”的背景，不能当本次运行实测：
- ResiHP：HPDC'26/arXiv:2605.06374，参考32×8 A100、7B/13B/30B与Qwen分档、30min/1h/2h故障间隔。
- Chameleon：INFOCOM'26/arXiv:2508.21613，参考4×8 Ascend 910B 64GB、DP+PP与600s起短间隔。
- ReCoVer只借鉴半模拟、确定性故障和有效token/GPU指标，不加入baseline。原文引用512×A100 40GB、LLaMA7B、seq4096、TP4、GA8作为方法背景，不作为本实验配置。
- 用户报告：1024–8192卡、94.7天、143次故障；MTBF48.2h/8.6h/21.8h，0.9–3.4次/千卡·周；软件平台45.5%、DCU19.6%、节点12.6%、网络14.7%；传统MTTR45min–2.5h，无效重算0.7%–2.9%。
- 8.6h/21.8h是大型集群参考横轴，不是64/128卡集群的实测故障率，不能线性转述为本集群MTBF。

保留的研究问题：模型/状态规模对恢复和I/O成本的影响，单卡/同节点/跨节点/整节点的差异，容量约束、joint repair和microbatch重分配的效果，长期稳态与恢复暂停的权衡，连续故障下累计有效训练量。

已替代内容：
| 原始/早期表述 | 当前合同 |
|---|---|
| 64卡为主，LLaMA7B/13B/30B | 128卡为主、兼容64，指定Qwen3 8b/14b/32b |
| seq2048或4096 | 正式统一2048，改动需确认 |
| 32b使用52 heads | 64 heads、KV128 |
| 正式iter3注入同时测故障前10步 | iter3仅smoke；正式30/50/70/90 |
| Ckpt64→48且GBS64 | 固定GBS合法缩容，单故障通常64→32 |
| 外部必须同切分/支持TP | 允许自身策略，Chameleon TP1正式参评 |
| Chameleon固定PP8/PP16 | 最小实测可行PP，32b优先考察PP32+recompute |
| complete日志等于净停顿 | 完整观测并单列catch-up有效工作 |
| 预期1.8–2倍、模型越大优势单调扩大 | 研究假设，不预填结果 |
| 四副本全灭与SOFT必留60卡 | 依实际world/model/trace和恢复结果判定 |

## D. 文档交付完成定义

本文件与ResiHP、Chameleon两份计划共同组成一次交接；每份都含A节完整合同。未来更改共享合同须同步三份并升级版本。当前文档交付不代表实验代码已实现、外部仓库已升级或任何DCU用例已通过。

