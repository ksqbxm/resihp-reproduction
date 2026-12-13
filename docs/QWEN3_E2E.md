# ResiHP Qwen3 运行说明

## 本轮正式交接 · 独立 8B 四项

由实验负责人在集群上操作。使用仓库内的 [SOFT v2 合同和超参表](../contracts/8b/README.md) 及已有共享样本缓存，无需 SOFT 工作区。每节点 8 张 DCU，初始 TP=4、PP=4，层数为 10/10/10/6。

| 顺序 | 目录（相对正式输出根） | 节点 | DP / GBS | 训练步数 | 稳态窗口 |
|---|---|---:|---:|---:|---|
| 1 | `32g/resihp-8b-no_fault-r0` | 4 | 2 / 32 | 5 | 第 3–5 步 |
| 2 | `32g/resihp-8b-single_gpu-r0` | 4 | 2 / 32 | 7 | 第 5–7 步 |
| 3 | `64g/resihp-8b-no_fault-r0` | 8 | 4 / 64 | 5 | 第 3–5 步 |
| 4 | `64g/resihp-8b-single_gpu-r0` | 8 | 4 / 64 | 7 | 第 5–7 步 |

两个故障用例均在已提交第 2 步、第 3 步开始前终止 rank 13。第 3 步为首个有效恢复提交，第 4 步预热。

### 本次只补跑 nofault64 和 single64

在独立干净的工作树内执行。使用现有 RUNNING 作业中的 8 个明确指定的节点，脚本先检查空间至少
200 GB、64 卡缓存文件、样本和源文件签名，确认节点归属，再通过 `check_idle.py` 实测全部空闲。
预检失败即停止，不切换到其他作业。探测和训练均只启动 step，标准输入接 `/dev/null`。

```bash
python3 -uB scripts/run_recovery_matrix.py --only nofault64,single64 \
  --jobid '<JOBID>' --nodes '<EIGHT_NODE_HOSTLIST>' --expected-commit '<RESIHP_SHA40>' \
  --shared-cache-root '<CACHE_ROOT>' --output-root '<NEW_RUN_ROOT>' < /dev/null
```

先完成 `nofault64` 并归档，等待 15 秒，再核验缓存和同一批 8 个节点，执行 `single64`。
两项运行目录在同一个 `64g/` 下，故障项导出时可核验同规模无故障基准。首项失败时停止，第二项失败保留首包。
终端打印登录进程 PID 和各自的 `nofault64.launcher.log`、`single64.launcher.log` 路径。
如遇 P2P 卡住或超时，立即停止并报告，保留现场。前台按一次 Ctrl+C，或从另一终端核对 PID 后执行
`kill -INT <登录进程PID>`，等待脚本回收本次 step。不要取消共享作业。脚本会打印 `Archive ready`，
成功产物为 `nofault64.tar.gz`、`single64.tar.gz` 及各自的 `.sha256`，失败包带 `-FAILED`。状态以命令退出码和归档的
`measurements.json` 为准。各次启动独立发布 `rdzv.*/endpoint.json`，退出后应有内容一致的
`released.json` 和每节点 `attempts/0/nodes/*.cleanup`。重试请更换输出目录。

`--only single32` 和 `--only nofault32` 接受 4 个节点，单项 `--only nofault64` 和 `--only single64` 接受 8 个节点。
本次复用 `8a7397d` 的 32 卡正式结果。汇总时在独立目录中按上表放置四份原始
`measurements/measurements.json`，对该目录运行 `scripts/report_recovery.py --output-root`。
不同提交的结果只允许复用经 SHA-256 核验的两份 32 卡文件。保留各自的原提交号，勿改写或重新导出历史文件。
下文为完整矩阵流程，本次补跑无需重跑 32 卡。

### 1. 准备共享目录与干净代码

优先登录 `zz-login02`。登录节点需要 Git、Python 3.10+ 和 NumPy。计算节点需能使用合同指定的容器镜像和 Slurm 作业分配。代码、只读缓存和输出均使用所有节点及容器可见的 `/public/home/qianyj1/` 下的 NFS 绝对路径。

以下尖括号内容均为占位符，执行前替换，保留引号。`<RESIHP_SHA40>` 填交付的 **ResiHP** 完整 40 位提交号。新建独立 clone，保留已有工作区，勿复制 bundle、私钥或旧输出。先核对 HEAD，最后一条命令应无输出。

```bash
git clone --single-branch --branch codex/resihp-recovery-v2 https://github.com/ksqbxm/resihp-reproduction.git '<NEW_CLONE>'
cd '<NEW_CLONE>'
git rev-parse HEAD
git status --porcelain --untracked-files=all
```

若登录节点无法访问 GitHub，可从能访问该分支的内部 Git 镜像独立克隆。仍需校验同一个完整 SHA 和干净工作树。

`<CACHE_ROOT>` 下需同时存在 `32g/8b/` 与 `64g/8b/`。两者分别包含 `samples.json`、`effective.json`、`cache.json` 及 `samples.json` 引用的五个 NumPy 数组（sample_ids、tokens、labels、loss_mask、position_ids）。每个规模按 18 步数据长度导出，分别为 576 和 1152 行。预检会核对样本、数组摘要、超参和 worker 配置。保留原始缓存至结果导出完成。

### 2. 离线预检

`<NEW_DRY_ROOT>` 和 `<NEW_RUN_ROOT>` 必须是仓库外两个不同的、尚不存在的目录，均放在本人有权使用的 `/public/home/qianyj1/harry/lxh/e2e_runs/` 下。不要预先创建目录。两次调用均检查完整提交号和工作树，未跟踪文件也会阻止启动。

```bash
python3 -B scripts/run_recovery_matrix.py --shared-cache-root '<CACHE_ROOT>' --output-root '<NEW_DRY_ROOT>' --expected-commit '<RESIHP_SHA40>' --dry-run
```

确认四条预览的 `input_status` 均为 `verified shared cache and worker configs`。预检不调用 Slurm、不等待 15 秒，作业和节点为占位符。设备容量、HIP 版本和容器身份由实跑 worker 上报。

### 3. 实跑与汇总

确认当前账号有可用的 RUNNING allocation，最大规模需要 8 个实测空闲节点。先查磁盘并保持可用空间超过 200 GB。任何会写 checkpoint 的运行前都重新检查。

```bash
df -h /public/home/qianyj1
```

在新 clone 根目录执行。脚本先生成四项并全部预检，随后逐项启动，两次实跑之间自动等待 15 秒。每项完成后核对 `measurements.json` 的 `status=ok`、`resihp_commit` 与交付版本相同、`dirty=false`。任何一项失败就停止，保留现场，重跑使用新输出根。四项成功后，汇总脚本将 Markdown 表打印到终端，保留原始测量文件。

```bash
python3 -B scripts/run_recovery_matrix.py --shared-cache-root '<CACHE_ROOT>' --output-root '<NEW_RUN_ROOT>' --expected-commit '<RESIHP_SHA40>' &&
python3 -B scripts/report_recovery.py --output-root '<NEW_RUN_ROOT>'
```

- 每次启动按节点数、JOBID 降序检查当前账号的 RUNNING 作业。逐个作业执行 `check_idle.py`，在单个作业内按名称排序选取 4 或 8 个 `TRUE_IDLE` 节点。探测和训练的 `srun` 均从 `/dev/null` 读取标准输入。
- 正式矩阵覆盖宿主机调试开关，强制 `RESIHP_GROUP_WARMUP=1`、`RESIHP_PG_DEVICE_ID=0` 和 `RESIHP_SKIP_CONTAINER_CHECK=0`。重建阶段完成预热。
- 保留通信组预热，固定 `TORCH_COMPILE_DISABLE=1`，关闭额外性能计时。规划预算取各卡最小实测显存的 70% 与 `NU_PREALLOC_VRAM_GB=36` GiB 上限中的较小值。
- NFS 上由首节点原子发布并同步 `head_ip`，其他节点刷新目录，最多等 120 秒。遇到超时或权限问题，先查本次 `attempts/0/nodes/`、`attempts/0/controller.log` 和 `attempts/0/ranks/`，核对共享挂载与 `checkpoints/` 的写权限。保留容器归属标签和清理检查。
- 共享账号仅停止自己的进程或 step，禁止取消共享作业。清理范围限于上述 `e2e_runs/` 下已核实归属的本次目录。不得复用 `atomic256-20261211-114034`，不得删除任何 `iter_0000002` 或 `measurements/`。

### 4. 结果核对

每项保留 `launch.json`、`configs/`、`attempts/0/` 和 `measurements/`。后者含 `measurements.json`、`steps.csv`、`events.jsonl`。按 [计时字段说明](PROGRESS.md) 核对以下证据。

- 四项均按 20 步保存，短窗口内 `checkpoint_save_count=0`。检查样本游标、有效 token、`compute_only_s` 和 `commit_interval_s`。两个单卡故障均应有健康供体，`peer_fields>0`、`checkpoint_fields_read=0`、`rollback_steps=0`。这里读盘计数以状态字段为单位。
- 32 卡恢复主指标取 `recoveries[].return_wall_s`。对齐 SOFT 的 `wall_s` 从 rank 0 发出故障请求前量至首个有效恢复提交，`recovery_credit_steps=1`，`net_s=max(0, wall_s - post_t_s)`。核对 `comm_abort_s`、`comm_init_s` 和 `state_transfer_s`，按各自时钟单独比较。
- `recoveries[].replicas` 记录各副本迁移前后 microbatch 数、迁入迁出数、恢复后 TP 和层区间。`moved_microbatches` 为迁出总数，值为零时如实报告。核实 `single64` 的 `t_iter_0_s` 对应同批 `nofault64` 的第 3–5 步平均值。

## 历史兼容入口（本轮无需执行）

以下保留外部 SOFT manifest、旧版多模型评测与单节点诊断的使用方法。历史矩阵从 SOFT 的 `manifest.json` 选取同一模型、world、模式、场景和重复编号，再生成 ResiHP 配置。128 卡使用 16 个节点，64 卡使用 8 个节点，每节点 8 个 worker。生成器默认沿用 SOFT 的初始 TP/PP/DP。非原子模式可用 `--tp`、`--pp` 指定合法布局，GBS 仍取参考运行的值。故障后由 ResiHP 自己规划。

### 生成与运行

外部 `formal` 与 `smoke` 入口使用 SOFT schema v3 和 `compact-committed-batch-v3`，`atomic256` 使用 schema v4。请用当前代码重新生成旧配置和不含逐步证据的测量。共同 NumPy 样本缓存使用独立的格式版本。

在 ResiHP 根目录执行。登录节点需要 Python 3.10+ 和 NumPy，容器需要镜像自带的 PyTorch。代码、缓存、参考记录和输出目录必须在所有节点可见的挂载内。示例中的 `<SOFT_RUNS>` 是 SOFT 已生成的 128 卡矩阵，`<RUN>` 为 `<OUTPUT>/resihp-14b-single_gpu-r0`。新的输出目录必须位于仓库外。

```bash
python3 -B -m resihp.eval generate --soft-manifest '<SOFT_RUNS>/manifest.json' \
  --world-size 128 --output-dir '<OUTPUT>'

python3 -B -m resihp.eval run --run-dir '<RUN>' --jobid '<JOBID>' --nodelist '<NODELIST>' --dry-run
python3 -B -m resihp.eval run --run-dir '<RUN>' --jobid '<JOBID>' --nodelist '<NODELIST>'
python3 -B -m resihp.eval export --run-dir '<RUN>'

python3 -B '<SOFT_REPO>/experiments/e2e_eval/eval.py' import-measurements \
  --input '<RUN>/measurements/measurements.json' --manifest '<SOFT_RUNS>/manifest.json'
python3 -B '<SOFT_REPO>/experiments/e2e_eval/eval.py' report --manifest '<SOFT_RUNS>/manifest.json'
```

`SOFT_REPO` 指向 SOFT 源码目录。`run` 只使用给定的 allocation。`--dry-run` 打印命令、节点数、镜像、环境、配置位置、工作负载和物理故障，无需调度器。缺少真实输入时仍可检查矩阵并导出状态。正式完整矩阵每种规模有 36 个独立运行。生成 smoke 运行时指定 `--mode smoke` 并使用对应 SOFT manifest。换用 64 卡时同时换对应的 SOFT manifest、输出目录和节点列表。已启动的 run 不可覆盖。

已生成完整输入时也可直接用底层启动器。使用同一套镜像、网络环境和配置，在仓库根目录运行并设置当前共享 checkout 的 `REPO_DIR`。

```bash
REPO_DIR='<NEW_CLONE>' bash scripts/launch_dcu.sh --world-size 128 \
  --config '<RUN>/configs/train.json' --faults '<RUN>/configs/faults.json' \
  --output-dir '<RUN>' --jobid '<JOBID>' --nodelist '<NODELIST>' --timeout 86400
```

### 参考输入

每个 SOFT spec 的 `output_dir` 是该重复的参考目录。准备以下输入后才可正式运行。

- `evidence.json` 使用 SOFT 实际观测得到的 `effective_model`、`input_sha256` 和 `runtime`。每个 worker 在容器里核对设备名称、容量、PyTorch、HIP 和镜像。节点日志另存实际镜像 ID、插件和可读取的 DTK 版本。
- `data_cache/samples.json` 描述共同的只读 NumPy 缓存。可用 `generate --cache /绝对路径/samples.json` 指向共用缓存。数组须来自相同的 SOFT GPTDataset，保留文档拼接、EOS、标签、mask 与 split。生成器不重新分词。
- `effective.json` 补充 SOFT 最终生效的精度、优化器和缓存信息。可用 `generate --effective /绝对路径/effective.json` 指定。学习率调度长度随参考 run 改变，批量生成时优先使用每个参考目录自己的文件。SOFT 的计划文件、矩阵生成命令和单独一份训练日志都不能自动提供共同缓存。

缓存 manifest 的 `schema_version` 为 1，还包含 `seq_length`、`seed`、`split`、`generator_version`、`eod_mask_loss` 及与 SOFT 相同的 `input_sha256`。其 `arrays` 对象包含 `sample_ids`、`tokens`、`labels`、`loss_mask`、`position_ids` 五项。每项包含相对 manifest 的 `file` 路径和该 .npy 文件的 `sha256`。ID 数组是一维的 SOFT shuffled dataset 下标，行序是全局消费顺序。其余数组形状均为 [样本数, 2048]，样本数至少支持本次训练的全部步骤。保持源数组 dtype，以便核对 SOFT 前 8 个样本的原始字节摘要。

`effective.json` 字段见 `resihp.eval.translate`。精度字段 `main_params_dtype`、`main_grads_dtype`、`exp_avg_dtype`、`exp_avg_sq_dtype` 使用规范值 `fp32`。优化器字段包括 `adam_beta1/adam_beta2/adam_eps`、`weight_decay`、`decoupled_weight_decay`、`apply_wd_to_qk_layernorm`、`lr/min_lr/lr_decay_style/lr_warmup_iters/lr_decay_iters`、`clip_grad`、`init_method_std`。布尔字段还包括 `scaled_init`、`calculate_per_token_loss`、`eod_mask_loss`、`reset_position_ids` 和 `reset_attention_mask`。`scaled_init` 表示 attention output 和 MLP down 是否使用随层数缩放的初始化。`sample_arrays_sha256` 是共同缓存导出时记录的五个数组文件摘要，键为数组名。请从实际有效配置及缓存导出记录填写这些值。

### 训练、恢复与计时

模型随机初始化。每个逻辑参数按名称和固定分块生成，进程只保存当前 stage 的本地分片。Dropout 随机流由模型 seed、sample ID、全局层、操作和注意力分片决定。重计算复用同一随机流。相同 seed 不意味着 SOFT 和 ResiHP 产生相同权重。小模型数值检验从逐元素相同的权重起步。

梯度在持有同一逻辑分片的 rank 间求和。不同副本的 TP 度数不一致时，按最细分片的边界划分区间。Q/K 归一化参数合并各注意力头的梯度，其余复制的归一化参数在每个 TP 组只贡献一份梯度。全部执行 rank 只需共同归约一个标量来计算全局裁剪系数。

每次成功更新后提交数据游标、有效 token 和样本证据。仅在完成步数为 `checkpoint_interval` 的倍数时写入块文件并原子替换共享索引，省去数据块写后读回。tiny 单文件格式由其独立入口处理。健康副本通过 NCCL（DCU 上使用 RCCL）提供所需分片。缺失必要分片且无完整供体时，全模型回退至最近一次磁盘 checkpoint 并回放到故障前提交点。缺少可用文件时一致停机。此路径保留索引一致性校验，索引保存数据游标、累计有效 token、随机流方案和完成步数。

`attempts/0/events` 保存每个 rank 和持续运行的 controller 的 JSONL。`sequence` 是进程内序号，`generation` 是布局版本。故障发生在提交边界。控制器在 TCPStore 放行目标退出前开始计时，收到恢复完成通知后停止计时，因此结果包含轮询延迟。各 rank 的单调时钟只用于计算本进程内耗时。未写盘的步记录 `checkpoint_saved=false`、`save_s=0`。相同 run 不启动第二次 attempt，重复实验使用新的目录。

每个输入 stage 的 TP rank 0 记录实际执行的样本 ID、有效 token 数和内容摘要。导出时逐步核对布局分配、全局样本顺序和共同缓存，请保留该缓存直至导出结束。重复或缺失的样本不会进入有效进度。

`measurements/steps.csv` 的 `commit_interval_s` 来自受保护 rank 0 的相邻提交时间戳，第一步从训练就绪开始。逐步吞吐使用这个完整间隔，包含同步保存。普通步扣除本步的保存时间得到 `compute_s`，包含主机和数据开销。跨故障的首个间隔保留墙钟时间和有效进度，其 `compute_s` 留空。半模拟单独计入保存和恢复耗时。

正式窗口先排除跨故障步，每阶段跳过两个普通预热步，取剩余普通步的最后 3–5 个计算均值，不足 3 个不能用于正式结果。以第 6 步注入、第 12 步结束的实验为例，故障前选第 3–6 步，恢复后选第 10–12 步。`no_fault` 运行 8 步，`continuous4` 在第 6、14、22、30 步注入并运行至第 36 步。smoke 只用于功能验收。启动前被阻止的运行没有训练阶段或恢复记录。

### 256 卡方案 C 的本地校验

`atomic256` 使用 schema v4。8b、14b、32b 的 TP/PP/DP/GBS 分别为
`4/4/16/256`、`4/8/8/128`、`8/8/4/64`。14b 和 32b 每层重计算，8b 关闭重计算。
物理 rank 来自逐 run 的 SOFT spec。`inject_step=3` 对应 `iteration=2`（已经提交两步），
恢复后的第 4 步预热，第 5–7 步计时。无故障用第 3–5 步。
14b 连续验证在第 3、7、11、15 步注入，各段使用 spec 指定的两个稳态步。
三类运行分别终止于第 7、5、18 步，统一使用 18 步余弦学习率周期。

已有共享导出时，以下命令生成和检查首个运行。路径变量均指向仓库外的本地或共享目录。

```bash
python3 -B -m resihp.eval generate --mode atomic256 --world-size 256 \
  --soft-manifest '<SOFT_RUNS>/manifest.json' --shared-cache-root '<SHARED_CACHE>' --output-dir '<OUT>'
python3 -B -m resihp.eval run --run-dir '<OUT>/resihp-14b-single_gpu-r0' --dry-run
```

`SHARED_CACHE/{8b,14b,32b}/` 各含 `samples.json`、`effective.json` 和五个数组；
也可用 `--model`、`--cache`、`--effective` 显式绑定单模型导出。导出命令证据
`generator_argv` 取自同目录的 `cache.json` 或 `effective.json`，用于核对 eval 参数。
每个 spec 的参考运行提供 `evidence.json`。dry-run 核对文件摘要、样本锚点和已生成的 worker 配置；
输出中的节点名与 JOBID 是离线占位符。完整离线示例用 `python -m pytest -q tests/test_eval_atomic.py`。

运行时按当前用户 RUNNING allocation 的节点数降序、JOBID 数值降序选择至少 32 节点的作业，
通过 `srun --overlap` 执行 `check_idle.py`，取当次实测为 `TRUE_IDLE` 且按字母排序的前 32 个节点。
也可同时传入 `--jobid '<JOBID>' --nodelist '<NODELIST>'`，指定恰好 `world_size // 8` 个不同节点。
显式模式仅探测所选节点，全部为 `TRUE_IDLE` 才启动。节点列表支持逗号分隔的节点名，也支持用 `scontrol` 展开的 Slurm 压缩表达式。
每节点的物理 rank 根据保存的节点表确定。每份结果在本 run 的 `measurements/measurements.json`。
`stages[].t_s` 为扣除同步保存的计算秒数，实际吞吐包含保存时间，有效 token 按 loss mask 计数。
恢复峰值来自恢复区间各幸存 rank 的分配峰值。控制器用同一时钟观测启动、rank 0 就绪、最终提交和 worker 退出。
首个故障运行在同目录树中的同模型无故障结果导出后，再次执行
`python3 -B -m resihp.eval export --run-dir '<OUT>/resihp-14b-single_gpu-r0'` 即可配对计算实测窗口的 ETTR。

v4 的 `checkpoint_interval=20` 同时用于训练保存和 SOFT 投影。短窗口没有到达保存周期，
按 `checkpoint_save_count` 核实实际次数。外部 256 卡兼容入口的恢复墙钟截至控制器收到返回信号，`recovery_credit_steps=0`。
恢复后首步从同一 rank 的 `step_start` 量到提交并扣除保存耗时。对于各模型的 `single_gpu`，
导出器使用运行时的显存预算重建初始和故障后的计划，校验计划摘要后沿该模型的
`contract.continuous_trace` 逐次重算活动 rank，供 SOFT 的 `rank_trace` 投影使用。

安装 SOFT 的 `jsonschema>=4.18,<5` 依赖，设置 `SOFT_REPO` 指向正式分支检出目录后，
`python -m pytest -q tests/test_eval_atomic_import.py` 使用该分支生成 spec，逐份执行
`import-measurements` 并验证连续故障投影。该测试的共享缓存、参考观测及训练事件均为 CPU 合成数据。

### 四级 Weak Scaling 的本地校验

每个规模使用 SOFT 为该规模生成的 v4 manifest。设置 `SOFT_REPO` 指向对应交付版本，
将 Chameleon 共享导出放在 `<SHARED_CACHE>/<N>g/<model>/`。单模型也可分别传入
`--cache .../samples.json` 和 `--effective .../effective.json`。每个规模使用独立输出目录。

| 卡数 N | 节点数 | 8b DP / GBS | 生成用例数 | 弱扩展轨迹故障数 |
|---:|---:|---:|---:|---:|
| 32 | 4 | 2 / 32 | 2 | 1 |
| 64 | 8 | 4 / 64 | 2 | 2 |
| 128 | 16 | 8 / 128 | 2 | 4 |
| 256 | 32 | 16 / 256 | 10 | 8 |

```bash
python3 -B -m resihp.eval generate --mode atomic256 --world-size 32 \
  --soft-manifest '<SOFT_RUNS>/32g/manifest.json' --shared-cache-root '<SHARED_CACHE>' \
  --output-dir '<OUT>/32g'
python3 -B -m resihp.eval run --run-dir '<OUT>/32g/resihp-8b-single_gpu-r0' --dry-run
```

32、64、128 卡各生成 8b 的 `no_fault` 和 `single_gpu`，沿用 256 卡的计时窗口。
首个故障在第 3 步前杀 rank 13。8b 保持 TP=4、PP=4、关闭重计算。节点选择按所需节点数
筛选作业，再按节点数和数值 JOBID 降序选取，空闲节点按字母排序。

弱扩展测量的 `applicable_intervals_s` 为六档参考 MTBF 乘以 `256/N`。在 `single_gpu` 记录中，
导出器核对实测布局摘要和恢复后的活动 rank 集合，再沿每条轨迹独立重算活动 rank。
轨迹取自 spec 或 manifest。对于仅通过 `weak_scaling.fault_ranks(N)` 发布弱扩展轨迹的 SOFT 版本，
生成器读取该接口并把事件列表写入运行 manifest。轨迹指纹覆盖原始有序事件。
256 卡 8b 的 `continuous_policy` 保留四事件合同，`continuous_policies[trace_hash]` 分别提供四事件和八事件结果。
若 256 卡输入只声明旧轨迹且使用平铺的 `--shared-cache-root`，导出沿用冻结合同的四事件策略和隐式间隔。
需要从 SOFT 接口补入八事件轨迹时，使用按规模组织的缓存目录或显式的缓存文件路径。

本地完整矩阵和动态轨迹的验收命令为 `python -m pytest -q tests/test_eval_weak_scaling.py`。

### 单节点数值验收

在目标镜像内暴露同一节点的两张空闲 DCU 后运行以下测试。测试用真实 RCCL 组执行 TP2 的 BF16 前向和更新，对照从相同舍入权重起步的 CPU FP32 参考模型。没有两张 HIP 设备时 pytest 会跳过该项。小模型数值结果不能用于正式吞吐表。

```bash
python3 -m pytest -q 'tests/test_qwen_e2e.py::test_bf16_against_dense_fp32[nccl]'
```
