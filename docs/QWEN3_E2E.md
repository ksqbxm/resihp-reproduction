# ResiHP 作为 SOFT 基线的运行说明

正式运行从 SOFT 的 `manifest.json` 选取同一模型、world、模式、场景和重复编号，再生成 ResiHP 配置。128 卡使用 16 个节点，64 卡使用 8 个节点，每节点 8 个 worker。生成器默认沿用 SOFT 的初始 TP/PP/DP。可用 `--tp`、`--pp` 指定合法布局，GBS 仍取参考运行的值。故障后由 ResiHP 自己规划。

## 生成与运行

当前只接受 SOFT schema v3 和 `compact-committed-batch-v3`。请用当前代码重新生成旧配置和不含逐步证据的测量。共同 NumPy 样本缓存使用独立的格式版本。

在 ResiHP 根目录执行。登录节点需要 Python 3.10+ 和 NumPy，容器需要镜像自带的 PyTorch。代码、缓存、参考记录和输出目录必须在所有节点可见的挂载内。示例中的 `paper128` 是 SOFT 已生成的矩阵。新的输出目录必须位于仓库外。

```bash
SOFT_RUNS=/public/home/qianyj1/e2e_runs/paper128
OUTPUT=/public/home/qianyj1/resihp_e2e/paper128
python3 -m resihp.eval generate --soft-manifest "$SOFT_RUNS/manifest.json" \
  --world-size 128 --output-dir "$OUTPUT"

RUN="$OUTPUT/resihp-14b-single_gpu-r0"
python3 -m resihp.eval run --run-dir "$RUN" --jobid "$JOBID" --nodelist "$NODELIST" --dry-run
python3 -m resihp.eval run --run-dir "$RUN" --jobid "$JOBID" --nodelist "$NODELIST"
python3 -m resihp.eval export --run-dir "$RUN"

python3 "$SOFT_REPO/experiments/e2e_eval/eval.py" import-measurements \
  --input "$RUN/measurements/measurements.json" --manifest "$SOFT_RUNS/manifest.json"
python3 "$SOFT_REPO/experiments/e2e_eval/eval.py" report --manifest "$SOFT_RUNS/manifest.json"
```

`SOFT_REPO` 指向 SOFT 源码目录。`run` 只使用给定的 allocation。`--dry-run` 打印命令、节点数、镜像、环境、配置位置、工作负载和物理故障，无需调度器。缺少真实输入时仍可检查矩阵并导出状态。正式完整矩阵每种规模有 36 个独立运行。生成 smoke 运行时指定 `--mode smoke` 并使用对应 SOFT manifest。换用 64 卡时同时换对应的 SOFT manifest、输出目录和节点列表。已启动的 run 不可覆盖。

已生成完整输入时也可直接用底层启动器。使用同一套镜像、网络环境和配置，在仓库根目录运行并设置当前共享 checkout 的 `REPO_DIR`。

```bash
REPO_DIR="$PWD" bash scripts/launch_dcu.sh --world-size 128 \
  --config "$RUN/configs/train.json" --faults "$RUN/configs/faults.json" \
  --output-dir "$RUN" --jobid "$JOBID" --nodelist "$NODELIST" --timeout 86400
```

## 参考输入

每个 SOFT spec 的 `output_dir` 是该重复的参考目录。准备以下输入后才可正式运行。

- `evidence.json` 使用 SOFT 实际观测得到的 `effective_model`、`input_sha256` 和 `runtime`。每个 worker 在容器里核对设备名称、容量、PyTorch、HIP 和镜像。节点日志另存实际镜像 ID、插件和可读取的 DTK 版本。
- `data_cache/samples.json` 描述共同的只读 NumPy 缓存。可用 `generate --cache /绝对路径/samples.json` 指向共用缓存。数组须来自相同的 SOFT GPTDataset，保留文档拼接、EOS、标签、mask 与 split。生成器不重新分词。
- `effective.json` 补充 SOFT 最终生效的精度、优化器和缓存信息。可用 `generate --effective /绝对路径/effective.json` 指定。学习率调度长度随参考 run 改变，批量生成时优先使用每个参考目录自己的文件。SOFT 的计划文件、矩阵生成命令和单独一份训练日志都不能自动提供共同缓存。

缓存 manifest 的 `schema_version` 为 1，还包含 `seq_length`、`seed`、`split`、`generator_version`、`eod_mask_loss` 及与 SOFT 相同的 `input_sha256`。其 `arrays` 对象包含 `sample_ids`、`tokens`、`labels`、`loss_mask`、`position_ids` 五项。每项包含相对 manifest 的 `file` 路径和该 .npy 文件的 `sha256`。ID 数组是一维的 SOFT shuffled dataset 下标，行序是全局消费顺序。其余数组形状均为 [样本数, 2048]，样本数至少支持本次训练的全部步骤。保持源数组 dtype，以便核对 SOFT 前 8 个样本的原始字节摘要。

`effective.json` 字段见 `resihp.eval.translate`。精度字段 `main_params_dtype`、`main_grads_dtype`、`exp_avg_dtype`、`exp_avg_sq_dtype` 使用规范值 `fp32`。优化器字段包括 `adam_beta1/adam_beta2/adam_eps`、`weight_decay`、`decoupled_weight_decay`、`apply_wd_to_qk_layernorm`、`lr/min_lr/lr_decay_style/lr_warmup_iters/lr_decay_iters`、`clip_grad`、`init_method_std`。布尔字段还包括 `scaled_init`、`calculate_per_token_loss`、`eod_mask_loss`、`reset_position_ids` 和 `reset_attention_mask`。`scaled_init` 表示 attention output 和 MLP down 是否使用随层数缩放的初始化。`sample_arrays_sha256` 是共同缓存导出时记录的五个数组文件摘要，键为数组名。请从实际有效配置及缓存导出记录填写这些值。

## 训练、恢复与计时

模型随机初始化。每个逻辑参数按名称和固定分块生成，进程只保存当前 stage 的本地分片。Dropout 随机流由模型 seed、sample ID、全局层、操作和注意力分片决定。重计算复用同一随机流。相同 seed 不意味着 SOFT 和 ResiHP 产生相同权重。小模型数值检验从逐元素相同的权重起步。

梯度在持有同一逻辑分片的 rank 间求和。不同副本的 TP 度数不一致时，按最细分片的边界划分区间。Q/K 归一化参数合并各注意力头的梯度，其余复制的归一化参数在每个 TP 组只贡献一份梯度。全部执行 rank 只需共同归约一个标量来计算全局裁剪系数。

每次成功更新后，完整逻辑状态写入各 writer 的块文件，读回验证后原子替换共享索引。tiny 单文件格式由其独立入口处理。恢复时，各幸存进程先验证本地可见的索引，并就校验结果和索引摘要达成一致，再交换分片信息。索引保存数据游标、累计有效 token、随机流方案和完成步数。余弦调度器与 Adam 步号由已验证的提交步数恢复。

`attempts/0/events` 保存每个 rank 和持续运行的 controller 的 JSONL。`sequence` 是进程内序号，`generation` 是布局版本。故障发生在保存完成后。控制器在 TCPStore 放行目标退出前开始计时，收到恢复完成通知后停止计时，因此结果包含轮询延迟。该区间没有新提交的训练步。各 rank 的单调时钟只用于计算本进程内耗时。每步保存按 N=1 单独计费。相同 run 不启动第二次 attempt，重复实验使用新的目录。

每个输入 stage 的 TP rank 0 记录实际执行的样本 ID、有效 token 数和内容摘要。导出时逐步核对布局分配、全局样本顺序和共同缓存，请保留该缓存直至导出结束。重复或缺失的样本不会进入有效进度。

`measurements/steps.csv` 的 `commit_interval_s` 来自受保护 rank 0 的相邻提交时间戳，第一步从训练就绪开始。逐步吞吐使用这个完整间隔，包含同步保存。普通步扣除本步的保存时间得到 `compute_s`，包含主机和数据开销。跨故障的首个间隔保留墙钟时间和有效进度，其 `compute_s` 留空。半模拟单独计入保存和恢复耗时。

正式窗口先排除跨故障步，每阶段跳过两个普通预热步，取剩余普通步的最后 3–5 个计算均值，不足 3 个不能用于正式结果。以第 6 步注入、第 12 步结束的实验为例，故障前选第 3–6 步，恢复后选第 10–12 步。`no_fault` 运行 8 步，`continuous4` 在第 6、14、22、30 步注入并运行至第 36 步。smoke 只用于功能验收。启动前被阻止的运行没有训练阶段或恢复记录。

## 256 卡方案 C 的本地校验

`atomic256` 使用 schema v4。8b、14b、32b 的 TP/PP/DP/GBS 分别为
`4/4/16/256`、`4/8/8/128`、`8/8/4/64`。14b 和 32b 每层重计算，8b 关闭重计算。
物理 rank 来自逐 run 的 SOFT spec。`inject_step=3` 对应 `iteration=2`（已经提交两步），
恢复后的第 4 步预热，第 5–7 步计时。无故障用第 3–5 步。
14b 连续验证在第 3、7、11、15 步注入，各段使用 spec 指定的两个稳态步。
三类运行分别终止于第 7、5、18 步，统一使用 18 步余弦学习率周期。

已有共享导出时，以下命令生成和检查首个运行。路径变量均指向仓库外的本地或共享目录。

```bash
python -m resihp.eval generate --mode atomic256 --world-size 256 \
  --soft-manifest "$SOFT_RUNS/manifest.json" --shared-cache-root "$SHARED_CACHE" --output-dir "$OUT"
python -m resihp.eval run --run-dir "$OUT/resihp-14b-single_gpu-r0" --dry-run
```

`SHARED_CACHE/{8b,14b,32b}/` 各含 `samples.json`、`effective.json` 和五个数组；
也可用 `--model`、`--cache`、`--effective` 显式绑定单模型导出。导出命令证据
`generator_argv` 取自同目录的 `cache.json` 或 `effective.json`，用于核对 eval 参数。
每个 spec 的参考运行提供 `evidence.json`。dry-run 核对文件摘要、样本锚点和已生成的 worker 配置；
输出中的节点名与 JOBID 是离线占位符。完整离线示例用 `python -m pytest -q tests/test_eval_atomic.py`。

运行时按当前用户 RUNNING allocation 的节点数降序、JOBID 数值降序选择至少 32 节点的作业，
通过 `srun --overlap` 执行 `check_idle.py`，取剔除黑名单后按字母排序的前 32 个空闲节点。
也可同时传入 `--jobid "$JOBID" --nodelist "$NODELIST"`，指定恰好 `world_size // 8` 个不同节点。
显式模式先检查黑名单，再仅探测所选节点，全部为 `TRUE_IDLE` 才启动。节点列表支持逗号分隔的节点名，也支持用 `scontrol` 展开的 Slurm 压缩表达式。
每节点的物理 rank 根据保存的节点表确定。每份结果在本 run 的 `measurements/measurements.json`。
`stages[].t_s` 为扣除同步保存的计算秒数，实际吞吐包含保存时间，有效 token 按 loss mask 计数。
恢复峰值来自恢复区间各幸存 rank 的分配峰值。控制器用同一时钟观测启动、rank 0 就绪、最终提交和 worker 退出。
首个故障运行在同目录树中的同模型无故障结果导出后，再次执行
`python -m resihp.eval export --run-dir "$OUT/resihp-14b-single_gpu-r0"` 即可配对计算实测窗口的 ETTR。

v4 的 `checkpoint_interval=20` 供 SOFT 投影摊销保存耗时。ResiHP 在短窗口中每步实际保存，
记录为 `observed_checkpoint_interval=1`。恢复墙钟截至控制器收到返回信号，`recovery_credit_steps=0`。
恢复后首步从同一 rank 的 `step_start` 量到提交并扣除保存耗时。对于各模型的 `single_gpu`，
导出器使用运行时的显存预算重建初始和故障后的计划，校验计划摘要后沿该模型的
`contract.continuous_trace` 逐次重算活动 rank，供 SOFT 的 `rank_trace` 投影使用。

安装 SOFT 的 `jsonschema>=4.18,<5` 依赖，设置 `SOFT_REPO` 指向正式分支检出目录后，
`python -m pytest -q tests/test_eval_atomic_import.py` 使用该分支生成 spec，逐份执行
`import-measurements` 并验证连续故障投影。该测试的共享缓存、参考观测及训练事件均为 CPU 合成数据。

## 四级 Weak Scaling 的本地校验

每个规模使用 SOFT 为该规模生成的 v4 manifest。设置 `SOFT_REPO` 指向对应交付版本，
将 Chameleon 共享导出放在 `$SHARED_CACHE/${N}g/<model>/`。单模型也可分别传入
`--cache .../samples.json` 和 `--effective .../effective.json`。每个规模使用独立输出目录。

| 卡数 N | 节点数 | 8b DP / GBS | 生成用例数 | 弱扩展轨迹故障数 |
|---:|---:|---:|---:|---:|
| 32 | 4 | 2 / 32 | 2 | 1 |
| 64 | 8 | 4 / 64 | 2 | 2 |
| 128 | 16 | 8 / 128 | 2 | 4 |
| 256 | 32 | 16 / 256 | 10 | 8 |

```bash
N=32
python -m resihp.eval generate --mode atomic256 --world-size "$N" \
  --soft-manifest "$SOFT_RUNS/${N}g/manifest.json" --shared-cache-root "$SHARED_CACHE" \
  --output-dir "$OUT/${N}g"
python -m resihp.eval run --run-dir "$OUT/${N}g/resihp-8b-single_gpu-r0" --dry-run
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

## 单节点数值验收

在目标镜像内暴露同一节点的两张空闲 DCU 后运行以下测试。测试用真实 RCCL 组执行 TP2 的 BF16 前向和更新，对照从相同舍入权重起步的 CPU FP32 参考模型。没有两张 HIP 设备时 pytest 会跳过该项。小模型数值结果不能用于正式吞吐表。

```bash
python3 -m pytest -q 'tests/test_qwen_e2e.py::test_bf16_against_dense_fp32[nccl]'
```
