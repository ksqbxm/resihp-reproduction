# ResiHP 8B 评测合同与训练超参核对

来源为 SOFT `fa70f2121fca946d99a55fdbb85ef320b0060de8` 的 `experiments/e2e_eval/config.py`、`entrypoint.py` 和 `contracts/v4/{spec,measurements}.schema.json`。本目录为一次性提取的副本。运行时只读本地文件。以后统一变更实验配置时，按通知手动同步，并在 `docs/PROGRESS.md` 记录来源、改动和验证结果。

两个规模目录各自保存原始 `layout()` 输出、场景规格和相对路径清单。清单的 `weak_scaling_trace` 来自 `weak_trace(fault_ranks(world))`，只供离线投影使用。场景规格保留来源方法 `soft` 和原始 `workload_id`。为满足 v4 格式，`output_dir` 使用占位符 `{run_dir}`。加入 `_source` 后重算 `config_id`。实际输出位置由 ResiHP 指定。两份 schema 仅增加 `$comment` 来源说明，保留同目录相对引用。

## 调度单位

Megatron 的 `lr_decay_steps`、`wd_incr_steps` 按累计样本计。每次成功更新增加一个全局批量。学习率的总样本数为 `18 × GBS`，权重衰减的总样本数为 `train_iters × GBS`。

| 场景 | TP × PP × DP | GBS | 训练更新次数 | LR 样本区间 | WD 样本区间 | 稳态更新序号 |
|---|---|---:|---:|---:|---:|---|
| 32 卡 no_fault | 4 × 4 × 2 | 32 | 5 | 0–576 | 0–160 | 3、4、5 |
| 32 卡 single_gpu | 4 × 4 × 2 | 32 | 7 | 0–576 | 0–224 | 5、6、7 |
| 64 卡 no_fault | 4 × 4 × 4 | 64 | 5 | 0–1152 | 0–320 | 3、4、5 |
| 64 卡 single_gpu | 4 × 4 × 4 | 64 | 7 | 0–1152 | 0–448 | 5、6、7 |

ResiHP 以已完成的优化器更新数除以 18 计算余弦进度。固定 GBS 时，这与累计样本数除以 LR 总样本数相等。两次更新后注入 rank 13 故障，第 3 次更新使用进度 2/18，学习率约为 `9.72861679354e-6`。WD 在整个区间内恒定。

调度依据为同一 SOFT 提交中的 `Megatron-LM/megatron/training/training.py` 第 1833–1836 行、`training/config/training_config.py` 第 228 行、`training/arguments.py` 第 1365–1369 行、`core/optimizer_param_scheduler.py` 和 `hcu_megatron/training/training_nu.py` 第 1785 行。

## 参数逐项核对

下表按 SOFT 训练参数及其默认值与 ResiHP 实现核对。它描述配置和调度规则，不代表两种运行时的逐位训练结果。

| 字段 | SOFT fa70f21 | ResiHP 8B |
|---|---|---|
| Transformer 层数、隐藏维、FFN 维度 | 36、4096、12288 | 36、4096、12288 |
| 查询头、KV 组、每头维度 | 32、8、128 | 32、8、128 |
| 词表 padding 后大小 | 152064 | 152064 |
| 序列长度、MBS、每副本初始 microbatch | 2048、1、16 | 2048、1、16 |
| 初始 PP 分层 | 10/10/10/6 | 10/10/10/6 |
| 位置编码、旋转基数 | RoPE、1000000 | RoPE、1000000 |
| 注意力、softmax、QK 归一化 | GQA、FP32、开启 | GQA、FP32、开启 |
| 激活、归一化、epsilon | SwiGLU、RMSNorm、1e-5 | SwiGLU、RMSNorm、1e-5 |
| 线性层 bias、嵌入与输出共享权重 | 均关闭 | 均关闭 |
| 训练精度、重算 | BF16、关闭 | BF16、关闭 |
| 主权重、累计梯度、Adam 两个矩 | 均为 FP32 | 均为 FP32 |
| 随机种子、故障种子 | 1234、1234 | 1234、1234 |
| 数据划分、样本缓存长度 | 98/1/1、18 × GBS | 98/1/1、18 × GBS |
| EOD mask loss、重置位置、重置注意力、按 token 计损失 | 均关闭 | 均关闭 |
| 注意力 dropout、隐藏层 dropout | 0.1、0.1 | 0.1、0.1 |
| 初始化标准差、输出投影缩放 | 0.02、除以 √72 | 0.02、除以 √72 |
| 优化器、β₁、β₂、epsilon | Adam 解耦衰减、0.9、0.999、1e-8 | AdamW、0.9、0.999、1e-8 |
| 全局梯度裁剪 | 1.0 | 1.0 |
| LR 起点、下限、衰减、预热 | 1e-5、1e-6、余弦、0 | 1e-5、1e-6、余弦、0 |
| WD 起点、终点、策略 | 0.01、0.01、constant | 0.01、0.01、恒定 |
| 一维归一化参数含 QK 的 WD | 0 | 0 |
| 磁盘 checkpoint 间隔 | 20 次更新 | 20 次更新 |

词表依据为 SOFT `docs/soft_eval_v2_runbook.md`。默认值与参数分组依据为 `Megatron-LM/megatron/core/transformer/transformer_config.py`、`core/optimizer/optimizer_config.py` 和 `core/optimizer/__init__.py`。ResiHP 端见 `resihp/eval_inputs.py`、`resihp/eval.py`、`resihp/qwen.py` 与 `resihp/parallel/pp.py`。

在仓库根目录运行 `python -m pytest -q tests/test_local_contract.py tests/test_standalone.py`，核对四份原始工作负载指纹、调度样本数、每次 AdamW 更新的 LR 与 WD、所有副本的布局及独立生成流程。
