# 8B checkpoint 全停重启实验

在 `zz-login02` 上使用已有的 8 节点分配。训练、交接和本仓推演均只读本仓合同及共享样本缓存。下面的耗时按 ResiHP 历史启动、步时、收尾和 Megatron 历史读写量级估算，供预留时间。共享存储拥堵或 Slurm 启动延迟会改变实际耗时。

| 顺序与单项名 | 卡数 | 步数 | 稳态窗口 | 保存 | 预计用时 |
|---|---|---|---|---|---|
| nofault32 | 32 | 5 | 3–5 | 0 | 2–3 分钟 |
| single32 | 32 → 16 | 7 | 5–7 | 第 2 步一次 | 5–8 分钟 |
| nofault64 | 64 | 5 | 3–5 | 0 | 2–3 分钟 |
| single64 | 64 → 32 | 7 | 5–7 | 第 2 步一次 | 5–8 分钟 |

## 准备独立工作树

把尖括号占位符连同括号一起替换，`<SHA40>` 填此次交付的完整小写 SHA。先在 ResiHP 仓库执行下列命令。逐行确认成功，远端分支、抓取结果与交付 SHA 一致。没有网络时可从经核对的离线 Git 镜像抓取同一分支到下面的远端跟踪引用。不要使用浅历史。若上游恢复分支有更新，先核对 [同步记录](PROGRESS.md) 并合入共用底座的变更，重新发布后再跑。

```bash
git ls-remote --heads origin refs/heads/codex/ckpt-restart-v1 refs/heads/codex/resihp-recovery-v2
git fetch origin refs/heads/codex/ckpt-restart-v1:refs/remotes/origin/codex/ckpt-restart-v1
git rev-parse refs/remotes/origin/codex/ckpt-restart-v1
git worktree add --detach '<NEW_WORKTREE>' '<SHA40>'
cd '<NEW_WORKTREE>'
git rev-parse HEAD
git status --porcelain --untracked-files=all
git merge-base --is-ancestor 52f868be95d775ba2cedfa4b5a39bd67795e99fc HEAD
```

状态输出应为空，最后一行应成功。脚本离线核对 HEAD、远端跟踪引用、完整 SHA、端口修复祖先和干净工作区。工作树、缓存、输出目录应互相独立，计算节点可见。缓存根目录应包含 `32g/8b`、`64g/8b`，每个规模有 `cache.json`、`effective.json`、`samples.json` 和五个数组。沿用 ws4-20261211-v2 共享缓存，缺件或验签失败即停，禁止现场重建。

## 预检与正式运行

`<DRY>`、`<RUN>`、`<RETRY>` 都是从未用过的不同目录名。切勿使用 `atomic256-20261211-114034`。预检只生成规格并校验合同、数组和 worker 配置，不调用 Slurm。检查四条预览的输入状态和故障位置。正式启动前再验原始输入与同规模固定签名。

```bash
python3 -B scripts/run_ckpt_matrix.py --expected-commit '<SHA40>' --shared-cache-root '<CACHE_ROOT>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<DRY>' --dry-run < /dev/null
df -h /public/home/qianyj1
python3 -B scripts/run_ckpt_matrix.py --expected-commit '<SHA40>' --shared-cache-root '<CACHE_ROOT>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<RUN>' --jobid '<JOBID>' < /dev/null
```

- `<JOBID>` 必须是本账号现有的 RUNNING 8 节点作业。每项先用 `check_idle.py` 实测全部 8 个节点，按节点名选前 4 或 8 个 TRUE_IDLE。缺结果、重复记录或空闲不足即停。所有 srun 只起 step，标准输入均接 /dev/null。中断只处理本次启动的子进程和带本次标识的容器，不执行 scancel。
- 每次 single 启动前及第 2 步落盘前执行 `df -h /public/home/qianyj1`，用 `df -B1 --output=avail` 核算可用字节。单份张量 114,684,975,104 字节，约 106.8 GiB，另预留索引与块尾空间。可用字节减预计写入量须至少 200,000,000,000 字节。两份都保留，开始时最好有超过 430 GB 可用。查询失败或不足即停，查看终端、launcher.log 和 rank 0 事件。禁止自动删除文件或目录，保留全部 `checkpoints/iter_0000002`、`measurements/` 和失败现场。
- 独立运行之间脚本等 15 秒。单项补跑另选新目录，手动与上一项间隔至少 15 秒。一次故障重启内部没有这段等待。下面只在需要补跑时使用，可换成表中任一单项名。

```bash
sleep 15
python3 -B scripts/run_ckpt_matrix.py --expected-commit '<SHA40>' --shared-cache-root '<CACHE_ROOT>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<RETRY>' --jobid '<JOBID>' --only single64 < /dev/null
```

## 运行证据与核对

- 目录按 `32g`、`64g` 和 `ckpt_restart-8b-场景-r0` 分层。每项单独生成 tar.gz 和 .sha256，失败包带 `-FAILED`。包保留索引和测量，不打包大分片、临时目录和认证文件。进入输出根目录后用 `sha256sum -c nofault32.tar.gz.sha256 single32.tar.gz.sha256 nofault64.tar.gz.sha256 single64.tar.gz.sha256` 校验，单项仅写相应文件。解包到空目录，保留相对路径。
- 检查 `measurements/measurements.json` 的 `status=ok`、提交、样本、窗口和保存次数。single 第 2 步提交后、第 3 步前终止物理 rank 13。按 20 ms 轮询退出，旧 worker 全部退出、原 step 结束、容器清理并确认端口释放后才起新一代。两代分别记录在 `attempts/0`、`attempts/1`，查 `rdzv/endpoint.json`、`released.json`、节点回执、日志与事件。每代 TCPStore 由系统分配空闲端口。保留头节点，时间线使用该节点单调时钟。
- TP4×PP4 不变，优先用完好整节点，最大 DP 还须整除全局 batch。32 卡由 DP2 降为 DP1，64 卡剩 63 卡但 DP3 不能整除 64，降为 DP2。每副本累积 16 → 32。重启按逻辑分片加载，物理 rank 映射见 layouts。第 3 步是首个恢复提交，只抵扣一次。第 4 步是首个普通步。实测回滚 0 步不具代表性。
- 每卡 save_s 覆盖发起保存、分片写完、索引原子发布及发布通知，load_s 覆盖开始读取至本卡状态安装和设备同步完成。各取跨卡最大值。保存仅 DP 副本 0 写一份模型，其他卡等发布。有效带宽按实际累计文件字节除以相应最大耗时，加载包含多副本、重复张量和索引读取。文件系统缓存会影响结果。报告另给单份张量的逻辑带宽、逐卡时间、分位数与最慢卡。对照 Megatron 32 卡 50.86 s、28.45 s 时先查字节量、慢卡与存储负载，缺少证据时保留归因不确定性。
- 故障请求至第 3 步有效提交为 wall_s。检测截止于 supervisor 确认退出，故障收尾截止于旧训练进程全退。restart_init_s 从新一代头节点启动记录至开始读取，拆为容器与进程、通信组、模型与优化器。旧容器退出、step 切换等时间保留在 wall_s 和未归属时间中。逐卡加载的最大值与头节点时间线若有重叠，另列 overlap_s。恢复峰值覆盖新进程至第 3 步提交。正式运行关闭诊断计时器和保存后校验，固定 TORCH_COMPILE_DISABLE=1。

## 离线生成对照表

在本仓工作树执行。若分批收集，可重复传 `--output-root`，每个规模须恰有一份成功的 nofault 与 single，提交和数据证据相同。遇到失败包或重复补跑，只解包选定的成功项。报告目录必须是新目录。

```bash
python3 -B scripts/report_ckpt_restart.py --output-root '<UNPACKED_ROOT>' --report-dir '<NEW_REPORT>'
```

本地需要原版交叉验证时，在上面命令中追加 `--soft-repo '<SOFT_GIT>'`，使用另一个新报告目录。只读提取 SOFT 提交 `fa70f2121fca946d99a55fdbb85ef320b0060de8` 的 Git 对象，在独立进程中运行原版 simulate 和 atomic_projection。报告目录必须在 SOFT 工作区外。训练和交接无需 SOFT。

`report.md` 汇总实测、同规模第 3–5 步逐步 loss 差值、32 卡历史 2.839 s 减本次无故障步时、I/O、推演、差异与附录。历史差值可能包含运行间波动。每个规模的 JSON 文件头均记录来源目录、原始 SHA-256、代码提交及算法。

| 文件 | 用途 |
|---|---|
| 原始 measurements.json | v4 测量保持原样。nofault 不存盘，标明 C 来自同规模 single。single 故障前 t_s 留空 |
| paired_reference.json、paired_single.json | 仅供计算。配入同规模 nofault 的 t0 和 single 第 2 步的 C |
| projections.json | 基于实测成本的推演。Restart-p 取整及未取整复算并列，另有免费逐步存盘、替换节点和固定 50/100 步 |
| soft_preview.json、preview_diff.json | 指定 SOFT 时输出固定版本预览和逐项差异。未指定时输出 local_diff.json |

D 是合同中 256 卡参考秒数，Δ_N = D × 256 / N。每个 D 计算 p = round(√(2CΔ_N) / t0)，期望回滚 p/2 步。主口径按 atomic_projection 将无故障初启和最终收尾各计一次，另报秒数及分母占比。附录仅以 Δ_N 为分母，按 simulate 窗口吞吐计算并列出百分点差。三类额外变体只由本仓推演。固定版 SOFT 仅供预览，论文主表由 SOFT 届时用最新版 simulate 统一导入四系统原始 v4 测量生成，采用其未取整复算结果。不要将配对输入或预览当作原始测量导入。
