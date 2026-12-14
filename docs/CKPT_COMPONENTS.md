# ckpt_restart 分量测量交接

## NFSv3 修复后接续已有 M1

先等旧 M1 命令完全返回，再到单独的干净工作树使用新版本。不要在仍在运行的旧工作树中切换提交或更新其跟踪引用。旧版允许沿用的 SHA 仅为 `63addc050aaddbcb2ac5e4242ee6899d68949176`，范围仅 M5、M1。若 M1 完成真实 20 步且通过下述比较，保留两个原始文件，沿用同一输出根从 M2 开始。若 M1 会合失败，保留失败目录，在新根按 M5、M1 顺序重试。若步长差超过 5%，停下报告。

使用已发布的 192000 条 14B 缓存时，推荐以下入口。先导出 CK14_SHA 为新工作树完整提交，CK14_ROOT 为已执行 M5 的实验根路径或目录名，CK14_JOB 为本人的 RUNNING 作业号。后三项使用同一新提交，启动前复验 M1 样本、缓存、r3 交接文件和清单。M1 的对比采用第 2–20 步相邻提交间隔中位数，相对 SOFT 2.540 秒允许 [2.413, 2.667] 秒，显存峰值对照 10.38 GiB。保留原有全 20 步和第 4–20 步统计。

逐条执行，每次等上一项通过。M2 和两个 M3 变体使用至少 32 节点，M4 至少 16 节点。运行后的汇总和验收命令见文末。

```bash
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m2 < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m3a < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m3b < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m4 < /dev/null
```

所有节点必须能解析有序列表中的首节点名并连接其短时 TCP 监听端口。用于训练的 TCPStore 依然使用 eno1 和动态端口。M3 通过 Slurm 标准输出接收观察地址，保留原 TCP 连通性检查。遇到故障只取本次的 launcher.log、对应 attempt 的 controller.log 和有关 rank 的短片段。运行中不要提前探测未来的 checkpoint 索引、分片或完成文件。

## 完整流程

优先在 `zz-login02` 运行。只测单次故障、同步保存和步长。任务不运行故障链、半模拟或 32B。字段、合同及误差见 [schema 和核对结果](CKPT_COMPONENTS_SCHEMA.md)。

把所有尖括号连同括号一起替换。每个代码块按顺序执行，任一行失败都停下。分钟数只是预算，未计排队、源文件验签及共享存储争用。

| 顺序 | 分配 / 实际训练 | 预计分钟 | 输出相对 e2e_runs |
|---|---|---:|---|
| ① C1 原版两项 | 恰好 8 节点的 JOB8，取 4 节点，single 重启取 2 节点 | 2–3、5–8 | NEW_C1_N、NEW_C1_S |
| ② M5 | 登录节点 CPU，无作业 | <1 | NEW_ROOT/m5 |
| ③ M1 | JOB32 至少 32 节点，256 卡 | 4–8 | NEW_ROOT/m1 |
| ④ M2 | JOB32 32 节点，256 卡 | 7–15 | NEW_ROOT/m2 |
| ⑤ M3(a) | JOB32 32→32 节点，256→256 卡 | 8–20 | NEW_ROOT/m3a |
| ⑥ M3(b) | JOB32 32→16 节点，256→128 卡 | 8–20 | NEW_ROOT/m3b |
| ⑦ M4 | JOB16 至少 16 节点，依次取 16、8、4 节点 | 共 20–45 | NEW_ROOT/m4dp4、m4dp2、m4dp1 |
| 验收 | 登录节点 CPU | 约 1–3 | NEW_ROOT |

## 准备工作树和磁盘

`<SHA40>` 是此次推送的完整小写 SHA。`<NEW_WT>`、`<C1_WT>` 是共享挂载内两个全新绝对路径。所有 NEW 目录名必须新建，禁止使用 atomic256-20261211-114034。先在本仓服务器副本执行。若无法联网，使用已核实包含同样历史的离线镜像。核对恢复分支，若超出 `0c9dd09ef8b1bfd4a037c106431e47a7fff1bc2f`，先检查共用运行时更新并同步。

```bash
df -h /public/home/qianyj1 &&
python3 -B -c 'import subprocess,sys; n=int(subprocess.check_output(["df","-B1","--output=avail","/public/home/qianyj1"]).splitlines()[-1]); print(n,"bytes available"); sys.exit(n<410000000000)' &&
git ls-remote --heads origin refs/heads/codex/ckpt-restart-v1 refs/heads/codex/resihp-recovery-v2
git fetch origin refs/heads/codex/ckpt-restart-v1:refs/remotes/origin/codex/ckpt-restart-v1
git rev-parse refs/remotes/origin/codex/ckpt-restart-v1
git worktree add --detach '<NEW_WT>' '<SHA40>'
cd '<NEW_WT>'
git merge-base --is-ancestor 52f868be95d775ba2cedfa4b5a39bd67795e99fc HEAD
git merge-base --is-ancestor aab2667506498562c0cae83e16112265ad03cc38 HEAD
git status --porcelain --untracked-files=all
squeue -h -u qianyj1 -t RUNNING -o '%i %D %N'
```

要求两条祖先检查成功、远端 ckpt 与交付 SHA 相同、工作树干净。每次运行还会检查本地远端跟踪引用、端口修复祖先和 HEAD。只指定自己有权使用的 RUNNING 分配。脚本在整份分配上用 `check_idle.py` 重测，仅选择 TRUE_IDLE。没有静态黑名单。每个 srun 均关闭标准输入。无关运行间隔 15 秒，故障重启中间无此等待。

每项启动前以 `df -B1` 检查至少 410,000,000,000 字节。M2 在每次实际保存前另跑 `df -h` 和字节检查。M2 最后一份需留给后续加载，若想随后仍有 410 GB，M2 前建议预留超过 617 GB。C1 single 另保留约 106.8 GiB。任何不足均停止并记录缺口，不清理其他目录。

## ① C1 量级对照

原版脚本要求本地 origin 跟踪引用等于运行版本。用已验证历史中的已发布提交单独建立历史副本，隔离其引用。这里的历史引用只表示 C1 固定版本，不代表今天的远端分支头。不要在该副本执行更新，也不要移动常用仓库的引用。以下使用此前 ws4 缓存根，如服务器挂载不同，仅替换为同一签名的根目录。

```bash
df -h /public/home/qianyj1 &&
python3 -B -c 'import subprocess,sys; n=int(subprocess.check_output(["df","-B1","--output=avail","/public/home/qianyj1"]).splitlines()[-1]); print(n,"bytes available"); sys.exit(n<410000000000)' &&
mkdir -m 700 '<C1_WT>' &&
git -C '<C1_WT>' init &&
git -C '<C1_WT>' fetch --no-tags '<NEW_WT>' aab2667506498562c0cae83e16112265ad03cc38:refs/remotes/origin/codex/ckpt-restart-v1 &&
git -C '<C1_WT>' checkout --detach aab2667506498562c0cae83e16112265ad03cc38
cd '<C1_WT>'
df -h /public/home/qianyj1 &&
python3 -B -c 'import subprocess,sys; n=int(subprocess.check_output(["df","-B1","--output=avail","/public/home/qianyj1"]).splitlines()[-1]); print(n,"bytes available"); sys.exit(n<410000000000)' &&
python3 -uB scripts/run_ckpt_matrix.py --expected-commit aab2667506498562c0cae83e16112265ad03cc38 --only nofault32 --jobid '<JOB8>' --shared-cache-root '/public/home/qianyj1/harry/lxh/e2e_runs/ws4-20261211-v2/shared_cache' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_C1_N>' < /dev/null
sleep 15
df -h /public/home/qianyj1 &&
python3 -B -c 'import subprocess,sys; n=int(subprocess.check_output(["df","-B1","--output=avail","/public/home/qianyj1"]).splitlines()[-1]); print(n,"bytes available"); sys.exit(n<410000000000)' &&
python3 -uB scripts/run_ckpt_matrix.py --expected-commit aab2667506498562c0cae83e16112265ad03cc38 --only single32 --jobid '<JOB8>' --shared-cache-root '/public/home/qianyj1/harry/lxh/e2e_runs/ws4-20261211-v2/shared_cache' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_C1_S>' < /dev/null
```

nofault32 做 5 步、不写快照。single32 做 7 步，只在第 2 步保存。原版的第 2 步内检查按 8B 实际大小保留 200 GB，外层命令增加了开跑前 410 GB 的限制。之后在新版本运行只读比较。它不修改原始 v4 字段。

```bash
cd '<NEW_WT>'
df -h /public/home/qianyj1 &&
python3 -B -c 'import subprocess,sys; n=int(subprocess.check_output(["df","-B1","--output=avail","/public/home/qianyj1"]).splitlines()[-1]); print(n,"bytes available"); sys.exit(n<410000000000)' &&
python3 -B scripts/compare_ckpt_c1.py --nofault '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_C1_N>/32g/ckpt_restart-8b-no_fault-r0/measurements/measurements.json' --single '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_C1_S>/32g/ckpt_restart-8b-single_gpu-r0/measurements/measurements.json' --output '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_C1_S>/c1_comparison.json' < /dev/null
```

对照 Megatron 检测加清理 8.4、启动 72.3、加载 28.45、预热 23、保存 50.86 秒。小于等于 0.1 倍或大于等于 10 倍会写出比较后报错。先查检测边界、未归类残差、容器和组初始化、慢卡、字节、是否重复读及缓存状态。C1 的检测截至 supervisor 收到退出，清理截至 worker 退出，预热只看首步。它跟 M3 的边界不同。先回传异常，不用这些对照值替代实测。

## ② M5 冻结序列和路径

```bash
cd '<NEW_WT>'
df -h /public/home/qianyj1 &&
python3 -uB scripts/run_ckpt_components.py --stage m5 --expected-commit '<SHA40>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' < /dev/null
```

这一步独占创建 NEW_ROOT，下游各命令沿用此根并独占创建分项子目录。四条路径共 114 个事件，原始序列和清单逐字节来自 SOFT 75c136c，无需其他仓库。

## ③ M1 无故障 20 步

`<CACHE14>` 为受信共享导出的 14B 绝对目录，`<CACHE_SHA256>` 为发布方提供的 cache.json 的 64 位小写 SHA-256，和卡数无关。需有 cache.json、samples.json、effective.json 和五个数组，TP8 填充词表 152576，GBS128，至少 20 个完整 batch，学习率调度 18 步。普通 18 步缓存只有 2304 行，不够 2560 行。缺失则停，请回传缓存信息，不循环、拼接、现场重建或改写共享数据。先用相同命令加 `--dry-run` 可离线检查缓存，不调度作业，也不验证原始语料文件。正式运行复核所有源文件。

```bash
df -h /public/home/qianyj1 &&
python3 -uB scripts/run_ckpt_components.py --stage m1 --expected-commit '<SHA40>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' --jobid '<JOB32>' --shared-cache-dir '<CACHE14>' --cache-sha256 '<CACHE_SHA256>' < /dev/null
```

## ④ M2 同步连续保存三次

```bash
df -h /public/home/qianyj1 &&
python3 -uB scripts/run_ckpt_components.py --stage m2 --expected-commit '<SHA40>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' --jobid '<JOB32>' --shared-cache-dir '<CACHE14>' --cache-sha256 '<CACHE_SHA256>' < /dev/null
```

完成第 4、5、6 步时各存一次。第 4、5 步的快照在各自计时结束后，逐一验证归属再移除，不需要同时容纳两份。保留 `m2/checkpoints/iter_0000006`。本基线无异步实现。异常退出时保留现场。

## ⑤ M3(a) 同节点模拟备用节点

```bash
df -h /public/home/qianyj1 &&
python3 -uB scripts/run_ckpt_components.py --stage m3a --expected-commit '<SHA40>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' --jobid '<JOB32>' --shared-cache-dir '<CACHE14>' --cache-sha256 '<CACHE_SHA256>' < /dev/null
```

## ⑥ M3(b) 排除故障所在节点并缩容

```bash
df -h /public/home/qianyj1 &&
python3 -uB scripts/run_ckpt_components.py --stage m3b --expected-commit '<SHA40>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' --jobid '<JOB32>' --shared-cache-dir '<CACHE14>' --cache-sha256 '<CACHE_SHA256>' < /dev/null
```

两次都从 M2 第 6 步预加载，在第 7 步内杀物理 rank 34，再全停、全新启动、重载同一快照并训练第 7–14 步。故障节点上的 CPU 观察进程不申请设备，需允许 `--overlap --gres=none` 和登录节点到该节点 eno1 的 TCP 连接。连通性预检失败即停。模拟故障仅杀进程，不能模拟整机断电。**刚写出的快照和故障前预读都可能让加载偏快，偏差对基线有利。**

## ⑦ M4 缩容后无故障各 20 步

```bash
df -h /public/home/qianyj1 &&
python3 -uB scripts/run_ckpt_components.py --stage m4 --expected-commit '<SHA40>' --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' --jobid '<JOB16>' --shared-cache-dir '<CACHE14>' --cache-sha256 '<CACHE_SHA256>' < /dev/null
```

也可将 m4 分别换成 m4dp4、m4dp2、m4dp1，给每项提供相应规模的独立分配。只启动尚未创建的分项，已存在的目录不会被覆盖。每项独立实测完好节点。M3 的注入没有造成物理坏卡。

## 验收与回传

```bash
df -h /public/home/qianyj1 &&
python3 -B -c 'import subprocess,sys; n=int(subprocess.check_output(["df","-B1","--output=avail","/public/home/qianyj1"]).splitlines()[-1]); print(n,"bytes available"); sys.exit(n<410000000000)' &&
python3 -B scripts/validate_ckpt_components.py --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' --assemble < /dev/null
python3 -B scripts/validate_ckpt_components.py --output-root '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>' < /dev/null
cd '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>'
sha256sum -c ckpt_components.tar.gz.sha256
```

回传 `ckpt_components.tar.gz` 和其 `.sha256`。包内只有 ckpt_components.json、validation.json 和八份分项 measurements/measurements.json。接收端解压后在同版本用不带 `--assemble` 的命令复查，不依赖 GPU、模型分片或共享缓存。C1 另回传两个 measurements.json 及 c1_comparison.json。

出错时记录阶段、作业和 step 编号、失败原因、df 输出。仅附失败 rank 的相关片段，例如下面的文件末 60 行，路径按报错替换。不发送整份原始日志。仅中断自己的前台启动器、子进程或 step，严禁取消共享作业。不要删除 iter_0000002、任何 measurements、其他运行或其他用户的目录。

```bash
tail -n 60 '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>/<STAGE>/launcher.log'
tail -n 60 '/public/home/qianyj1/harry/lxh/e2e_runs/<NEW_ROOT>/<STAGE>/attempts/<ATTEMPT>/ranks/rank_<RANK>.out'
```
