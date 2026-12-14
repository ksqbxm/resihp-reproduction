# ckpt_restart 14B 分量测量 · TP4 × PP8 × DP8

只测各分量。不运行故障链，不做投影。每个副本 32 卡，8 段各 5 层，GBS1024、mbs 1、seq 2048、bf16，词表显式锁定 152576。每个 block 全重算，关闭梯度重叠、性能计时器与 torch.compile。使用 [v2 验收口径](CKPT_COMPONENTS_SCHEMA.md)。原 TP8×PP4 的输出一律不混入。

## ① 代码与输入

在 zz-login02 按随版本交付的命令创建独立目录。使用完整历史，优先从 origin 获取 codex/ckpt-restart-v1，仅在获取失败时回退到同一提交的离线 bundle。回退前验证 bundle SHA-256 和 Git 完整性。两种来源都要运行 `python3 -B scripts/verify_ckpt_source.py --commit <SHA40> --sha256 <SOURCE_SHA256>`，检查 HEAD、跟踪引用、工作树、动态端口修复祖先和源码。Git 获取成功但校验失败时停下。

源码摘要按 Git 的 ls-tree -rz 顺序累积各文件的模式、空格、原始相对路径、NUL 和 blob 的 32 字节 SHA-256，再计算整体 SHA-256。发布后提供实际摘要，Windows 的换行转换不影响结果。若 ResiHP 恢复分支超出 0c9dd09ef8b1bfd4a037c106431e47a7fff1bc2f，先核对共用底座改动。

交付命令会导出 CK14_SHA 为完整提交，CK14_ROOT 为 /public/home/qianyj1/harry/lxh/e2e_runs 下全新目录名，CK14_JOB 为已授权的 RUNNING 数字作业号。M5 自动建根目录，不要预建或复用。训练时每项用 check_idle.py 复测，独立试验间留 15 秒，M3 重启内部不额外等待。

输入固定使用 e2e_runs 下 soft_samples_14b_s1234_n192000_v1。入口核验同级 _build_r3/ckpt_handoff.json、cache.json、SHA256SUMS、清单内容和原始数据，不生成缓存，不导入 SOFT。以下是固定校验值。

| 文件 | SHA-256 |
|---|---|
| cache.json | 5c28ae97ac8bf63256b82b6b42c1e42cea077f61414d31083e8b523b01e9a064 |
| SHA256SUMS | 58edbe72621edfe326393524939bdda1e2e88db2e330dc6749f0844694822a13 |

每项先显示 df，并打印 minimum_free_bytes（门槛）和 available_bytes（实际空闲）。①–③ 维持 410,000,000,000 字节。④ M2 启动及第 4、5、6 步写入前各需 406,863,985,664 字节，包含一份快照预算和 200,000,000,000 字节预留。前两份在本次保存完成并核实归属后即移除，下一次写入前重新检查。M2 结束时回显三次写前实测。⑤–⑧ 的 M3a、M3b、M4 各分项及打包只需 200,000,000,000 字节。等于门槛即可通过，低于门槛时停止。不得删除 iter_0000002、measurements 或其他运行目录。

## ②–⑧ 逐项执行

| 顺序 | 分配与实际训练 | 估计分钟 | 输出相对实验根 |
|---|---|---:|---|
| ② M5 | 登录节点 CPU | 1 | m5 |
| ③ M1 | 32 节点，20 步 | 7–15 | m1 |
| ④ M2 | 32 节点，6 步 | 10–20 | m2 |
| ⑤ M3a | 32→32 节点，恢复 8 步 | 10–25 | m3a |
| ⑥ M3b | 32→16 节点，恢复 8 步 | 12–30 | m3b |
| ⑦ M4 | 至少 16 节点，依次用 16、8、4 节点，各 8 步 | 30–50 | m4dp4、m4dp2、m4dp1 |
| ⑧ 打包 | 登录节点 CPU | 1–3 | 实验根 |

估计未含排队、验签、并发存储争用。按顺序逐条执行，上一条出错时先停下。各运行目录仅新建一次。

```bash
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m5 < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m1 < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m2 < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m3a < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m3b < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py m4 < /dev/null
df -h /public/home/qianyj1 && python3 -uB scripts/ckpt14_handoff.py pack < /dev/null
```

M1 没有新 SOFT 参考时报告 REFERENCE_PENDING，可继续运行。拿到同一合同的第 2–20 步中位数后，设置 CK14_SOFT_T0_S 让后续阶段都检查，或单独调用 `check-m1 --soft-t0-s` 加秒数。只读复核已完成的 M1，不需要训练或加载大数组。相对差值绝对值大于 5% 时停下报告。显存仅报告。没有独立的反向结束和 AdamW 开始时间戳，不估算梯度同步暴露时间。

M2 第 4、5、6 步各同步保存，前两份只在核实本次创建的文件和目录身份后轮换。两个 M3 变体都使用第 6 步快照并预读。刚写入及节点缓存可能使加载偏快，偏差有利于 ckpt。第 7 步 A-11 首事件仅杀物理 rank 34。M3a 用原节点模拟换机，M3b 排除物理节点 4。M4 可分别用 m4dp4、m4dp2、m4dp1 独立执行，已完成的分项不覆盖。

所有节点需要能解析首节点并连接 TCP 端口，观察 step 需要 Slurm --overlap --gres=none 和登录节点到目标节点 eno1 的 TCP 连接。运行期间勿提前查询未来的索引、分片或完成标记。出错时保留现场，只停自己的子进程或 step，不取消共享作业。回传阶段、作业号、step、df 输出、launcher.log、controller.log 和有关 rank 的短片段。

⑧ 从原始分项重建、复核并校验压缩包。回传 ckpt_components.tar.gz 和 ckpt_components.tar.gz.sha256，内含 ckpt_components.json、validation.json 及八份 measurements/measurements.json。接收端用同版本 `scripts/validate_ckpt_components.py --output-root` 加解压目录复核，不依赖训练缓存或设备。

## 附录 · 独立的 8B C1 量级对照

以下为历史单独对照，不属于上述 14B 流程。NEW_WT 是已验签的新版工作目录，C1_WT 和两个 NEW_C1 目录均独立新建。使用本人授权的 8 节点分配，原入口从中选择 4 节点。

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
