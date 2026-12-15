# ckpt_restart 14B 分量测量 · TP4 × PP8 × DP2/4/8

只测各分量。不运行故障链，不做投影。每个副本 32 卡，8 段各 5 层，每个初始副本 128 个微批、mbs 1、seq 2048、bf16，词表显式锁定 152576。每个 block 全重算，关闭梯度重叠、性能计时器与 torch.compile。使用 [v2 验收口径](CKPT_COMPONENTS_SCHEMA.md)。原 TP8×PP4 的输出一律不混入。

## ① 代码与输入

在 zz-login02 按随版本交付的命令创建独立目录。使用完整历史，优先从 origin 获取 codex/ckpt-restart-v1，仅在获取失败时回退到同一提交的离线 bundle。回退前验证 bundle SHA-256 和 Git 完整性。两种来源都要运行 `python3 -B scripts/verify_ckpt_source.py --commit <SHA40> --sha256 <SOURCE_SHA256>`，检查 HEAD、跟踪引用、工作树、动态端口修复祖先和源码。Git 获取成功但校验失败时停下。

源码摘要按 Git 的 ls-tree -rz 顺序累积各文件的模式、空格、原始相对路径、NUL 和 blob 的 32 字节 SHA-256，再计算整体 SHA-256。发布后提供实际摘要，Windows 的换行转换不影响结果。

在 zz-login02 的 tmux 会话中设置 CK14_SHA 为完整提交，CK14_ROOT 为 e2e_runs 下对应规模的实验目录名。M5 会自动建根目录，已有 M5 直接沿用。分配用 `--jobids 101,202` 或 `--jobid 101` 指定，数字换成本人获准使用的作业。显式参数优先，省略时交接脚本依次读 CK14_JOBS 和 CK14_JOB。不会自动搜索共享账号的作业。

### 跨作业启动

已确认无法启动容器的主机可用 `--exclude-nodes a14r4n15` 排除，也可在当前 tmux 会话内执行 `export CK14_EXCLUDE_NODES=a14r4n15`。多个主机用英文逗号分隔，按 Slurm 完整主机名精确匹配，命令行优先。冒烟和训练都先用 check_idle.py 实测，再从候选中剔除指定主机，即使它返回 TRUE_IDLE 或曾被同规模运行使用。终端打印每个作业命中的名单及可用数，slurm.json 的 plan.excluded_nodes 保留名单。补不齐时在建运行目录前停止。此选项不探测未列出主机的 Docker 状态，故障修复后可用 `unset CK14_EXCLUDE_NODES` 恢复默认选择。

先用 `python3 -uB scripts/ckpt14_handoff.py smoke --jobids 101,202 < /dev/null` 做跨作业冒烟。两个作业各选一台空闲节点，检查 step 身份和 TCP 会合后在同一对节点上启动正式镜像，每节点 8 卡。核对正式运行的 NU 和通信环境，通过动态 TCPStore 初始化 NCCL。每张卡输入全局 rank 加一，16 卡 world 求和应为 136。随后 rank 0 和 8 用各自的原始输入做跨节点子组求和，应为 10。不训练、不读缓存、不写快照。要求空闲 30 GB，预计 3–5 分钟，两作业各至少剩 35 分钟。

终端分别打印两次 all_reduce 的参与 rank 和最大耗时 max_ms。各卡在调用前后同步 GPU，记录单次调用的墙钟时间，含首次调用的延迟，不计建组和校验。e2e_runs/ckpt14-slurm-smoke- 随机后缀目录的 slurm.json 中，gpu.ranks 包含逐卡数值和纳秒耗时，gpu.world 和 gpu.pair 给出成员、求和值和 max_ns。两步数值、16 份记录、容器清理和端口释放全部通过后才打印 Verified cross-job smoke。

每个独立阶段只查询列出的作业，要求 RUNNING 且剩余时间至少为预计耗时加 30 分钟。可用 `--estimate-minutes` 和 `--margin-minutes` 逐项指定。默认估时为冒烟 5、native_tp4 18、native_tp1 30、M1 15、M2 20、M3a 25、M3b 30、M4 的 DP4/2/1 各 12/18/25 分钟。M4 逐档复查。每项对所有合格作业逐节点运行 check_idle.py，仅接收 TRUE_IDLE。优先取列表中第一个能独立满足需求的作业，否则按列表顺序补齐。作业内优先复用同规模 M1 或已完成参考的节点。最终按主机名全局排序，每节点 8 个连续 rank。独立试验间留 15 秒，M3 重启内部不额外等待。

每代每个参与作业启动一个训练 step，共用全局首节点的 TCP 端点。M3 的原有计时进程单独在目标节点所属作业中运行，跨两代保留。启动后核对每台主机上报的作业和 step。异常时只取消本次启动且已核实身份的存活 step，未取得编号的只终止本地 srun。节点脚本按独立标签清理容器。检查 slurm.json 的 status 和 cleanup_issues，清理未确认时先停止并报告。

输入固定使用 e2e_runs 下 soft_samples_14b_s1234_n192000_v1。入口核验同级 _build_r3/ckpt_handoff.json、cache.json、SHA256SUMS、清单内容和原始数据，不生成缓存，不导入 SOFT。以下是固定校验值。

| 文件 | SHA-256 |
|---|---|
| cache.json | 5c28ae97ac8bf63256b82b6b42c1e42cea077f61414d31083e8b523b01e9a064 |
| SHA256SUMS | 58edbe72621edfe326393524939bdda1e2e88db2e330dc6749f0844694822a13 |

每项先显示 df，并打印 minimum_free_bytes（门槛）和 available_bytes（实际空闲）。①、②、原生参考、③、pack-small 和 pack 都要求 30,000,000,000 字节。本轮 14B 临时保留 60,000,000,000 字节。④ M2 启动及第 4、5、6 步写前都要求 266,863,985,664 字节。⑤–⑦ M3a、M3b 只读快照，M4 不读写快照，各分项要求 60,000,000,000 字节。低于门槛即停。前两次保存后仅移除本次已核实归属的快照。不得删除 iter_0000002、measurements 或其他运行目录。

## ②–⑧ 逐项执行

| --world-size | 节点 | DP | GBS | MTTI 秒 | LR 衰减步数 | M3b 恢复卡数 | M4 各档 DP |
|---|---:|---:|---:|---:|---:|---:|---|
| 64 | 8 | 2 | 256 | 2400 | 92 | 32 | 1 |
| 128 | 16 | 4 | 512 | 1200 | 164 | 64 | 2、1 |
| 256 | 32 | 8 | 1024 | 600 | 308 | 128 | 4、2、1 |

使用 `python3 -uB scripts/ckpt14_handoff.py m5 --world-size 64 < /dev/null` 这一格式指定阶段和初始卡数。每个规模设置不同的 CK14_ROOT，M4 也传初始规模。M5 在 CPU 上回放对应的 SOFT v2 序列。正式命令和估时见交付运行单。

1. ② 先为三档运行 m5。原生参考仅在 64 和 128 卡依次执行 native_tp4、native_tp1。每项 20 步，不保存。CK14_NATIVE_ARCHIVE 指向单独交付的 megatron-dcu-5358fc6.tar.gz，SHA-256 为 b0caa3734ff43625ed73facc75ff4185724639031f92c87f660c8eec25b41c5e。入口先验签再解包到本次独立目录。
2. ③ 各规模 m1 无故障 20 步，结果交由用户离线比较。pack-small 随时汇总已完成的 M5、原生参考和 M1，写入 small- 加阶段列表的独立子目录。可在 M2 尚未运行时回传。
3. 使用已核实的 ckpt14-scale-731d83dd-w64、-w128、-w256 三个实验根，严格按 64 → 128 → 256 顺序。每个规模独立完成 ④ m2、⑤ m3a、⑥ m3b、⑦ m4、⑧ pack、cleanup-ckpt，再进入下一规模。M2 第 4、5、6 步同步保存，最后一份留存到清理。两个 M3 都预读同规模第 6 步快照，在第 7 步按 A-11 首事件杀物理 rank 9、17 或 33。近期写入和节点缓存可能使加载偏快，偏差有利于 ckpt。
4. M3a 测原规模重启，原节点模拟备用节点，规模保持 64、128、256 卡，用于后续可持续训练的拼接。M3b 测缩容重启，取完整健康节点恢复至 32、64、128 卡。M5 出现 DP=0 时记录无法继续。M4 每档 8 步统计第 4–8 步。可用 m4dp4、m4dp2、m4dp1 单独运行本规模尚未开始的缩容档。
5. ⑧ 各规模 pack 汇总全部测量。两类包只收 JSON 证据，不读写 checkpoint 文件。
6. 单独调用 cleanup-ckpt。脚本复核完整包 SHA-256、包内各项、测量、提交、M2 路径、索引和写入身份。仅逐个移除 m2/checkpoints/iter_0000006 的索引与 32 个分片，保留空目录并写 m2/checkpoints/cleanup.json。清理前后打印实际空闲字节。下一规模 M2 核对前一规模的清理记录、完整包摘要及空目录。

每次无故障测量和打包均打印 CV。原生参考和 M1 报告 2–20、4–20 步，M4 只有 8 步，报告 2–8、4–8 步。超过 5% 时输出警告并保留原始样本，不拦截运行。

原生参考在实际容器的每个 worker 中隔离 native_src，移除 /workspace/Megatron-LM 的搜索路径并限定两个命名空间，不新增 __init__.py。进入训练前逐项打印 [native-import] 和模块路径，详见 attempts/0/ranks/rank_*.out。

原生参考和 M1 保留空目录或失败目录。确认上一次进程已退出后再次执行同一命令，自动使用同级 native_tp4_retry1、native_tp1_retry1、m1_retry1 等递增目录。已有成功记录时停止。打包、M2 前置检查和 M3 加载基准时只接受每项唯一的测量结果。此重试机制不适用于 M2–M4。

所有节点需要能解析首节点并连接 TCP 端口，观察 step 需要 Slurm --overlap --gres=none 和登录节点到目标节点 eno1 的 TCP 连接。运行期间勿提前查询未来的索引、分片或完成标记。出错时保留现场，只停自己的子进程或 step，不取消共享作业。回传阶段、作业号、step、df 输出、launcher.log、controller.log 和有关 rank 的短片段。

⑧ 从原始分项重建、复核并校验压缩包。回传 ckpt_components.tar.gz 和 ckpt_components.tar.gz.sha256，内含 ckpt_components.json、validation.json 及各阶段的 measurements/measurements.json。接收端用同版本 `scripts/validate_ckpt_components.py --output-root` 加解压目录复核，不依赖训练缓存或设备。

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
