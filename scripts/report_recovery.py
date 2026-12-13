"""Print a Markdown handoff from the four verified runs without changing their files."""

import argparse
import hashlib
import json
from pathlib import Path


# Only these two unchanged measurements from 8a7397d have been reviewed for
# reuse alongside a later 64-card run. Keep the original recorded revisions.
ACCEPTED_32 = {
    "no_fault": "ddb2c6c2dc9801f35213c2650fbf204af246751655a9def3fc987b673010c2a3",
    "single_gpu": "791f56db2507ede539b30bb1f27261fe3add8ca5a0a77c8fa4c8e97ab1acb2e7",
}


def measurement(root, world, case):
    return root / f"{world}g/resihp-8b-{case}-r0/measurements/measurements.json"


def load(root, world, case):
    path = measurement(root, world, case)
    result = json.loads(path.read_text(encoding="utf-8"))
    window = [3, 4, 5] if case == "no_fault" else [5, 6, 7]
    if (result["status"] != "ok" or result["world_size"] != world or result["case_id"] != case
            or result["method"] != "resihp" or result["model_name"] != "8b"
            or result["stages"][-1]["window_iterations"] != window
            or result["checkpoint_save_count"] != 0 or result["checkpoint_save_total_s"] != 0):
        raise ValueError(f"unverified run, changed window or unexpected checkpoint in {path}")
    if case == "single_gpu":
        rec, = result["recoveries"]
        if (rec["checkpoint_fields_read"] or not rec["peer_fields"]
                or rec["recovery_credit_steps"] != 1 or rec["failed_ranks"] != [13]):
            raise ValueError(f"invalid recovery evidence in {path}")
    return result


def report(root):
    base, base64 = [load(root, world, "no_fault") for world in (32, 64)]
    faults = [load(root, world, "single_gpu") for world in (32, 64)]
    runs = [base, base64, *faults]
    synthetic = [bool(r["launch_status"].get("synthetic")) for r in runs]
    if any(synthetic) and not all(synthetic):
        raise ValueError("mixed synthetic and cluster records")
    if any(r["dirty"] for r in runs) and not all(synthetic):
        raise ValueError("dirty cluster checkout")
    if len({r["soft_commit"] for r in runs}) != 1 or any(
        normal["resihp_commit"] != fault["resihp_commit"]
        for normal, fault in zip((base, base64), faults)
    ):
        raise ValueError("mixed revisions")
    if base["resihp_commit"] != base64["resihp_commit"] and not all(
        hashlib.sha256(measurement(root, 32, case).read_bytes()).hexdigest() == expected
        for case, expected in ACCEPTED_32.items()
    ):
        raise ValueError("mixed revisions")
    if all(synthetic):
        print("**合成事件，仅用于测试，不能作为集群结果。**\n")
    print(f"ResiHP 32 卡 `{base['resihp_commit']}`，64 卡 `{base64['resihp_commit']}`，"
          f"SOFT 合同 `{base['soft_commit']}`。")
    print("\n各项耗时以秒计。四项实验写 checkpoint 均为 0 次，两项单卡恢复读 checkpoint 均为 0 次。")
    normal, normal64 = base["stages"][0], base64["stages"][0]
    first, second = [r["recoveries"][0] for r in faults]
    print("\n| 指标 | ResiHP 32 卡 | ResiHP 64 卡 | Megatron ckpt 32 卡（不同运行时） |")
    print("|---|---:|---:|---:|")
    for label, key in (("无故障提交", "commit_interval_s"), ("纯计算", "compute_only_s"),
                       ("无故障稳态", "t_s"), ("提交 / 计算", "commit_over_compute")):
        print(f"| {label} | {normal[key]:.4f} | {normal64[key]:.4f} | {'2.10' if key == 't_s' else '—'} |")
    for key, historical in (
        ("return_wall_s", "111.71（重启恢复墙钟）"), ("wall_s", "—"), ("net_s", "—"),
        ("detection_s", "—"), ("decision_s", "—"), ("comm_abort_s", "—"), ("comm_init_s", "—"),
        ("comm_rebuild_s", "—"), ("state_transfer_s", "28.45（加载）"), ("recovery_step_s", "—"),
        ("unattributed_s", "—"), ("first_ordinary_step_s", "—"), ("post_t_s", "3.72（16 卡）"),
    ):
        print(f"| {key} | {first[key]:.4f} | {second[key]:.4f} | {historical} |")
    print(f"| 恢复峰值 GiB | {first['recovery_peak_bytes']/2**30:.3f} | "
          f"{second['recovery_peak_bytes']/2**30:.3f} | — |")
    print("\nMegatron T2/T3 为过渡实测，其中重启初始化 72.30 s。恢复终点、加载方式和存活规模不同，"
          "同运行时 ckpt 完成后替换。wall_s 计至首个有效提交，抵扣 1 个故障后稳态步得到 net_s。")
    print("\n| 卡数 | 副本 | microbatch 前→后 | 迁入 | 迁出 | TP | 层区间 |")
    print("|---:|---:|---|---:|---:|---|---|")
    for run in faults:
        rec = run["recoveries"][0]
        for row in rec["replicas"]:
            tp = "/".join(map(str, row["tp_degrees"]))
            ranges = " ".join(f"[{lo},{hi})" for lo, hi in row["layer_ranges"])
            print(f"| {run['world_size']} | {row['replica_id']} | {row['before_count']}→{row['after_count']} "
                  f"| {row['moved_in']} | {row['moved_out']} | {tp} | {ranges} |")
    print("\n下列有符号差值为实测减参考值，正数表示用时更长。")
    print(f"32 卡返回对 15 s 为 {first['return_wall_s']-15:+.3f} s，"
          f"迁移对 2 s 为 {first['state_transfer_s']-2:+.3f} s，"
          f"无故障提交比对 1.02 为 {normal['commit_over_compute']-1.02:+.4f}。")
    for run in faults:
        rec = run["recoveries"][0]
        print(f"\n{run['world_size']} 卡中，跨副本迁移 {rec['moved_microbatches']} 个 microbatch。"
              f"重建相对论文 2 s 上界为 {rec['comm_rebuild_s']-2:+.3f} s，"
              f"迁移相对论文 7B 约 4 s 为 {rec['state_transfer_s']-4:+.3f} s。")
    detector = base["membership"]
    print("\n这里重建含旧组销毁与全组预热，迁移含新分片分配和 Adam 状态搬运，论文模型与迁移量不同。"
          f"默认无独立心跳，agent 和控制器轮询间隔分别为 {detector['agent_poll_s']*1000:g}、"
          f"{detector['controller_poll_s']*1000:g} ms，确认进程退出 {detector['exit_confirmations']} 次。"
          "DP 梯度在反向后阻塞归约。提交间隔还包括成员同步和样本证据核对，"
          "本矩阵无法单独测得论文报告的 1.2–1.5% 检测器开销。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    report(parser.parse_args().output_root)
