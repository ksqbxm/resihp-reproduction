"""Pair immutable ckpt_restart runs and report local estimates, optionally checking pinned SOFT."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from resihp.ckpt_projection import differences, preview, project
from resihp.eval_contract import ROOT, SOFT_COMMIT


def measurement(path, world, case):
    data = path.read_bytes()
    m = json.loads(data)
    spec = json.loads((ROOT / f"{world}g/{case}.json").read_text(encoding="utf-8"))
    fault = case == "single_gpu"
    identity = ("schema_version", "mode", "model_name", "world_size", "repeat_id", "case_id",
                "contract", "workload_id", "initial_layer_ranges", "checkpoint_interval")
    if (any(m.get(k) != spec[k] for k in identity) or m["status"] != "ok"
            or m["method"] != "ckpt_restart" or m["producer"] != "resihp" or m["runtime"] != "resihp"
            or m["dirty"] or m["soft_commit"] != SOFT_COMMIT or not re.fullmatch("[a-f0-9]{40}", m["resihp_commit"])
            or m["parallel_identity"] != dict(tp=4, pp=4, dp=world // 16, recompute=False)
            or not m["evidence_identity"] or m["progress_highwater"] != spec["train_iters"]
            or m["fault_steps"] != ([3] if fault else [])
            or len(m["recoveries"]) != int(fault) or len(m["ports"]) != 1 + int(fault)
            or not all(0 < p <= 65535 for p in m["ports"])
            or [e["port"] for e in m["endpoints"]] != m["ports"]):
        raise ValueError(f"unverified measurement or changed workload in {path}")
    steps, stages = m["steps"], m["stages"]
    if ([s["iteration"] for s in steps] != list(range(1, spec["train_iters"] + 1))
            or any(not s["batch_verified"] or not s["gbs_consistent"] or not math.isfinite(s["loss"]) for s in steps)
            or [s["iteration"] for s in steps if s["checkpoint_saved"]] != ([2] if fault else [])
            or m["checkpoint_save_count"] != int(fault)
            or [s["window_iterations"] for s in stages] != spec["contract"]["steady_window"]
            or not math.isclose(stages[-1]["t_s"], mean(steps[i-1]["compute_s"] for i in stages[-1]["window_iterations"]))):
        raise ValueError(f"inconsistent step, save or window evidence in {path}")
    if fault:
        rec, = m["recoveries"]
        cost = stages[0]["save_s"]
        if (stages[0]["t_s"] is not None or stages[1]["save_s"] is not None
                or rec["failed_ranks"] != [13] or rec["iteration"] != 2
                or len(set(rec["active_ranks"])) != world // 2 or 13 in rec["active_ranks"]
                or rec["recovery_credit_steps"] != 1 or rec["rollback_steps"] != 0
                or rec["post_t_s"] != stages[-1]["t_s"] or not cost or cost <= 0
                or m["checkpoint_save_total_s"] != cost or steps[1]["save_s"] != cost):
            raise ValueError(f"invalid restart or checkpoint evidence in {path}")
        for op, duration, count in (("save", cost, world), ("load", rec["load_s"], world // 2)):
            io = m["checkpoint_io"][op]
            if (duration <= 0 or io["duration_s"] != duration or len(io["ranks"]) != count
                    or not 0 < io["tensor_bytes"] <= io["bytes"] or len({r["rank"] for r in io["ranks"]}) != count
                    or max(r["duration_s"] for r in io["ranks"]) != duration
                    or sum(r["bytes"] for r in io["ranks"]) != io["bytes"]
                    or sum(r["tensor_bytes"] for r in io["ranks"]) != io["tensor_bytes"]
                    or not math.isclose(io["bytes_per_s"], io["bytes"] / duration)):
                raise ValueError(f"inconsistent {op} costs in {path}")
    elif stages[0]["save_s"] is not None or m["checkpoint_save_total_s"] != 0:
        raise ValueError(f"unexpected no_fault save in {path}")
    return m, dict(source_run=m.get("source_run", str(path.parents[1])), file=str(path.resolve()),
                   sha256=hashlib.sha256(data).hexdigest(), config_id=m["config_id"])


def pairs(roots):
    runs = {}
    for root in roots:
        for world in (32, 64):
            for case in ("no_fault", "single_gpu"):
                path = root / f"{world}g/ckpt_restart-8b-{case}-r0/measurements/measurements.json"
                if not path.is_file():
                    continue
                if (world, case) in runs:
                    raise ValueError(f"duplicate measurement for {world}g {case}")
                runs[world, case] = measurement(path, world, case)
    if not runs:
        raise ValueError("no ckpt_restart measurements")
    if len({(m["resihp_commit"], bool(m["launch_status"].get("synthetic"))) for m, _ in runs.values()}) != 1:
        raise ValueError("mixed revisions or synthetic and cluster data")
    for world in sorted({w for w, _ in runs}):
        if any((world, case) not in runs for case in ("no_fault", "single_gpu")):
            raise ValueError(f"missing matching {world}g no_fault or single_gpu")
        base, base_source = runs[world, "no_fault"]
        fault, fault_source = runs[world, "single_gpu"]
        if base["evidence_identity"] != fault["evidence_identity"]:
            raise ValueError("different model, sample or runtime evidence")
        cost = fault["stages"][0]["save_s"]
        t0 = base["stages"][0]["t_s"]
        if not all(math.isfinite(v) and v > 0 for v in (t0, cost, fault["stages"][1]["t_s"])):
            raise ValueError("invalid measured step or checkpoint cost")
        header = dict(no_fault=base_source, single_gpu=fault_source, resihp_commit=base["resihp_commit"],
                      soft_commit=SOFT_COMMIT, synthetic=bool(base["launch_status"].get("synthetic")),
                      calculation="t0 = no_fault steps 3–5, C = single_gpu step 2 max-rank save_s. "
                                  "Projection inputs only. Do not import as raw observations.")
        # Keep the originals (including the no-save no_fault record) immutable.
        ref = dict(base, stages=[dict(base["stages"][0], save_s=cost)])
        single = dict(fault, stages=[dict(fault["stages"][0], t_s=t0), dict(fault["stages"][1], save_s=cost)])
        yield world, header, ref, single


def section(header, ref, single, rows, diff, checked):
    world = ref["world_size"]
    rec, = single["recoveries"]
    t0 = ref["stages"][0]["t_s"]
    io = single["checkpoint_io"]
    lines = [f"## {world} 卡", ""]
    for key in ("no_fault", "single_gpu"):
        source = header[key]
        lines.append(f"- {key} `{source['source_run']}`，测量文件 SHA-256 `{source['sha256']}`")
    lines += ["", "### 实测", "",
              f"只保留完整 TP4×PP4 副本且 DP 整除全局 batch，{world}→{world//2} 卡，DP {world//16}→{world//32}。"
              "第 2 步在单故障运行中保存一次，随即注入故障，实测回滚 0 步不具代表性。无故障运行不写盘。",
              f"梯度同步为 {single['gradient_sync']['method']}，与反向重叠为 {single['gradient_sync']['overlap_backward']}。"
              "各代 endpoint.json 和 released.json 均已通过导出校验。", "",
              "| TCPStore | 地址 | 端口 | 控制器 PID |", "|---|---|---:|---:|"]
    for name, endpoint in zip(("无故障", "单故障初始", "单故障重启"), ref["endpoints"] + single["endpoints"]):
        lines.append(f"| {name} | {endpoint['host']} | {endpoint['port']} | {endpoint['pid']} |")
    lines += ["",
              "| 指标 | 秒 |", "|---|---:|", f"| 无故障 t0 | {t0:.6f} |",
              f"| 无故障初启 | {ref['lifecycle']['init_s']:.6f} |",
              f"| 无故障最终收尾 | {ref['lifecycle']['teardown_s']:.6f} |",
              f"| single_gpu 保存 C | {io['save']['duration_s']:.6f} |"]
    if world == 32:
        lines.append(f"| 检测器开销估计，历史 2.839 − t0，含非配对波动 | {2.839-t0:+.6f} |")
    for key in ("detection_s", "teardown_s", "restart_init_s", "process_container_s", "comm_init_s",
                "model_optimizer_s", "load_s", "recovery_step_s", "warmup_s", "first_ordinary_step_s",
                "post_t_s", "wall_s", "net_s", "unattributed_s", "overlap_s"):
        lines.append(f"| {key} | {rec[key]:.6f} |")
    lines += ["", f"恢复峰值显存 {rec['recovery_peak_bytes']/2**30:.3f} GiB。"
              "故障收尾与无故障最终收尾分别计量。净开销抵扣一个故障后稳态步。", "",
              "| 步 | 无故障 loss | 重启 loss | 重启 − 无故障 |", "|---:|---:|---:|---:|"]
    for i in (3, 4, 5):
        a, b = ref["steps"][i-1]["loss"], single["steps"][i-1]["loss"]
        lines.append(f"| {i} | {a:.9g} | {b:.9g} | {b-a:+.9g} |")
    logical = io["save"]["tensor_bytes"]
    lines += ["", f"单份逻辑张量 {logical} 字节（{logical / 2**30:.4f} GiB），"
              f"各卡累计读取张量为其 {io['load']['tensor_bytes']/logical:.4f} 倍。"
              "有效带宽按累计文件字节（含索引和重复读取）除以跨卡最大耗时计算，逻辑带宽只计一份张量。"
              "这些数据来自应用层，存储设备实际读写量还受缓存影响。", "",
              "| 操作 | 张量累计字节 | 文件总字节 | min s | P50 s | P95 s | max s | 最慢物理 rank | 有效 GB/s | 有效 GiB/s | 逻辑 GiB/s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for op in ("save", "load"):
        x = io[op]
        lines.append(f"| {op} | {x['tensor_bytes']} | {x['bytes']} | {x['min_s']:.5f} | "
                     f"{x['p50_s']:.5f} | {x['p95_s']:.5f} | "
                     f"{x['max_s']:.5f} | {x['slowest_rank']} | {x['bytes_per_s']/1e9:.4f} | "
                     f"{x['bytes_per_s']/2**30:.4f} | {logical/x['duration_s']/2**30:.4f} |")
    if world == 32:
        lines += ["", f"对 Megatron 32 卡参考，保存减 50.86 s 为 {io['save']['duration_s']-50.86:+.4f} s，"
                  f"加载减 28.45 s 为 {rec['load_s']-28.45:+.4f} s。"
                  "缺少对方逐卡耗时、实际字节和同条件带宽证据，无法单独归因。"]
    lines += ["", "<details><summary>逐卡 I/O 分布</summary>", "",
              "| 操作 | 物理 rank | 逻辑 rank | 节点 | 字节 | 秒 |", "|---|---:|---:|---|---:|---:|"]
    for op in ("save", "load"):
        for r in io[op]["ranks"]:
            lines.append(f"| {op} | {r['rank']} | {r['logical_rank']} | {r['node']} | "
                         f"{r['bytes']} | {r['duration_s']:.7f} |")
    lines += ["", "</details>"]
    lines += ["", "### 基于实测成本的推演", "",
              "| D s | Δ s | 方案 | p | 保存 s/步 | 保存占比 | 期望回滚 s | 故障后样本/s | 初启占比 | 收尾占比 | ETTR |",
              "|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['reference_interval_s']} | {r['interval_s']} | {r['variant']} | "
                     f"{r['projection_checkpoint_interval']:.6f} | {r['save_per_step_s']:.6f} | "
                     f"{r['save_time_fraction']:.5%} | {r['projected_rollback_s']:.5f} | "
                     f"{r['ordinary_samples_per_s']:.5f} | {r['init_fraction']:.5%} | "
                     f"{r['teardown_fraction']:.5%} | {r['ettr']:.7%} |")
    compare = "原版 SOFT 预览" if checked else "本仓未取整复算"
    lines += ["", f"### Restart-p 减{compare}", "",
              "完整逐项差值另存 JSON。ETTR 差值按百分点列出。", "",
              "| D s | p 差值 | 保存 s/步差值 | 回滚 s 差值 | 完整步差值 | 样本/s 差值 | ETTR 差值 | 原因 |",
              "|---:|---:|---:|---:|---:|---:|---:|---|"]
    for d in diff:
        q = d["main_minus_comparison"]
        lines.append(f"| {d['reference_interval_s']} | {q['projection_checkpoint_interval']:+.7f} | "
                     f"{q['save_per_step_s']:+.9f} | {q['projected_rollback_s']:+.6f} | {q['committed_steps']:+} | "
                     f"{q['samples_per_s']:+.7f} | {100*q['ettr']:+.8f} | {'。'.join(d['reasons'])} |")
    lines += ["", "### 附录 · 排除无故障初启和最终收尾", "",
              "| D s | 方案 | 窗口 ETTR | 窗口减主口径，百分点 |", "|---:|---|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['reference_interval_s']} | {r['variant']} | "
                     f"{r['window_ettr']:.7%} | {r['window_minus_main_pp']:+.7f} |")
    return lines + [""]


METHOD = ("基于实测成本的推演。D 为 256 卡参考间隔，Δ=D×256/N。Restart-p 取整 sqrt(2CΔ)/t0，最少 1 步。"
          "SOFT-unrounded 为本仓未取整复算。保存耗时按 C/p 摊销，保存占比为 C/(p×故障后步时+C)，回滚 p/2 个故障后稳态步。"
          "主口径采用 atomic_projection，ETTR=完整提交步数×t0/(Δ+无故障初启+最终收尾)。"
          "附录仅以 Δ 为分母。Per-iteration 每步免费保存、无回滚，仅计检测、故障收尾、重启、加载和恢复首步。"
          "Replacement 沿用取整 p，按满卡 t0 重算恢复首步的稳态部分、后续步和回滚，忽略调度。"
          "Fixed-50/100 采用固定间隔。后三类仅由本仓推演，固定版本 SOFT 没有相应口径。")


def report(roots, dest, soft_repo=None):
    if soft_repo and dest.resolve().is_relative_to(soft_repo.resolve()):
        raise ValueError("report must be outside the SOFT checkout")
    paired = list(pairs(roots))
    dest.mkdir(parents=True)
    metadata = paired[0][1]
    lines = ["# ckpt_restart · 实测与推演", "",
             f"ResiHP `{metadata['resihp_commit']}`，SOFT 合同 `{SOFT_COMMIT}`。", "",
             ("已运行固定版本 SOFT 预览，仅供交叉验证。原版 GPU 小时等附加字段按 256 卡计算，"
              "不可用于本轮 32/64 卡比较。") if soft_repo else "未运行固定版本 SOFT 预览。",
             "论文主表由 SOFT 届时统一导入四个系统的原始 v4 测量生成。", "", METHOD, ""]
    if metadata["synthetic"]:
        lines.insert(2, "**仅含合成事件，不可用于集群结论。**\n")
    for world, header, ref, single in paired:
        folder = dest / f"{world}g"
        folder.mkdir()
        rows = list(project(ref, single))
        original = preview(soft_repo, ref, single) if soft_repo else None
        diff = list(differences(rows, original))
        lines.extend(section(header, ref, single, rows, diff, original is not None))

        def save(name, data, calculation):
            provenance = dict(header, calculation=header["calculation"] + " " + calculation)
            with (folder / name).open("x", encoding="utf-8") as stream:
                json.dump(dict(provenance=provenance, **data), stream, ensure_ascii=False, indent=2, allow_nan=False)

        save("paired_reference.json", ref, "C from paired single_gpu only.")
        save("paired_single.json", single, "Pre-fault t_s from no_fault, post-fault save_s from step 2.")
        save("projections.json", dict(rows=rows), METHOD)
        if original is not None:
            save("soft_preview.json", dict(rows=original),
                 "Pinned SOFT simulate + timed_projection. Preview only. Ignore auxiliary GPU accounting "
                 "that assumes 256 initial GPUs.")
        target = "pinned SOFT preview" if original is not None else "local unrounded"
        save("preview_diff.json" if original is not None else "local_diff.json",
             dict(rows=diff), "Rounded and unrounded values minus " + target)
    path = dest / "report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", action="append", required=True, type=Path)
    parser.add_argument("--report-dir", required=True, type=Path)
    parser.add_argument("--soft-repo", type=Path, help="Optional read-only Git repository for the pinned SOFT preview")
    args = parser.parse_args()
    print(report(args.output_root, args.report_dir, args.soft_repo))
