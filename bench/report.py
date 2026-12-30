"""报告层（L5）：CSV + JSON + Markdown（7 段式，沿用 shmem 报告模板结构）。"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from .analyze import aggregate, detect_knee, group_key
from .collect import Manifest

CSV_FIELDS = [
    "path", "engine", "op", "dtype", "ranks", "topology", "qp_count",
    "timing_scope", "variant", "size_bytes", "latency_unit", "rounds",
    "latency_min_us", "latency_median_us", "latency_p95_us", "latency_p99_us",
    "latency_inlier_mean_us", "inlier_excluded", "inlier_reason",
    "payload_bytes", "algo_bandwidth_GBps", "bus_factor", "bus_bandwidth_GBps",
    "peak_bandwidth_GBps", "peak_source", "bandwidth_utilization_pct", "ops_per_s",
    "bus_factor_source",
    "clock_source", "correctness",
]


def _curve_key(row: dict) -> tuple:
    return (
        row["path"], row["op"], row["dtype"], row["ranks"],
        row["qp_count"], row["timing_scope"], row["variant"],
    )


def write_report(run_dir: Path, manifest: Manifest, records: list[dict]) -> dict:
    run_dir = Path(run_dir)
    outer_warmup = int(manifest.policies.get("outer_warmup_rounds", 0))
    rows = aggregate(records, outer_warmup_rounds=outer_warmup)

    csv_path = run_dir / "report.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k) for k in CSV_FIELDS})

    curves: dict[tuple, list[dict]] = defaultdict(list)
    for row in rows:
        curves[_curve_key(row)].append(row)

    curve_summaries = []
    for key, points in sorted(curves.items()):
        knee = detect_knee(points)
        curve_summaries.append({
            "path": key[0], "op": key[1], "dtype": key[2], "ranks": key[3],
            "qp_count": key[4], "timing_scope": key[5], "variant": key[6],
            "points": len(points),
            "size_min_bytes": min(p["size_bytes"] for p in points),
            "size_max_bytes": max(p["size_bytes"] for p in points),
            **knee,
        })

    is_mock = any(r.get("clock_source") == "mock_synthetic" for r in records)
    summary = {
        "run_id": manifest.run_id,
        "created_at": manifest.created_at,
        "records": len(records),
        "rows": len(rows),
        "mock_data": is_mock,
        "provenance": manifest.provenance,
        "policies": manifest.policies,
        "skipped_cases": manifest.case_status,
        "curves": curve_summaries,
        "notes": manifest.notes,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    (run_dir / "report.md").write_text(_markdown(manifest, rows, curve_summaries, is_mock), encoding="utf-8")
    return summary


def _markdown(manifest: Manifest, rows, curve_summaries, is_mock: bool) -> str:
    lines: list[str] = []
    add = lines.append
    add(f"# 性能报告：{manifest.run_id}")
    add("")
    if is_mock:
        add("> **警告：本 run 含 mock 合成数据（clock_source=mock_synthetic），不是性能结论。**")
        add("")
    add("## 1. 环境与 provenance")
    add("")
    prov = manifest.provenance
    add(f"- 时间：{prov.get('created_at')}")
    add(f"- 主机：{prov.get('hostname')} / {prov.get('platform')}")
    add(f"- Python：{prov.get('python')}")
    for name, info in (prov.get("repos") or {}).items():
        add(f"- 仓库 `{name}`：{info.get('path')} @ `{info.get('head')}`")
    add("")
    add("## 2. 口径与策略")
    add("")
    for key, value in manifest.policies.items():
        add(f"- `{key}`：{value}")
    add("- 计时口径定义见 `bench/timing.py`；带宽用内点均值时延，分位用 nearest-rank。")
    add("")
    add("## 3. 规模曲线")
    add("")
    add("| path | op | dtype | ranks | qp | 口径 | 变体 | 点数 | 规模范围 | 时延拐点 | 饱和点 |")
    add("| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for c in curve_summaries:
        add(
            f"| {c['path']} | {c['op']} | {c['dtype']} | {c['ranks']} | {c['qp_count']} "
            f"| {c['timing_scope']} | {c['variant']} | {c['points']} "
            f"| {c['size_min_bytes']}~{c['size_max_bytes']} "
            f"| {c.get('latency_knee_bytes')} | {c.get('saturation_bytes')} |"
        )
    add("")
    add("拐点/饱和点为启发式定义（见 `bench/analyze.py`），需人工确认。")
    add("")
    add("## 4. 启动开销")
    add("")
    e2e = [r for r in rows if r["timing_scope"] == "e2e_process"]
    if e2e:
        add("| size | rounds | 进程墙钟均值(us) | 说明 |")
        add("| --- | --- | --- | --- |")
        for r in sorted(e2e, key=lambda x: x["size_bytes"]):
            add(f"| {r['size_bytes']} | {r['rounds']} | {r['latency_inlier_mean_us']:.1f} | 含 init/建链/warmup/全部数据点 |")
        add("")
        add("启动开销拆分（init/launch/handshake/notify/quiet）**P0 未实现**；"
            "可用 `bench/startup.py` 的两点外推做一阶估计。")
    else:
        add("本 run 无 e2e_process 记录。")
    add("")
    segments = [r for r in rows if r["timing_scope"] == "startup_segment"]
    if segments:
        add("### 启动/框架开销分段（上游 profiling）")
        add("")
        add("| op | dtype | size | 变体 | 时延(us) |")
        add("| --- | --- | --- | --- | --- |")
        for r in sorted(segments, key=lambda x: (x["op"], x["size_bytes"], x["variant"])):
            add(f"| {r['op']} | {r['dtype']} | {r['size_bytes']} | {r['variant']} "
                f"| {r['latency_inlier_mean_us']:.3f} |")
        add("")
        add("分段口径：api头开销 / api展开耗时 / api尾开销 / api kernel耗时；非端到端时延。")
    add("")
    add("## 5. 能力边界与跳过项")
    add("")
    skipped = {k: v for k, v in manifest.case_status.items() if str(v).startswith("skipped:")}
    if skipped:
        add("| case | 原因 |")
        add("| --- | --- |")
        for cid, reason in sorted(skipped.items()):
            add(f"| {cid} | {reason} |")
    else:
        add("无跳过项。")
    add("")
    add("## 6. 通算融合收益")
    add("")
    add("P0 未覆盖（需双 frame：`full_op` vs `comm_only`）。")
    add("")
    add("## 7. 结论与未验证项")
    add("")
    for note in manifest.notes:
        add(f"- {note}")
    add("- 上游 perftest 的 inner warmup 固定 100 次（`shmem/examples/utils/perftest_common_types.h:15`），"
        "不可配置；本 run 的 `inner_loop_count` 见配置。")
    add("- 设备时钟频率由上游换算，本层未采集（`clock_frequency_known=false`）；"
        "正式实验需补 `cycles_per_us`（见 02 §3）。")
    add("- 本适配器尚未在 Ascend 950 + CANN 9.1.0 上实测（【待上板验证】）。")
    add("")
    return "\n".join(lines) + "\n"