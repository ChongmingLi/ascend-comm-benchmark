"""UDMA perftest 远程扫描结果摄取。

输入（由 remote/run_udma_sweep.sh 产出）：
- <run_dir>/sweep_manifest.json：每个 case 的 csv 文件名与参数（含 wall_us）
- <run_dir>/output/udma_*.csv：上游 perftest CSV（表头见 adapters/udma_perftest.py）

输出：本项目 records.jsonl / manifest.json / audit.json / report.*
（复用 adapters.udma_perftest.parse_udma_csv，保证与本地适配器同一解析逻辑）
"""

from __future__ import annotations

import json
from pathlib import Path

from .adapters.udma_perftest import UPSTREAM_WARMUP_ITERS, parse_udma_csv
from .audit import audit_records, audit_summary
from .cases import Case
from .collect import Manifest, Measurement, RecordWriter
from .provenance import collect_provenance
from .report import write_report
from .timing import SCOPE_E2E_PROCESS


def _case(entry: dict, size: int) -> Case:
    mode = {"metric": entry["metric"], "batch": int(entry.get("batch", 0))}
    return Case(
        case_id=(f"UDMA-{entry['op']}-{entry['dtype']}-r{entry['ranks']}"
                 f"-qp{entry['qp_count']}-{entry['metric']}b{entry.get('batch', 0)}-s{size}"),
        path="UDMA", op=entry["op"], dtype=entry["dtype"], size_bytes=size,
        ranks=int(entry["ranks"]), topology="p2p",
        qp_count=int(entry["qp_count"]), mode=mode,
    )


def ingest(run_dir: Path, out_dir: Path, *, run_id: str | None = None) -> dict:
    run_dir = Path(run_dir)
    out_dir = Path(out_dir)
    manifest_path = run_dir / "sweep_manifest.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    run_id = run_id or f"ingest-udma-{run_dir.name}"

    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / "records.jsonl"
    if records_path.exists():
        records_path.unlink()

    records: list[dict] = []
    notes: list[str] = []
    with RecordWriter(records_path) as writer:
        for entry in entries:
            csv_path = run_dir / "output" / entry["csv"]
            if not csv_path.exists():
                notes.append(f"缺失 CSV：{entry['csv']}")
                continue
            if int(entry.get("failed", 0)):
                notes.append(f"上游报告失败：{entry['csv']}")

            # 先用占位 size 解析出各数据点，再按行重建 Case（size 来自 CSV）
            probe = Case(
                case_id="probe", path="UDMA", op=entry["op"], dtype=entry["dtype"],
                size_bytes=8, ranks=int(entry["ranks"]), topology="p2p",
                qp_count=int(entry["qp_count"]),
                mode={"metric": entry["metric"], "batch": int(entry.get("batch", 0))},
            )
            measurements = parse_udma_csv(
                csv_path, probe,
                metric=entry["metric"],
                batch=int(entry.get("batch", 0)),
                loop_count=int(entry.get("loop_count", 0)),
                correctness="pass" if not int(entry.get("failed", 0)) else "unknown",
                evidence_uri=str(csv_path),
                round_index=0,
            )
            for measurement in measurements:
                case = _case(entry, measurement.size_bytes)
                measurement.case_id = case.case_id
                measurement.ranks = case.ranks
                measurement.qp_count = int(entry["qp_count"])
                measurement.inner_loop_count = int(entry.get("loop_count", 0))
                record = measurement.to_record(run_id)
                writer.write(record)
                records.append(record)

            # 第三口径：整轮 case 墙钟（含全部数据点）
            if entry.get("wall_us"):
                case = _case(entry, 0)
                e2e = Measurement(
                    case_id=case.case_id, path="UDMA", engine="UDMA",
                    op=entry["op"], dtype=entry["dtype"], size_bytes=0,
                    ranks=int(entry["ranks"]), topology="p2p",
                    qp_count=int(entry["qp_count"]),
                    timing_scope=SCOPE_E2E_PROCESS, latency_unit="process",
                    latency_us=float(entry["wall_us"]), payload_bytes=0,
                    variant="process",
                    correctness="pass" if not int(entry.get("failed", 0)) else "unknown",
                    clock_source="host_monotonic(date +%s%N)",
                    evidence_uri=str(run_dir), round_index=0,
                    inner_warmup_iters=UPSTREAM_WARMUP_ITERS,
                    inner_loop_count=int(entry.get("loop_count", 0)),
                    notes="整轮扫描墙钟（含全部数据点），不可与 per-op 口径横比",
                )
                record = e2e.to_record(run_id)
                writer.write(record)
                records.append(record)

    provenance = collect_provenance()
    provenance["upstream_sweep_manifest"] = entries
    manifest = Manifest(
        run_id=run_id,
        created_at=provenance["created_at"],
        config={"source": "shmem udma_perftest", "run_dir": str(run_dir)},
        provenance=provenance,
        policies={
            "stats_policy": "median_5x_min5_v1",
            "percentile_policy": "nearest_rank_ceil_p_n_minus_1",
            "note": "每个 (case,size) 只有 1 个样本（单轮扫描）",
        },
        planned_cases=sorted({r["case_id"] for r in records}),
        case_status={},
        notes=notes,
    )
    manifest.write(out_dir / "manifest.json")

    violations = audit_records(records, manifest.planned_cases, {})
    (out_dir / "audit.json").write_text(
        json.dumps({"violations": violations, "summary": audit_summary(records)},
                   ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    summary = write_report(out_dir, manifest, records)
    summary["violations"] = violations
    return summary