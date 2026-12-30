"""编排层（L1）：run 执行、隔离与轮次。"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .adapters import get_adapter
from .audit import audit_records, audit_summary
from .cases import expand_cases, load_config, validate_config
from .collect import Manifest, RecordWriter, read_records
from .provenance import collect_provenance


@dataclass
class RunResult:
    run_dir: Path
    manifest: Manifest
    records_path: Path
    skipped: dict = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    records: list[dict] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.violations


def _run_dir(base: Path, run_id: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base / f"{run_id}_{stamp}"


def plan(config: dict) -> list:
    validate_config(config)
    return expand_cases(config)


def run(
    config: dict,
    *,
    runs_root: Path,
    adapter_name: str | None = None,
    dry_run: bool = False,
) -> RunResult:
    validate_config(config)
    cases = expand_cases(config)
    adapter = get_adapter(adapter_name or config["adapter"], config.get("adapter_options"))
    caps = adapter.caps()
    caps_notes = list(caps.notes)

    run_dir = _run_dir(Path(runs_root), config["run_id"])
    cases_root = run_dir / "cases"
    records_path = run_dir / "records.jsonl"
    measure = config.get("measure", {})
    repeats = int(measure.get("repeats", 3))
    outer_warmup = int(measure.get("outer_warmup_rounds", 0))
    sleep_s = float(config.get("isolation", {}).get("inter_case_sleep_s", 0))

    skipped: dict[str, str] = {}
    for case in cases:
        reason = adapter.reject(case)
        if reason:
            skipped[case.case_id] = reason

    provenance = collect_provenance(config.get("repos"))
    manifest = Manifest(
        run_id=config["run_id"],
        created_at=provenance["created_at"],
        config=config,
        provenance=provenance,
        policies={
            "stats_policy": "median_5x_min5_v1",
            "percentile_policy": "nearest_rank_ceil_p_n_minus_1",
            "outer_warmup_rounds": outer_warmup,
            "repeats": repeats,
            "isolation": config.get("isolation", {}),
        },
        planned_cases=[c.case_id for c in cases],
        case_status={cid: "skipped:" + reason for cid, reason in skipped.items()},
        notes=([f"caps({caps.path}): " + "; ".join(caps_notes)] if caps_notes else []),
    )
    if dry_run:
        manifest.notes.append("dry-run：未执行任何测量")
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest.write(run_dir / "manifest.json")
        return RunResult(run_dir, manifest, records_path, skipped, [], [])

    run_dir.mkdir(parents=True, exist_ok=True)
    cases_root.mkdir(parents=True, exist_ok=True)
    adapter.prepare(run_dir)

    records: list[dict] = []
    with RecordWriter(records_path) as writer:
        for case in cases:
            if case.case_id in skipped:
                continue
            case_dir = cases_root / case.case_id
            case_dir.mkdir(parents=True, exist_ok=True)
            status = "ok"
            try:
                for round_index in range(outer_warmup + repeats):
                    for measurement in adapter.measure(case, case_dir, round_index):
                        record = measurement.to_record(config["run_id"])
                        writer.write(record)
                        records.append(record)
            except Exception as exc:  # 失败即记录，不吞异常
                status = f"error:{type(exc).__name__}:{exc}"
                manifest.notes.append(f"case {case.case_id} 失败：{status}")
            manifest.case_status[case.case_id] = status
            if sleep_s > 0:
                time.sleep(sleep_s)
    adapter.finalize()

    violations = audit_records(records, manifest.planned_cases, skipped)
    manifest.notes.append(f"audit violations: {len(violations)}")
    manifest.write(run_dir / "manifest.json")
    (run_dir / "audit.json").write_text(
        __import__("json").dumps(
            {"violations": violations, "summary": audit_summary(records)},
            ensure_ascii=False, indent=2, sort_keys=True,
        ),
        encoding="utf-8",
    )
    return RunResult(run_dir, manifest, records_path, skipped, violations, records)


def load_run(run_dir: Path) -> tuple[Manifest, list[dict]]:
    manifest = Manifest.read(Path(run_dir) / "manifest.json")
    records = read_records(Path(run_dir) / "records.jsonl")
    return manifest, records