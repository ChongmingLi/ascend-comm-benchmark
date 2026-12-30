"""采集与证据层（L4）。

强制落盘字段见 Distribution/cross-repo/02-measurement-standard.md §7。
设计：每条 JSONL 记录自带口径与策略字段；环境与 provenance 落在 manifest.json，
记录通过 run_id 关联，避免同一环境信息在每行重复。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .timing import validate_scope

STATS_POLICY = "median_5x_min5_v1"
PERCENTILE_POLICY = "nearest_rank_ceil_p_n_minus_1"

# 每条记录必须非空的字段（02 §7 的记录级部分）
REQUIRED_RECORD_FIELDS = (
    "run_id", "case_id", "path", "op", "dtype", "size_bytes", "ranks",
    "topology", "qp_count", "timing_scope", "latency_unit", "latency_us",
    "payload_bytes", "variant", "correctness", "clock_source",
    "stats_policy", "percentile_policy", "round_index", "evidence_uri",
)


@dataclass
class Measurement:
    """适配层产出的一条测量。"""

    case_id: str
    path: str
    engine: str
    op: str
    dtype: str
    size_bytes: int
    ranks: int
    topology: str
    qp_count: int
    timing_scope: str
    latency_unit: str            # "per_op" | "process"
    latency_us: float
    payload_bytes: int
    variant: str                 # bw / plain / qp / defer / submit / process
    correctness: str             # pass | fail | unknown
    clock_source: str
    evidence_uri: str
    round_index: int = 0
    samples_us: list[float] = field(default_factory=list)
    cycles_per_us: float | None = None
    inner_warmup_iters: int | None = None
    inner_loop_count: int | None = None
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def validate(self) -> None:
        validate_scope(self.timing_scope)
        if self.latency_unit not in ("per_op", "process"):
            raise ValueError(f"bad latency_unit {self.latency_unit!r}")
        if self.latency_us < 0:
            raise ValueError("latency must be non-negative")
        if self.correctness not in ("pass", "fail", "unknown"):
            raise ValueError(f"bad correctness {self.correctness!r}")

    def to_record(self, run_id: str) -> dict:
        self.validate()
        record = asdict(self)
        record["run_id"] = run_id
        record["stats_policy"] = STATS_POLICY
        record["percentile_policy"] = PERCENTILE_POLICY
        missing = [f for f in REQUIRED_RECORD_FIELDS if record.get(f) in (None, "")]
        if missing:
            raise ValueError(f"record missing required fields: {missing}")
        return record


class RecordWriter:
    """JSONL 追加写入（每条记录一行，便于流式审计）。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8")

    def write(self, record: dict) -> None:
        self._handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def read_records(path: Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


@dataclass
class Manifest:
    """run 级元数据：环境、provenance、策略、计划与状态。"""

    run_id: str
    created_at: str
    config: dict
    provenance: dict
    policies: dict
    planned_cases: list[str] = field(default_factory=list)
    case_status: dict = field(default_factory=dict)   # case_id -> status
    notes: list[str] = field(default_factory=list)

    def write(self, path: Path) -> None:
        Path(path).write_text(
            json.dumps(asdict(self), ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @staticmethod
    def read(path: Path) -> "Manifest":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return Manifest(**data)