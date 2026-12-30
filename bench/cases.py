"""编排层（L1）：配置加载与 case 展开。"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .sweep import build_size_ladder


@dataclass(frozen=True)
class Case:
    case_id: str
    path: str
    op: str
    dtype: str
    size_bytes: int
    ranks: int
    topology: str
    qp_count: int
    mode: dict = field(default_factory=dict)

    def mode_tag(self) -> str:
        if not self.mode:
            return "default"
        return "-".join(f"{k}{v}" for k, v in sorted(self.mode.items()))


def load_config(path: str | Path) -> dict:
    """加载 JSON 配置（P0 只用标准库，不引入 YAML 依赖）。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_config(config: dict) -> None:
    for key in ("run_id", "adapter", "sweep", "cases"):
        if key not in config:
            raise ValueError(f"config missing required key: {key}")
    if not isinstance(config["cases"], list) or not config["cases"]:
        raise ValueError("config.cases must be a non-empty list")


def expand_cases(config: dict) -> list[Case]:
    """按 sweep x cases x dtype x ranks x qp x mode 展开为确定性 case 列表。"""
    validate_config(config)
    sweep = config["sweep"]
    sizes = build_size_ladder(
        min_bytes=sweep["min_bytes"],
        max_bytes=sweep["max_bytes"],
        factor=sweep.get("factor", 2),
        operator=sweep.get("operator", "P2P"),
        ranks=sweep.get("ranks", 2),
        include_extra=sweep.get("include_extra", True),
    )
    cases: list[Case] = []
    for spec in config["cases"]:
        dtypes = spec.get("dtypes") or [spec.get("dtype", "float")]
        ranks_list = spec.get("ranks") or [sweep.get("ranks", 2)]
        qp_counts = spec.get("qp_counts") or [1]
        modes = spec.get("modes") or [{}]
        for dtype in dtypes:
            for ranks in ranks_list:
                for qp in qp_counts:
                    for mode in modes:
                        for size in sizes:
                            case_id = (
                                f"{spec['path']}-{spec['op']}-{dtype}"
                                f"-r{ranks}-qp{qp}-{_mode_tag(mode)}-s{size}"
                            )
                            cases.append(
                                Case(
                                    case_id=case_id,
                                    path=spec["path"],
                                    op=spec["op"],
                                    dtype=dtype,
                                    size_bytes=size,
                                    ranks=ranks,
                                    topology=spec.get("topology", "p2p"),
                                    qp_count=qp,
                                    mode=dict(mode),
                                )
                            )
    return cases


def _mode_tag(mode: dict) -> str:
    if not mode:
        return "default"
    return "-".join(f"{k}{v}" for k, v in sorted(mode.items()))