"""门禁层（L6）：完整性、一致性与正确性审计。

规则（【规范】，见 Distribution/cross-repo/02-measurement-standard.md §1/§8）：
- correctness 未通过时性能数据无效；
- 不完整 case 不进汇总；
- 每条记录必须声明口径与时钟来源；
- e2e_process 只能是 process 单位，per_op 不得用 e2e 口径。
"""

from __future__ import annotations

from .collect import REQUIRED_RECORD_FIELDS
from .timing import SCOPE_E2E_PROCESS


def audit_records(records: list[dict], planned_cases: list[str], skipped: dict) -> list[str]:
    violations: list[str] = []

    seen_cases = set()
    for index, record in enumerate(records):
        missing = [f for f in REQUIRED_RECORD_FIELDS if record.get(f) in (None, "")]
        if missing:
            violations.append(f"record[{index}] missing fields: {missing}")
        case_id = record.get("case_id")
        seen_cases.add(case_id)

        if record.get("correctness") == "fail":
            violations.append(f"case {case_id}: correctness failed -> 性能数据无效")
        scope = record.get("timing_scope")
        unit = record.get("latency_unit")
        if scope == SCOPE_E2E_PROCESS and unit != "process":
            violations.append(f"case {case_id}: e2e_process 必须使用 process 单位")
        if scope != SCOPE_E2E_PROCESS and unit != "per_op":
            violations.append(f"case {case_id}: 非 e2e 口径必须使用 per_op 单位（got {unit}）")
        if record.get("clock_source") == "mock_synthetic":
            # 不是违规，但必须让报告知道这不是性能结论
            pass

    for case_id in planned_cases:
        if case_id in skipped:
            continue
        if case_id not in seen_cases:
            violations.append(f"planned case has no records: {case_id}")

    return violations


def audit_summary(records: list[dict]) -> dict:
    return {
        "records": len(records),
        "cases_with_records": len({r.get("case_id") for r in records}),
        "mock_records": sum(1 for r in records if r.get("clock_source") == "mock_synthetic"),
        "correctness": {
            "pass": sum(1 for r in records if r.get("correctness") == "pass"),
            "fail": sum(1 for r in records if r.get("correctness") == "fail"),
            "unknown": sum(1 for r in records if r.get("correctness") == "unknown"),
        },
        "scopes": sorted({r.get("timing_scope") for r in records}),
    }