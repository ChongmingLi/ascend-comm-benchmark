# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""Host wall-clock phase receipts, separate from device performance metrics.

Adapts asc-comm PR631's phase_timings.py to the existing shell launcher.
"""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def record(root, phase, start_ns, end_ns, case=None):
    root = Path(root).resolve()
    if end_ns < start_ns:
        raise ValueError("phase end precedes start")
    case = Path(case).resolve() if case else None
    if case and case != root and root not in case.parents:
        raise ValueError("phase evidence must be inside the current run")
    paths = [root / "phase_timings.json"]
    if case and case != root:
        paths.append(case / "phase_timings.json")
    for path in paths:
        value = (
            read(path)
            if path.exists()
            else dict(
                schema_version=1,
                clock="host_monotonic_seconds",
                started_monotonic_ns=start_ns,
                status="running",
                phases=[],
            )
        )
        entry = dict(
            phase=phase,
            start_seconds=(start_ns - value["started_monotonic_ns"]) / 1e9,
            elapsed_seconds=(end_ns - start_ns) / 1e9,
            source=str(case) if case else None,
        )
        if case:
            for name in ("ccu_analysis_timings.json", "ccu_export_timings.json"):
                if (case / name).is_file():
                    entry[name.removesuffix(".json")] = read(case / name)
        value["phases"].append(entry)
        value["elapsed_seconds"] = (end_ns - value["started_monotonic_ns"]) / 1e9
        save(path, value)


def finish(root, status):
    from ccu_probe_diagnostics import host_phase_records, profiler_phase_records

    root = Path(root).resolve()
    path = root / "phase_timings.json"
    value = (
        read(path)
        if path.exists()
        else dict(schema_version=1, clock="host_monotonic_seconds", phases=[])
    )
    value.update(
        status="PASS" if status == "0" else "FAIL",
        exit_code=int(status),
        rank_host_timings=host_phase_records([root]),
        profiler_phase_timings=profiler_phase_records([root]),
    )
    save(path, value)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "finish"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase")
    parser.add_argument("--start-ns", type=int)
    parser.add_argument("--end-ns", type=int)
    parser.add_argument("--case")
    parser.add_argument("--status", default="1")
    args = parser.parse_args(argv)
    if args.action == "record":
        record(args.root, args.phase, args.start_ns, args.end_ns, args.case)
    else:
        finish(args.root, args.status)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
