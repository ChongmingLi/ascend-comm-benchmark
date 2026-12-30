# ----------------------------------------------------------------------------------------------------------
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# ----------------------------------------------------------------------------------------------------------

"""CCU record-budget groups; execution and analysis stay in the legacy launcher.

Grouping copied from asc-comm PR631 (639aaa081), scripts/ccu_partitions.py.
Sizes are supplied by the existing generate_operator_sizes implementation.
"""

import argparse
import json
from pathlib import Path
import sys

SMALL_MAX_BYTES = 8 * 1024 * 1024
RECORD_BUDGET = 10000
SMALL_RECORD_BOUND = 5000
REFERENCE_LAUNCHES = 30
MAX_LAUNCHES = 60
POLICY = "empirical_record_budget_10k_small8MiB_pair_large_single_v1"


def make_partitions(records):
    """Use empirical upper bounds, never observed counts from a lossy capture.

    The <=8 MiB bound is 5000 records per 30 API launches per rank. Larger
    entries have no reliable bound and must stand alone, even above budget.
    Two entries are a maximum, not an instruction to divide the plan equally.
    """
    metadata = records[0]["metadata"]
    launches = int(metadata["warmup"]) + int(metadata["iterations"])
    if launches <= 0:
        raise ValueError("partition plan must have positive launch count")
    entries = sorted(
        (
            r["entry"]
            for r in records
            if r["type"] == "plan" and r["entry"]["kind"] == "supported"
        ),
        key=lambda e: (e["algorithm"], e["requested_bytes"], e["id"]),
    )
    groups = []
    for entry in entries:
        small = entry["requested_bytes"] <= SMALL_MAX_BYTES
        bound = (
            (SMALL_RECORD_BOUND * launches + REFERENCE_LAUNCHES - 1)
            // REFERENCE_LAUNCHES
            if small
            else None
        )
        previous = groups[-1] if groups else None
        if (
            small
            and previous
            and previous["estimated_records"] is not None
            and len(previous["entries"]) < 2
            and previous["entries"][0]["algorithm"] == entry["algorithm"]
            and previous["estimated_records"] + bound <= RECORD_BUDGET
            and previous["expected_api_launches_per_rank"] + launches <= MAX_LAUNCHES
        ):
            previous["entries"].append(entry)
            previous["estimated_records"] += bound
            previous["expected_api_launches_per_rank"] += launches
        else:
            groups.append(
                {
                    "entries": [entry],
                    "estimated_records": bound,
                    "expected_api_launches_per_rank": launches,
                    "reason": "small_empirical_upper_bound"
                    if small
                    else "large_unknown_volume_singleton",
                }
            )
    return groups


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup", type=int, required=True)
    parser.add_argument("--iterations", type=int, required=True)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args(argv)
    sizes = [int(line) for line in sys.stdin if line.strip()]
    if not sizes or sizes != sorted(set(sizes)) or sizes[0] <= 0:
        raise ValueError("collection sizes must be positive, ordered and unique")
    if args.warmup < 0 or args.iterations <= 0:
        raise ValueError("invalid collection iteration counts")
    records = [
        dict(metadata=dict(warmup=args.warmup, iterations=args.iterations), type="job")
    ]
    records += [
        dict(
            type="plan",
            entry=dict(
                id=index,
                requested_bytes=size,
                algorithm="legacy_selected_algorithm",
                kind="supported",
            ),
        )
        for index, size in enumerate(sizes)
    ]
    if args.single:
        groups = [make_partitions([records[0], record])[0] for record in records[1:]]
    else:
        groups = make_partitions(records)
    value = dict(
        policy=POLICY,
        record_budget=RECORD_BUDGET,
        record_budget_scope="per_rank_capture",
        record_estimate_source="empirical_small_upper_bound",
        sizes=sizes,
        partitions=groups,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    for index, group in enumerate(groups):
        points = [entry["requested_bytes"] for entry in group["entries"]]
        print(
            "\t".join(
                map(str, (index, points[0], points[-1], ",".join(map(str, points))))
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
