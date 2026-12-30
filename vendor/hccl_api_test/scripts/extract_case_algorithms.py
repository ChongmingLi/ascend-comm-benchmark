#!/usr/bin/env python3
"""Extract per-size selected algorithms from one collection-pass case.

The collection pass runs one measured call per size at DEBUG level.  Each rank
emits one non-negotiation selector-engine record per size (some setups emit
two: measured + result-check), so this parser accepts both shapes and maps by
order.  Negotiation-communicator records are filtered by the ``_negotiation``
marker in ``commName``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from collect_hccl_algorithms import (  # noqa: E402
    SELECTED_ALGORITHM_RE,
    extract_rank,
    group_plogs_by_pid,
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-dir", required=True, type=Path)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--dtype", required=True)
    parser.add_argument("--ranks", required=True, type=int)
    parser.add_argument("--sizes", required=True)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def extract_records(paths, operator: str) -> list[tuple[int, str]]:
    records: list[tuple[int, str]] = []
    for path in paths:
        with path.open("r", encoding="utf-8", errors="replace") as stream:
            for line in stream:
                if "_negotiation" in line:
                    continue
                match = SELECTED_ALGORITHM_RE.search(line)
                if match is None:
                    continue
                if match.group("operator") != operator:
                    continue
                records.append(
                    (int(match.group("data_size")), match.group("algorithm"))
                )
    return records


def map_algorithms(
    records: list[tuple[int, str]],
    sizes: list[int],
) -> list[str | None]:
    """Map records to sizes by collapsing consecutive same-dataSize groups.

    A size may emit one record (measured only) or several (measured + check,
    or CCU+AICPU fallback). Records for one size are contiguous and share the
    same dataSize, so collapsing consecutive dataSize groups recovers one
    group per benchmark size regardless of the per-size record count.
    """
    if not records:
        return [None] * len(sizes)
    groups: list[dict] = []
    for data_size, algorithm in records:
        if groups and groups[-1]["data_size"] == data_size:
            groups[-1]["algorithms"].add(algorithm)
        else:
            groups.append({"data_size": data_size, "algorithms": {algorithm}})
    if len(groups) == len(sizes):
        return [
            next(iter(group["algorithms"]))
            if len(group["algorithms"]) == 1
            else None
            for group in groups
        ]
    # Some operators select once per communicator/dtype and reuse the same
    # executor for every size, so only one selector record is emitted. In that
    # case all records agree on one algorithm and it applies to all sizes.
    if len(groups) == 1 and len(sizes) > 1:
        algorithms = groups[0]["algorithms"]
        if len(algorithms) == 1:
            print(
                f"[WARNING] only one selector record "
                f"(dataSize={groups[0]['data_size']}) for {len(sizes)} sizes; "
                f"extrapolating its algorithm to all sizes",
                file=sys.stderr,
            )
            return [next(iter(algorithms))] * len(sizes)
    if len(records) == len(sizes):
        return [algorithm for _, algorithm in records]
    return [None] * len(sizes)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    sizes = [int(item) for item in args.sizes.split(",") if item]
    debug_by_pid = group_plogs_by_pid(args.case_dir, "debug")
    run_by_pid = group_plogs_by_pid(args.case_dir, "run")
    by_rank: dict[int, list[tuple[int, str]]] = {}
    for process_key, paths in debug_by_pid.items():
        records = extract_records(paths, args.operator)
        if not records:
            continue
        try:
            rank = extract_rank(run_by_pid.get(process_key, []), args.ranks)
        except ValueError as exc:
            print(f"[WARNING] {args.operator}/{args.dtype}: {exc}", file=sys.stderr)
            continue
        by_rank.setdefault(rank, []).extend(records)
    resolved = [None] * len(sizes)
    if len(by_rank) == args.ranks:
        per_rank = [map_algorithms(records, sizes) for records in by_rank.values()]
        for index, data_size in enumerate(sizes):
            values = {mapped[index] for mapped in per_rank}
            if len(values) == 1 and None not in values:
                resolved[index] = next(iter(values))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["算子类型", "数据类型", "数据量", "卡数", "算法"])
        for size, algorithm in zip(sizes, resolved):
            if algorithm:
                writer.writerow([args.operator, args.dtype, size, args.ranks, algorithm])
    print(
        f"{args.operator}/{args.dtype}: resolved "
        f"{sum(1 for value in resolved if value)}/{len(sizes)} algorithm(s)",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
