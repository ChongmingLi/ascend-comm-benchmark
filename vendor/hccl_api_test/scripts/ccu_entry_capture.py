# Copyright (c) 2026 Huawei Technologies Co., Ltd.
"""Bind independent CCU collectors to the legacy size loop and MPI manifests."""

import argparse
import json
from pathlib import Path

PLAN = "ccu_entry_plan.json"
RECORD = "ccu_entry_capture.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def metadata(path):
    path = Path(path)
    current = path if path.is_dir() else path.parent
    for parent in (current, *current.parents):
        marker = parent / RECORD
        if marker.is_file():
            value = read(marker)
            if value.get("schema_version") != 1 or value.get("status") != "PASS":
                raise ValueError(f"incomplete CCU entry capture: {marker}")
            return value
        if (parent / PLAN).is_file():
            break
    return None


def profile_sizes(profile, fallback):
    value = metadata(profile.json_path)
    if value is None:
        return tuple(fallback)
    size = value["requested_bytes"]
    if profile.path_type != "api" or size not in fallback:
        raise ValueError("CCU entry size differs from the requested analysis range")
    return (size,)


def rank_records(root):
    records = {}
    for path in sorted(Path(root).glob("rank_manifests/rank_*.env")):
        values = dict(
            line.split("=", 1) for line in path.read_text().splitlines() if "=" in line
        )
        rank = int(values["global_rank"])
        if rank in records:
            raise ValueError(f"duplicate global rank {rank}")
        records[rank] = values
    return records


def validate(root, plan_path, first_rank, rank_count, per_node):
    """Require exactly one fresh collector per planned entry and MPI rank."""
    root = Path(root)
    plan = read(plan_path)
    sizes = plan["sizes"]
    if (
        plan.get("schema_version") != 1
        or not sizes
        or sizes != sorted(set(sizes))
        or any(type(size) is not int or size <= 0 for size in sizes)
    ):
        raise ValueError("invalid CCU entry plan")
    expected_ranks = set(range(first_rank, first_rank + rank_count))
    if (
        per_node <= 0
        or not expected_ranks
        or min(expected_ranks) < 0
        or max(expected_ranks) >= plan["ranks"]
    ):
        raise ValueError("invalid entry capture rank range")
    ranks = rank_records(root)
    if set(ranks) != expected_ranks:
        raise ValueError(
            f"entry capture manifest ranks {sorted(ranks)} != {sorted(expected_ranks)}"
        )
    for rank, values in ranks.items():
        if (
            int(values["local_rank"]) != rank % per_node
            or int(values["npus_per_node"]) != per_node
        ):
            raise ValueError(f"inconsistent rank placement for {rank}")
    node_boots = {}
    for values in ranks.values():
        boot = values.get("boot_id")
        node = values["node_key"]
        if boot:
            if node in node_boots and node_boots[node] != boot:
                raise ValueError(f"inconsistent physical-node identity for {node}")
            node_boots[node] = boot
    if len(set(node_boots.values())) != len(node_boots):
        raise ValueError("different hostfile nodes identify one physical node")
    found = set()
    devices = {}
    for marker in sorted(root.glob("nodes/*/profiling/*/" + RECORD)):
        entry = read(marker)
        rank, index = entry.get("rank"), entry.get("entry_id")
        if (
            type(rank) is not int
            or rank not in ranks
            or type(index) is not int
            or not 0 <= index < len(sizes)
        ):
            raise ValueError(f"unexpected entry/rank in {marker}")
        values = ranks[rank]
        if (
            entry.get("schema_version") != 1
            or entry.get("status") != "PASS"
            or entry.get("requested_bytes") != sizes[index]
            or entry.get("warmup") != plan["warmup"]
            or entry.get("iterations") != plan["iterations"]
            or entry.get("pid") != int(values["pid"])
            or marker.parents[2].name != values["node_key"]
        ):
            raise ValueError(
                f"CCU entry facts differ from plan or rank manifest: {marker}"
            )
        key = (rank, index)
        if key in found:
            raise ValueError(f"duplicate CCU entry collector {key}")
        profiles = list(marker.parent.glob("PROF_*"))
        if len(profiles) != 1:
            raise ValueError(f"entry {key} requires one PROF, found {len(profiles)}")
        profile = profiles[0]
        if int(read(profile / "host/info.json")["pid"]) != int(values["pid"]):
            raise ValueError(f"CCU collector PID differs from rank {rank}")
        physical = [path.name for path in profile.glob("device_*") if path.is_dir()]
        if len(physical) != 1 or rank in devices and devices[rank] != physical[0]:
            raise ValueError(f"CCU collector device differs for rank {rank}")
        devices[rank] = physical[0]
        if not 0 < entry.get("begin_wall_us", 0) <= entry.get("end_wall_us", 0):
            raise ValueError(f"CCU entry has invalid execution boundaries: {marker}")
        found.add(key)
    expected = {(rank, index) for rank in expected_ranks for index in range(len(sizes))}
    if found != expected:
        raise ValueError(f"CCU entry collectors missing: {sorted(expected - found)}")
    if (
        len(list(root.glob("nodes/*/profiling/*/PROF_*")))
        + len(list(root.glob("nodes/*/profiling/PROF_*")))
    ) != len(found):
        raise ValueError("unexpected additional CCU collectors")
    return len(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    plan = sub.add_parser("plan")
    plan.add_argument("root", type=Path)
    plan.add_argument("sizes")
    plan.add_argument("--ranks", type=int, required=True)
    plan.add_argument("--warmup", type=int, required=True)
    plan.add_argument("--iterations", type=int, required=True)
    check = sub.add_parser("validate")
    check.add_argument("root", type=Path)
    check.add_argument("plan", type=Path)
    check.add_argument("--first-rank", type=int, required=True)
    check.add_argument("--rank-count", type=int, required=True)
    check.add_argument("--per-node", type=int, required=True)
    args = parser.parse_args()
    if args.action == "plan":
        sizes = [int(value) for value in args.sizes.split(",")]
        if not sizes or sizes != sorted(set(sizes)) or sizes[0] <= 0:
            raise ValueError("invalid planned sizes")
        args.root.mkdir(parents=True, exist_ok=True)
        (args.root / PLAN).write_text(
            json.dumps(
                dict(
                    schema_version=1,
                    sizes=sizes,
                    ranks=args.ranks,
                    warmup=args.warmup,
                    iterations=args.iterations,
                ),
                indent=2,
            )
            + "\n"
        )
    else:
        validate(args.root, args.plan, args.first_rank, args.rank_count, args.per_node)


if __name__ == "__main__":
    main()
