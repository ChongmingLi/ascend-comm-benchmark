#!/usr/bin/env python3
"""Report requested and observed algorithms without inventing SDK mappings.

An external config and a registered executor are different identifiers. In the
absence of attributable same-run SDK evidence, their relationship is unknown.
This script neither changes the measured summary nor raises its log level.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys


FIELDS = (
    "operator", "dtype", "bytes", "ranks", "requested_config",
    "actual_executor", "verification_status", "reason",
)
STATUSES = ("MATCHED", "MISMATCH", "CONFIRMED", "FALLBACK", "UNCONFIRMED")
OP_TYPES = {"AllReduce": 2, "AllGather": 6, "ReduceScatter": 7, "AllToAllV": 8,
            "AllToAll": 10, "AllToAllVWrite": 20}
PLOG_PID = re.compile(r"^plog-(\d+)_.*\.log$")
ACCEPTED = re.compile(
    r"\[MC2_EXT_ALG\]\s+accepted,\s*opType\[(\d+)\],\s*"
    r"algConfig\[(.*?)\]\s*->\s*algName\[([^\]]+)\]")
API_FINAL = re.compile(
    r"\[MC2_ALG_INFO\]\s+rank\[(\d+)\],\s*group\[(.*?)\],\s*"
    r"opType\[([^\]]+)\]\(\d+\),\s*algName\[([^\]]+)\],\s*"
    r"srcDataType\[([^\]]+)\]")
CCU_FINAL = re.compile(
    r"\[CcuSelectAlg\]\s+ccTiling\[\d+\]:\s*opType\[(\d+)\],\s*"
    r"algName\[([^\]]+)\],\s*algorithmType\[\d+\]")
COMM_RANK = re.compile(r"Entry-HcclCommInitRootInfoConfig.*?nRanks\[(\d+)\],\s*rank\[(\d+)\]")
CCU_RANK = re.compile(r"\[CcuSelectAlg\]\s+rank\[(\d+)\]\s+ProcessCcuTiling")


class NoSummaryRows(ValueError):
    pass


def _dtype(value):
    text = value.lower()
    if text.startswith("hccl_data_type_"):
        text = text[len("hccl_data_type_"):]
    return text.replace("bfp16", "bf16")


def _config(value):
    # The SDK grammar ignores space and tab. Do not translate internal names.
    return value.replace(" ", "").replace("\t", "")


def _bytes(value):
    match = re.fullmatch(r"([0-9]+)([KMG]?)", str(value).strip(), re.I)
    if not match:
        raise ValueError(f"invalid byte size: {value!r}")
    return int(match[1]) * 1024 ** {"": 0, "K": 1, "M": 2, "G": 3}[match[2].upper()]


def _metadata(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key in result:
            raise ValueError(f"duplicate metadata key {key!r}: {path}")
        result[key] = value
    return result


def _single_case(run_dir, row):
    root = run_dir / "initial" / "api"
    if not root.is_dir():
        return None, "No same-run API evidence is available"
    retries = run_dir / "retries"
    if retries.is_dir() and any(path.is_file() for path in retries.rglob("*")):
        return None, "Run contains retries; the selected measurement batch is not proven"
    candidates = []
    for path in sorted(root.rglob("case_status.txt")):
        try:
            status = _metadata(path)
            if status.get("operator") != row["operator"] or _dtype(status.get("dtype", "")) != _dtype(row["dtype"]):
                continue
            begin, end = _bytes(status.get("min_bytes", "")), _bytes(status.get("max_bytes", ""))
            if begin <= row["bytes"] <= end:
                candidates.append((path.parent, status, begin, end))
        except (OSError, ValueError) as exc:
            return None, f"Case attribution is incomplete: {exc}"
    if len(candidates) != 1:
        return None, f"Expected one attributable API case, found {len(candidates)}"
    case, status, begin, end = candidates[0]
    if status.get("status") != "PASS" or status.get("path_type") != "api":
        return None, "The attributable API case did not pass"
    if begin != end or begin != row["bytes"]:
        return None, "Multi-size case logs cannot prove per-size external algorithm selection"
    if status.get("sync") != "mpi":
        return None, "Only explicit mpi sync has unambiguous single-case selection evidence"
    return case, None


def _node(path, case):
    parts = path.relative_to(case).parts
    return parts[parts.index("nodes") + 1] if "nodes" in parts and parts.index("nodes") + 1 < len(parts) else ""


def _processes(case):
    processes = defaultdict(lambda: dict(lines=[], ranks=set(), worlds=set()))
    for path in sorted(case.rglob("plog-*.log")):
        match = PLOG_PID.fullmatch(path.name)
        if match:
            process = processes[(_node(path, case), int(match[1]))]
            process["lines"].extend(path.read_text(encoding="utf-8", errors="replace").splitlines())
    for path in sorted((case / "rank_manifests").glob("rank_*.env")):
        metadata = _metadata(path)
        try:
            pid, rank = int(metadata["pid"]), int(metadata["global_rank"])
        except (KeyError, ValueError):
            raise ValueError(f"invalid rank manifest: {path}")
        key = (metadata.get("node_key", ""), pid)
        if key not in processes:
            keys = [candidate for candidate in processes if candidate[1] == pid]
            if len(keys) != 1:
                raise ValueError(f"rank manifest has no unique process: {path}")
            key = keys[0]
        processes[key]["ranks"].add(rank)
    return processes


def _same_run_evidence(run_dir, row):
    if row["ranks"] < 2:
        return "UNCONFIRMED", "Single-rank bypass cannot prove collective algorithm execution"
    if not row["dtype"]:
        return "UNCONFIRMED", "The measured summary has no dtype"
    case, reason = _single_case(run_dir, row)
    if case is None:
        return "UNCONFIRMED", reason
    if not row["actual_executor"]:
        return "UNCONFIRMED", "The measured summary has no actual executor"
    try:
        processes = _processes(case)
    except (OSError, ValueError) as exc:
        return "UNCONFIRMED", f"Process evidence is incomplete: {exc}"
    if not processes:
        return "UNCONFIRMED", "No SDK process logs are available"
    rank_evidence = {}
    all_groups = set()
    fallback_reasons = []
    unattributed_fallback = False
    op_type = OP_TYPES.get(row["operator"])
    if op_type is None:
        return "UNCONFIRMED", "Operator has no known public command identifier"
    requested = _config(row["requested_config"])
    for key, process in processes.items():
        mappings, actuals, target_configs, groups = set(), set(), set(), set()
        relevant = False
        lines = sorted(set(process["lines"]))
        for line in lines:
            rank = COMM_RANK.search(line)
            if rank:
                process["worlds"].add(int(rank[1]))
                process["ranks"].add(int(rank[2]))
            rank = CCU_RANK.search(line)
            if rank:
                process["ranks"].add(int(rank[1]))
            accepted = ACCEPTED.search(line)
            if accepted and int(accepted[1]) == op_type:
                target_configs.add(_config(accepted[2]))
                if _config(accepted[2]) == requested:
                    mappings.add(accepted[3])
                    relevant = True
            final = API_FINAL.search(line)
            if final and final[3] == row["operator"] and _dtype(final[5]) == _dtype(row["dtype"]):
                if not final[2]:
                    return "UNCONFIRMED", f"Missing communication group in process {key}"
                process["ranks"].add(int(final[1]))
                groups.add(final[2])
                actuals.add(final[4])
                relevant = True
            final = CCU_FINAL.search(line)
            if final and int(final[1]) == op_type:
                actuals.add(final[2])
                relevant = True
            if "[MC2_EXT_ALG]" in line and "fallback" in line.lower() and f"opType[{op_type}]" in line:
                config_match = re.search(r"algConfig\[(.*?)\],\s*opType\[", line)
                if config_match and _config(config_match[1]) == requested:
                    relevant = True
        if not relevant:
            if any("[MC2_FORCE_ALG]" in line and "fallback" in line.lower() for line in lines):
                unattributed_fallback = True
            continue
        if process["worlds"] and process["worlds"] != {row["ranks"]}:
            return "UNCONFIRMED", f"Conflicting world sizes in process {key}"
        if len(process["ranks"]) != 1:
            return "UNCONFIRMED", f"Missing or conflicting rank identity in process {key}"
        rank = next(iter(process["ranks"]))
        if rank not in range(row["ranks"]) or rank in rank_evidence:
            return "UNCONFIRMED", "Rank coverage contains an out-of-range or duplicate process"
        if len(groups) > 1:
            return "UNCONFIRMED", f"Multiple communication groups in rank {rank}"
        all_groups.update(groups)
        if target_configs - {requested}:
            return "UNCONFIRMED", f"Multiple external configurations in rank {rank}"
        rank_evidence[rank] = (mappings, actuals)
        for line in lines:
            if "fallback" not in line.lower():
                continue
            if "[MC2_EXT_ALG]" in line and f"opType[{op_type}]" in line:
                config_match = re.search(r"algConfig\[(.*?)\],\s*opType\[", line)
                if config_match and _config(config_match[1]) == requested:
                    fallback_reasons.append(f"rank {rank}: {line.strip()}")
            elif "[MC2_FORCE_ALG]" in line:
                name = re.search(r"alg(?:Name|Config)\[([^\]]+)\]", line)
                if name and name[1] in mappings:
                    fallback_reasons.append(f"rank {rank}: {line.strip()}")
                else:
                    unattributed_fallback = True
    if set(rank_evidence) != set(range(row["ranks"])):
        return "UNCONFIRMED", f"Incomplete rank evidence: {len(rank_evidence)}/{row['ranks']}"
    if len(all_groups) > 1:
        return "UNCONFIRMED", "Ranks refer to different communication groups"
    if fallback_reasons:
        return "FALLBACK", fallback_reasons[0]
    if unattributed_fallback:
        return "UNCONFIRMED", "SDK fallback evidence cannot be attributed to a unique requested configuration"
    for rank, (mappings, actuals) in sorted(rank_evidence.items()):
        if len(mappings) != 1:
            return "UNCONFIRMED", f"Rank {rank} lacks a unique SDK external-to-executor mapping"
        if actuals != {row["actual_executor"]}:
            return "UNCONFIRMED", f"Rank {rank} final executor evidence differs from the measured summary"
        if mappings != actuals:
            return "UNCONFIRMED", f"Rank {rank} resolved and final executors differ without attributable fallback evidence"
    return "CONFIRMED", "Same-run single-point SDK mappings and final executors agree on all ranks"


def verify_summary(summary, operator, requested, run_dir=None):
    if not requested:
        raise ValueError("requested algorithm config must not be empty")
    with Path(summary).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"算子类型", "数据类型", "数据量", "卡数"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("summary is missing operator, dtype, bytes, or ranks columns")
        source_rows = [source for source in reader if source["算子类型"] == operator]
    if not source_rows:
        raise NoSummaryRows(f"No summary rows found for {operator}")
    external = "[" in requested and "=" not in requested
    rows = []
    for source in source_rows:
        row = dict(operator=operator, dtype=source["数据类型"], bytes=_bytes(source["数据量"]),
                   ranks=int(source["卡数"]), requested_config=requested,
                   actual_executor=(source.get("api算法") or "").strip())
        if row["ranks"] < 1:
            raise ValueError("summary rank count must be positive")
        if external:
            if run_dir is not None:
                status, reason = _same_run_evidence(Path(run_dir), row)
            else:
                status, reason = "UNCONFIRMED", "External config needs SDK mapping evidence; executor names are not compared directly"
        elif row["actual_executor"] == requested:
            status, reason = "MATCHED", "Observed executor matches the requested internal name; this does not prove SDK forcing semantics"
        else:
            status, reason = "MISMATCH", "Observed executor does not match the requested internal name"
        rows.append(dict(row, verification_status=status, reason=reason))
    counts = Counter(row["verification_status"] for row in rows)
    return dict(schema_version=1, operator=operator, requested_config=requested,
                request_kind="external_config" if external else "internal_name",
                counts={status: counts[status] for status in STATUSES}, rows=rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--operator", required=True)
    parser.add_argument("--requested", required=True)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        report = verify_summary(args.summary, args.operator, args.requested, args.run_dir)
        if args.output.suffix.lower() != ".json":
            raise ValueError("--output must use a .json suffix")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with args.output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(report["rows"])
        for row in report["rows"]:
            print(f"{row['operator']}/{row['dtype']}/{row['bytes']}: requested={row['requested_config']} "
                  f"actual={row['actual_executor'] or '<unavailable>'} status={row['verification_status']}")
        if report["counts"]["UNCONFIRMED"]:
            print("[WARNING] External algorithm request was passed through, but some rows lack attributable SDK hit evidence; "
                  "see the algorithm verification report.", file=sys.stderr)
        print(f"algorithm verification: {args.output} ({args.output.with_suffix('.csv')})")
        return 1 if report["counts"]["MISMATCH"] or report["counts"]["FALLBACK"] else 0
    except NoSummaryRows as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError, csv.Error) as exc:
        print(f"[ERROR] Cannot verify algorithm request: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
