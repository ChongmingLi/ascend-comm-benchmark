#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

"""Find successfully executed CCU points whose probe summaries need recollection.

Timing and sample aggregation stay in the existing CCU analyzer. This module
only checks its published CSV fields and reuses the run report's case matching.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys

from ccu_probe_markers import API_PROBE_COLUMNS, API_PROBE_COVERAGE_HEADERS
import ccu_probe_policy as policy

PROBE_FIELDS = tuple(header for _field, header in API_PROBE_COLUMNS)
COVERAGE_FIELDS = tuple(API_PROBE_COVERAGE_HEADERS)
BASE_FIELDS = (
    "api通信耗时(us)",
    "api通信带宽(GB/s)",
    "api loopgroup耗时(us)",
    "api kernel启动偏差p95(us)",
    "api kernel启动偏差max(us)",
)
KEY_FIELDS = ("算子类型", "数据类型", "数据量", "卡数")
MIN_COMPLETE_PCT = policy.MIN_COMPLETE_PCT
MAX_ATTEMPTS = 3


def quality(row):
    """Adapt CSV values to the same raw-count rule used by asccomm_api_bench."""
    counts = [nonnegative(row.get(field)) for field in COVERAGE_FIELDS[:2]]
    if any(value is None or not value.is_integer() for value in counts):
        raise ValueError("invalid CCU probe complete/expected sample counts")
    metrics = {}
    for field, header in API_PROBE_COLUMNS:
        raw = row.get(header)
        value = nonnegative(raw)
        if raw not in (None, "", "-", "NA") and value is None:
            raise ValueError("invalid CCU probe stage metric: " + header)
        metrics[field] = value
    return policy.assess(
        metrics,
        dict(complete_samples=int(counts[0]), expected_samples=int(counts[1])),
    )


def nonnegative(value):
    try:
        number = float(value)
        return number if math.isfinite(number) and number >= 0 else None
    except (ValueError, TypeError):
        return None


def has_probes(row):
    try:
        return quality(row)["stages_valid"]
    except ValueError:
        return False


def has_enough_probes(row):
    """Use counts rather than the rounded CSV percentage for the threshold."""
    return quality(row)["accepted"]


def prefer_retry(current, candidate, *, coverage_retry):
    """Select a whole attempt, preserving the earlier result on coverage ties.

    Start-skew retries may still replace equal coverage, but must never reduce
    the selected probe sample count. Expected counts must describe the same run.
    """
    candidate_quality = quality(candidate)
    if candidate_quality["complete_samples"] and not candidate_quality["stages_valid"]:
        raise ValueError("retry row has no valid complete CCU probe samples")
    expected = nonnegative(current.get(COVERAGE_FIELDS[1]))
    if expected is None or expected <= 0 or not expected.is_integer():
        raise ValueError("working row has invalid expected probe sample count")
    if float(candidate[COVERAGE_FIELDS[1]]) != expected:
        raise ValueError("retry expected probe sample count differs from working row")
    if not has_probes(candidate):
        return False
    if not has_probes(current):
        return True
    original = float(current[COVERAGE_FIELDS[0]])
    replacement = float(candidate[COVERAGE_FIELDS[0]])
    return replacement > original if coverage_retry else replacement >= original


def _write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def missing_points(run_dir, summary, ranks, factor, *, retry_enabled=True):
    from benchmark_run_report import case_matches, case_records, normalized_dtype

    cases = case_records(run_dir, [])
    keys, missing, decisions = set(), [], []
    with summary.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in KEY_FIELDS)
            if key in keys:
                raise ValueError("duplicate summary key: " + repr(key))
            keys.add(key)
            if row["卡数"] != str(ranks):
                continue
            if any(nonnegative(row.get(field)) is None for field in BASE_FIELDS):
                continue
            point = dict(
                path_type="api",
                operator=row["算子类型"],
                dtype=normalized_dtype(row["数据类型"]),
                bytes=int(row["数据量"]),
                ranks=ranks,
            )
            matches = [
                case
                for case in cases
                if case_matches(case, point, dict(step_factor=factor))
            ]
            if len(matches) != 1 or matches[0].get("status") != "PASS":
                continue
            assessment = quality(row)
            decisions.append(
                dict(
                    key=list(key),
                    initial_quality=assessment,
                    final_quality=assessment,
                    old_would_retry=assessment["legacy_would_retry"],
                    new_would_retry=assessment["needs_retry"],
                    scheduled=retry_enabled and assessment["needs_retry"],
                    legacy_result="not_observed"
                    if assessment["legacy_would_retry"]
                    else "not_required",
                    unobserved_legacy_attempts=list(range(1, MAX_ATTEMPTS + 1))
                    if assessment["legacy_would_retry"]
                    else [],
                    shadow_stop_after_two_no_improvement=None,
                    consecutive_no_improvement=0,
                    stop_reason="retry_disabled"
                    if not retry_enabled and assessment["needs_retry"]
                    else "pending"
                    if assessment["needs_retry"]
                    else "accepted_original",
                )
            )
            if assessment["needs_retry"] and retry_enabled:
                missing.append(
                    ("api", *key, row[BASE_FIELDS[-2]], row[BASE_FIELDS[-1]])
                )
    snapshot = run_dir / "analysis/probe_retry_original.csv"
    snapshot.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(summary, snapshot)
    _write_json(
        run_dir / "ccu_probe_retries.json",
        dict(
            policy=policy.POLICY,
            max_attempts=MAX_ATTEMPTS,
            startup_warmup_policy="retry_child_no_wall_clock_floor",
            minimum_complete_pct=MIN_COMPLETE_PCT,
            normal_complete_pct=policy.NORMAL_COMPLETE_PCT,
            minimum_low_coverage_samples=policy.MIN_LOW_COVERAGE_SAMPLES,
            early_stop_after_two_no_improvement_enabled=False,
            initial_source=dict(
                summary=str(snapshot),
                sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
            ),
            shadow_decisions=decisions,
            attempts=[],
        ),
    )
    return missing


def _point(path, key):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        matches = [
            row
            for row in csv.DictReader(stream)
            if [row[field] for field in KEY_FIELDS] == key
        ]
    if len(matches) != 1:
        raise ValueError("shadow point must identify exactly one summary row")
    return matches[0]


def record_attempt(
    run_dir,
    operator,
    dtype,
    size,
    ranks,
    attempt,
    status,
    candidate_summary,
    elapsed_ns,
):
    """Observe real attempts; two unimproved captures never stop recollection."""
    path = run_dir / "ccu_probe_retries.json"
    history = json.loads(path.read_text(encoding="utf-8"))
    key = [operator, dtype, size, ranks]
    decisions = [item for item in history["shadow_decisions"] if item["key"] == key]
    if len(decisions) != 1:
        raise ValueError("shadow decision must identify exactly one point")
    decision = decisions[0]
    selected = quality(_point(run_dir / "analysis/summary.csv", key))
    previous = decision["final_quality"]
    improved = selected["stages_valid"] and (
        not previous["stages_valid"]
        or selected["complete_samples"] > previous["complete_samples"]
    )
    consecutive = 0 if improved else decision["consecutive_no_improvement"] + 1
    attempt = int(attempt)
    item = dict(
        key=key,
        attempt=attempt,
        status=status,
        elapsed_seconds=int(elapsed_ns) / 1e9,
        selected_quality=selected,
        consecutive_no_improvement=consecutive,
        shadow_early_stop_would_trigger=consecutive >= 2,
        legacy_threshold_met=not selected["legacy_would_retry"],
        candidate_summary=str(candidate_summary),
        candidate_quality=None,
    )
    try:
        item["candidate_quality"] = quality(_point(Path(candidate_summary), key))
    except (OSError, ValueError, KeyError, csv.Error) as error:
        item["candidate_read_error"] = str(error)
    timing_path = Path(candidate_summary).parent.parent / "phase_timings.json"
    item["startup_warmup_exempt"] = True
    item["phase_timings"] = None
    try:
        item["phase_timings"] = json.loads(timing_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        item["phase_timing_error"] = str(error)
    history["attempts"].append(item)
    if consecutive >= 2 and decision["shadow_stop_after_two_no_improvement"] is None:
        decision["shadow_stop_after_two_no_improvement"] = attempt
    decision.update(
        final_quality=selected,
        consecutive_no_improvement=consecutive,
        legacy_result="observed_attempts",
        legacy_recovery_observed=not selected["legacy_would_retry"],
        unobserved_legacy_attempts=list(range(attempt + 1, MAX_ATTEMPTS + 1))
        if selected["legacy_would_retry"]
        else [],
        recovered_after_shadow_stop=bool(
            selected["accepted"]
            and decision["shadow_stop_after_two_no_improvement"] is not None
            and attempt > decision["shadow_stop_after_two_no_improvement"]
        ),
        stop_reason="accepted_retry"
        if selected["accepted"]
        else "attempt_limit"
        if attempt >= MAX_ATTEMPTS
        else "continuing",
    )
    _write_json(path, history)


def mask_summary(source, destination):
    """Publish only accepted probe stages while preserving the raw working CSV."""
    with source.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers, rows = reader.fieldnames, list(reader)
    for row in rows:
        if all(nonnegative(row.get(field)) is not None for field in BASE_FIELDS):
            if not quality(row)["accepted"]:
                for field in PROBE_FIELDS:
                    row[field] = ""
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--step-factor", type=float, required=True)
    parser.add_argument("--retry-enabled", type=int, choices=(0, 1), default=1)
    args = parser.parse_args(argv)
    try:
        points = missing_points(
            args.run_dir,
            args.summary,
            args.ranks,
            args.step_factor,
            retry_enabled=bool(args.retry_enabled),
        )
        args.output.write_text(
            "".join("\t".join(point) + "\n" for point in points), encoding="utf-8"
        )
        return 0
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print("CCU probe retry planning failed: " + str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
