#!/usr/bin/env python3
"""Paired ratios and a compact table for a p0 run directory.

Reads only artefacts written by the harness (per-job summary.json). Nothing is
inferred: a missing point is reported as missing, never interpolated.

usage: pair_ratios.py RUN_DIR [RUN_DIR ...] [--json OUT.json]
"""
import json
import random
import statistics
import sys
from pathlib import Path

MIB = 1 << 20
TARGETS = (128 * MIB, 256 * MIB)
BASELINE = 64 * MIB


def summaries(roots):
    out = []
    for root in roots:
        for path in sorted(Path(root).glob("*/summary.json")):
            try:
                out.append(json.loads(path.read_text()))
            except (OSError, ValueError):
                continue
    return out


def group_key(s):
    return (tuple(s.get("ids", ())), s.get("op"), s.get("backend"), s.get("phase"),
            s.get("warmup"), s.get("iters"), s.get("binary_sha256"), s.get("sdk"))


def paired(rows, scope):
    groups = {}
    for s in rows:
        if scope and s.get("gate_scope") != scope:
            continue
        groups.setdefault(group_key(s), {}).setdefault(int(s["rep"]), {})[int(s["size"])] = s
    result = []
    for key, reps in sorted(groups.items(), key=lambda kv: str(kv[0])):
        for size in TARGETS:
            pairs = {rep: pts[size]["algBW"] / pts[BASELINE]["algBW"]
                     for rep, pts in sorted(reps.items())
                     if size in pts and BASELINE in pts}
            values = list(pairs.values())
            entry = dict(ids=list(key[0]), op=key[1], backend=key[2], phase=key[3],
                         warmup=key[4], iters=key[5], binary_sha256=key[6], sdk=key[7],
                         numerator_bytes=size, baseline_bytes=BASELINE,
                         pairs=len(values), paired_ratios=pairs,
                         median_ratio=statistics.median(values) if values else None,
                         ci95=None)
            if len(values) >= 6:
                rng = random.Random(950)
                draws = sorted(statistics.median(rng.choices(values, k=len(values)))
                               for _ in range(10000))
                entry["ci95"] = [draws[249], draws[9749]]
                entry["verdict"] = ("reproduced" if draws[9749] < 1.0 else "uncertain")
            else:
                entry["verdict"] = "insufficient_pairs"
            result.append(entry)
    return result


def table(rows, scope):
    lines = ["ids,op,backend,phase,size_bytes,n_reps,mean_us,p50_us,p95_us,algBW_GBps,gate_scopes"]
    buckets = {}
    for s in rows:
        if scope and s.get("gate_scope") != scope:
            continue
        key = (tuple(s.get("ids", ())), s.get("op"), s.get("backend"), s.get("phase"), int(s["size"]))
        buckets.setdefault(key, []).append(s)
    for key, items in sorted(buckets.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][4])):
        mean = statistics.mean(x["mean_us"] for x in items)
        p50 = statistics.median(x["p50_us"] for x in items)
        p95 = statistics.median(x["p95_us"] for x in items)
        bw = statistics.mean(x["algBW"] for x in items)
        scopes = ",".join(sorted({str(x.get("gate_scope")) for x in items}))
        lines.append("%s,%s,%s,%s,%d,%d,%.3f,%.3f,%.3f,%.4f,%s" % (
            "|".join(map(str, key[0])), key[1], key[2], key[3], key[4], len(items),
            mean, p50, p95, bw, scopes))
    return "\n".join(lines)


def main(argv):
    args = [a for a in argv if not a.startswith("--")]
    out_json = None
    if "--json" in argv:
        out_json = Path(argv[argv.index("--json") + 1])
        args = [a for a in args if a != str(out_json)]
    rows = summaries(args)
    if not rows:
        print("no summary.json found", file=sys.stderr)
        return 2
    result = dict(runs=[str(a) for a in args], summaries=len(rows),
                  calibration=paired(rows, "calibration"),
                  all_scopes=paired(rows, None))
    print(table(rows, None))
    print()
    print(json.dumps(result["calibration"], indent=2, ensure_ascii=False))
    if out_json:
        out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))