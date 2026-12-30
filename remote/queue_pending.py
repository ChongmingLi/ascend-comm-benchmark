"""Queue the calibration batches on the experiment host.

Only calls the existing entry points (p0_run.sh, p1_run.sh) and never rewrites an
existing output directory: a batch that ends without a clean window is retried in a
new directory with the next attempt suffix.

A batch is the smallest unit the harness can select: one physical card set and one
independent repeat. The window policy comes from p0_runner.gate(), so this queue and
the harness always agree. BENCH_SCREENING is never set; without BENCH_GATE the queue
uses the calibration gate (three consecutive healthy snapshots at <=5% utilisation).

Batches are ordered so that everything the healthy pair can run comes first, then the
endpoint and pipeline work, and last the batches that need the other cards. A card set
whose batch fails natively is blocked for the rest of the queue, so an unhealthy card
costs one attempt per card set instead of one per batch.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from p0 import CCU, require  # noqa: E402
from p0_runner import cards, gate, ready, snapshot  # noqa: E402

SEED = 950
PREFIX = os.environ.get("QUEUE_PREFIX", "q")
GAP = int(os.environ.get("QUEUE_GAP", "30"))
HOURS = float(os.environ.get("QUEUE_HOURS", "12"))
MAX_ATTEMPTS = int(os.environ.get("QUEUE_ATTEMPTS", "2"))
HARNESS_WAIT = int(os.environ.get("QUEUE_HARNESS_WAIT", "600"))
MTE_PASSES = int(os.environ.get("QUEUE_MTE_PASSES", "2"))
DEADLINE = time.monotonic() + HOURS * 3600

# Ordered by priority. The first plan is the redo of the main sweep, the next two add
# the small-size startup points that the main plan does not cover.
PLANS = ["09-ccu-alltoall-plan.csv", "10-ccu-startup-plan.csv", "11-aicpu-startup-plan.csv"]

MTE_SIZES = [4096, 64, 512, 16384, 32768]
MTE_WINDOWS = [1]
MTE_PATHS = [1, 3, 2, 0]  # UB endpoints first, the GM->GM control last
PIPE_REPEATS = 2


def log(*parts):
    print(time.strftime("%Y-%m-%dT%H:%M:%S%z"), *parts, flush=True)


def probe(sets, tries=60, pause=1):
    """Card sets that satisfy the active gate for the required number of snapshots.

    The pause matches the harness, which samples once per second. A coarser probe
    misses the short idle windows this host actually offers.
    """
    policy = gate()
    need = policy["consecutive"]
    counts = {s: 0 for s in sets}
    for _ in range(tries):
        try:
            current = cards(snapshot())
        except (subprocess.SubprocessError, OSError) as exc:
            log("npu-smi failed", exc)
            current = {}
        for ids in sets:
            counts[ids] = counts[ids] + 1 if ready(current, ids, policy) else 0
        if all(v >= need for v in counts.values()):
            break
        time.sleep(pause)
    return {ids for ids, v in counts.items() if v >= need}


def p0_groups(path):
    """Group a plan into (ids, rep, backend) selections with their job counts."""
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            ids = tuple(int(x) for x in row["devices_in_rank_order"].split("|"))
            for rep in range(1, int(row["independent_jobs"]) + 1):
                key = (ids, rep, row["backend"])
                entry = groups.setdefault(key, dict(phase=row["phase"], count=0))
                require(entry["phase"] == row["phase"],
                        f"{path.name}: {key} spans phases {entry['phase']} and {row['phase']}")
                entry["count"] += 1
    return [(ids, rep, backend, g["phase"], g["count"]) for key, g in groups.items()
            for ids, rep, backend in [key]]


def batch_list():
    """Batches in priority order. Healthy-pair work first, other cards last."""
    healthy, other = [], []
    for plan in PLANS:
        path = ROOT / plan
        if not path.is_file():
            log("missing plan", plan)
            continue
        for ids, rep, backend, phase, count in p0_groups(path):
            batch = dict(kind="p0", name=f"{phase}-d{''.join(map(str, ids))}-r{rep}", ids=ids, rep=rep,
                         expect=count, plan=plan, backend=backend)
            (healthy if ids == (0, 2) else other).append(batch)
    for number in range(1, MTE_PASSES + 1):
        healthy.append(dict(kind="mte", name=f"mte-d02-p{number}", ids=(0, 2),
                            expect=len(MTE_SIZES) * len(MTE_WINDOWS) * len(MTE_PATHS)))
    healthy.append(dict(kind="pipe", name="pipe-d02", ids=(0, 2), repeats=PIPE_REPEATS,
                        expect=PIPE_REPEATS * 2 * 12))
    other.append(dict(kind="smoke3", name="smoke-three", ids=(0, 2, 3)))
    ordered = healthy + other
    for index, batch in enumerate(ordered):
        batch["order"] = index
    return ordered


def attempts(name):
    return sorted(ROOT.glob(f"{PREFIX}-{name}-a*"))


def next_attempt(name):
    used = {p.name for p in attempts(name)}
    n = 1
    while f"{PREFIX}-{name}-a{n}" in used:
        n += 1
    return ROOT / f"{PREFIX}-{name}-a{n}"


def verdict(batch, out):
    """Return (state, detail). state is complete, retry, blocked or review.

    blocked means the card set itself refused the work, so no later batch should try
    it again. review means the archive needs a human look but the cards may be fine.
    """
    if batch["kind"] in ("p0", "smoke3"):
        path = out / "status.json"
        if not path.is_file():
            return "retry", "no status.json"
        try:
            rows = json.loads(path.read_text())
        except json.JSONDecodeError as exc:
            return "review", f"unreadable status.json: {exc}"
        states = [r.get("status") for r in rows]
        if batch["kind"] == "smoke3":
            return ("complete", "pass") if states and all(s == "pass" for s in states) \
                else ("retry", ",".join(map(str, states)))
        if len(rows) != batch["expect"]:
            return "review", f"{len(rows)} jobs, expected {batch['expect']}"
        if all(s == "pass" for s in states):
            return "complete", "pass"
        missing = ",".join(sorted({s for s in states if s != "pass"}))
        if any(s in ("failed", "timeout") for s in states):
            # No job survived: the card set itself is unusable. Some jobs survived:
            # the failure belongs to that size, so the cards stay available.
            return ("blocked" if "pass" not in states else "review"), "native failure: " + missing
        return "retry", "missing: " + missing
    path = out / "results.json"
    if not path.is_file():
        return "retry", "no results.json"
    try:
        rows = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        return "review", f"unreadable results.json: {exc}"
    if batch["kind"] == "mte":
        states = [r.get("status") for r in rows]
        if any(s == "failed" for s in states):
            return ("blocked" if "pass" not in states else "review"), \
                "endpoint failed: " + ",".join(sorted({s for s in states if s != "pass"}))
        if len(rows) != batch["expect"] or any(s != "pass" for s in states):
            return "retry", f"{len(rows)}/{batch['expect']} endpoint points"
        return "complete", "pass"
    # A partial pipeline sweep means a case started and did not verify.
    if len(rows) != batch["expect"]:
        return "review", f"{len(rows)} rows, expected {batch['expect']}"
    return "complete", "pass"


def command(batch, out):
    name = out.name
    ids = "|".join(map(str, batch["ids"]))
    if batch["kind"] == "p0":
        return ["bash", "p0_run.sh", batch["backend"], "run", "--plan", batch["plan"], "--seed", str(SEED),
                "--ids", ids, "--rep", str(batch["rep"]), "--wait", str(HARNESS_WAIT), "--out", name]
    if batch["kind"] == "smoke3":
        return ["bash", "p0_run.sh", CCU, "smoke", "--ids", ids,
                "--wait", str(HARNESS_WAIT), "--out", name]
    if batch["kind"] == "mte":
        return ["bash", "p1_run.sh", "mte", "--out", name, "--ids", ids,
                "--sizes", *map(str, MTE_SIZES), "--windows", *map(str, MTE_WINDOWS),
                "--paths", *map(str, MTE_PATHS), "--wait", str(HARNESS_WAIT)]
    return ["bash", "p1_run.sh", "pipeline", "--out", name, "--ids", ids,
            "--repeats", str(batch["repeats"]), "--wait", str(HARNESS_WAIT)]


def write_status(pending, review, done, blocked):
    (ROOT / f"{PREFIX}-queue-status.json").write_text(json.dumps(dict(
        time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), gate=gate(), prefix=PREFIX, pending=pending,
        review=review, done=done, blocked_card_sets=[list(ids) for ids in sorted(blocked)]),
        indent=2) + "\n")


def main():
    os.environ.pop("BENCH_SCREENING", None)
    log("gate", gate(), "prefix", PREFIX, "plans", PLANS, "mte_passes", MTE_PASSES)
    pending = batch_list()
    log("batches", len(pending), [b["name"] for b in pending])
    review, done, blocked = {}, {}, set()
    while pending and time.monotonic() < DEADLINE:
        wanted = {b["ids"] for b in pending if b["ids"] not in blocked}
        open_sets = probe(wanted)
        log("round", "open", sorted(open_sets), "pending", len(pending), "blocked", sorted(blocked))
        remaining = []
        for batch in sorted(pending, key=lambda b: b["order"]):
            known = [(p, verdict(batch, p)) for p in attempts(batch["name"])]
            if any(state == "complete" for _, (state, _) in known):
                done[batch["name"]] = "complete"
                continue
            if len(known) >= MAX_ATTEMPTS or any(state in ("review", "blocked") for _, (state, _) in known):
                review[batch["name"]] = "; ".join(f"{p.name}: {detail}" for p, (_, detail) in known)
                blocked.update(batch["ids"] for _, (state, _) in known if state == "blocked")
                continue
            if batch["ids"] in blocked:
                review[batch["name"]] = "card set blocked by an earlier native failure"
                continue
            if batch["ids"] not in open_sets:
                remaining.append(batch)
                continue
            out = next_attempt(batch["name"])
            cmd = command(batch, out)
            log("start", batch["name"], out.name, " ".join(cmd))
            rc = subprocess.run(cmd, cwd=ROOT).returncode
            state, detail = verdict(batch, out)
            log("end", batch["name"], out.name, "rc", rc, state, detail)
            if state == "complete":
                done[batch["name"]] = out.name
            elif state == "blocked":
                review[batch["name"]] = f"{out.name}: {detail}"
                blocked.add(batch["ids"])
            elif state == "review":
                review[batch["name"]] = f"{out.name}: {detail}"
            else:
                remaining.append(batch)
            write_status(sorted(b["name"] for b in remaining), review, done, blocked)
            open_sets = probe({b["ids"] for b in remaining if b["ids"] not in blocked}, tries=30, pause=1)
            time.sleep(5)
        pending = remaining
        write_status(sorted(b["name"] for b in pending), review, done, blocked)
        if pending:
            time.sleep(GAP)
    write_status(sorted(b["name"] for b in pending), review, done, blocked)
    log("finished", "pending", [b["name"] for b in pending], "review", sorted(review),
        "blocked", sorted(blocked), "done", sorted(done))
    return 0 if not pending and not review else 1


if __name__ == "__main__":
    raise SystemExit(main())