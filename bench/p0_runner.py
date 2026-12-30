"""Run next to the isolated build, or use plan/replay locally."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shlex
import subprocess
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from .p0 import CCU, Job, MIB, devices, native, paired_ratios, plan, require, validate
else:
    from p0 import CCU, Job, MIB, devices, native, paired_ratios, plan, require, validate


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def snapshot(*args):
    return subprocess.check_output(["npu-smi", "info", *args], text=True, timeout=20)


def topology(text, ids):
    header = []
    links = {}
    for line in text.splitlines():
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "NPU0" and "NPU1" in fields:
            header = fields
        elif fields[0].startswith("NPU"):
            links[fields[0]] = dict(zip(header, fields[1:]))
    return all(links.get(f"NPU{i}", {}).get(f"NPU{j}") == "UB"
               for i in ids for j in ids if i != j)


def cards(text):
    """Every Ascend950PR row as id -> (health, utilisation). Alarm cards are kept."""
    active, result = None, {}
    for line in text.splitlines():
        row = [s.strip() for s in line.split("|")]
        if len(row) != 6:
            continue
        if row[1].isdigit():
            active = (int(row[1]), row[3]) if row[2] == "Ascend950PR" else None
        elif active is not None and not row[1] and ":" in row[3]:
            tokens = row[4].split()
            if tokens and tokens[0].isdigit():
                result[active[0]] = (active[1], int(tokens[0]))
            active = None
    return result


def usage(text):
    """Healthy cards only, as the archived snapshots and the offline review expect."""
    return {i: u for i, (h, u) in cards(text).items() if h == "OK"}


def gate():
    """Window policy from the environment. Unset keeps the calibration gate.

    BENCH_GATE=degraded accepts cards whose health is not OK. BENCH_GATE_MAX_USAGE
    and BENCH_GATE_CONSECUTIVE override the 5% / three-snapshot defaults. Degraded
    windows are labelled scope=degraded, which paired_ratios never admits.
    """
    screening = os.environ.get("BENCH_SCREENING") == "1"
    degraded = os.environ.get("BENCH_GATE") == "degraded"
    return dict(consecutive=1 if screening else int(os.environ.get("BENCH_GATE_CONSECUTIVE", "3")),
                max_usage_pct=int(os.environ.get("BENCH_GATE_MAX_USAGE", "5")),
                health="any" if degraded else "OK",
                scope="screening" if screening else ("degraded" if degraded else "calibration"))


def ready(state, ids, policy):
    return all(i in state and state[i][1] <= policy["max_usage_pct"]
               and (policy["health"] == "any" or state[i][0] == "OK") for i in ids)


def now():
    return datetime.now(timezone.utc).isoformat()


def idle(out, choices, seconds):
    # Short-window diagnostics and degraded windows stay separate from calibration.
    policy = gate()
    needed = policy["consecutive"]
    dump(out/"gate.json", policy)
    topo = snapshot("-t", "topo")
    (out/"topology.txt").write_text(topo)
    valid = [ids for ids in choices if topology(topo, ids)]
    require(valid, "no verified UB topology")
    deadline = time.monotonic()+seconds
    recent = []
    with (out/"availability.jsonl").open("a") as log:
        while True:
            text = snapshot()
            recent = (recent + [cards(text)])[-needed:]
            print(json.dumps([now(), recent[-1]]), file=log, flush=True)
            (out/"npu-before.txt").write_text(text)
            if len(recent) >= needed:
                for ids in valid:
                    if all(ready(s, ids, policy) for s in recent):
                        return ids
                if time.monotonic() >= deadline:
                    return None
            time.sleep(1)


def execute(root, run, job, wait, prechecked=False):
    out = run/job.key
    out.mkdir()
    status = {"id": job.key, "start": now(), "status": "failed"}
    dump(out/"job.json", asdict(job))
    try:
        require(job.backend == os.environ["P0_BACKEND"], "wrong SDK environment")
        mpi = Path(os.environ["MPI_HOME"]).resolve()
        binary = root/job.binary
        status["sha256"] = hashlib.sha256(binary.read_bytes()).hexdigest()
        status["sdk"] = os.environ["ASCEND_HOME_PATH"]
        status["source"] = (root/"source/source.commit").read_text().strip()
        deps = subprocess.check_output(["ldd", str(binary)], text=True)
        (out/"ldd.txt").write_text(deps)
        require(str(mpi/"lib/libmpi") in deps and "not found" not in deps, "bad runtime dependencies")
        env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=job.visible, HCCL_TEST_PROFILING="0")
        env.pop("HCCL_TEST_USE_DEVS", None)
        cmd = job.command(root, mpi, out)
        (out/"command.txt").write_text(f"ASCEND_RT_VISIBLE_DEVICES={job.visible} "+shlex.join(cmd)+"\n")
        if prechecked:
            for name in ("topology.txt", "npu-before.txt", "availability.jsonl", "gate.json"):
                (out/name).write_bytes((run/name).read_bytes())
        if not prechecked and not idle(out, [job.ids], wait):
            status["status"] = "unavailable"
        else:
            with (out/"stdout.log").open("wb") as log:
                timeout = [] if os.environ.get("A5_STANDALONE") == "1" else ["timeout", "--kill-after=15s", "210s"]
                rc = subprocess.run([*timeout, *cmd], env=env,
                                    cwd=out, stdout=log, stderr=subprocess.STDOUT).returncode
            (out/"native-exit.txt").write_text(str(rc)+"\n")
            (out/"npu-after.txt").write_text(snapshot())
            if rc in (124, 137):
                status["status"] = "timeout"
            elif rc:
                lines = (out/"stdout.log").read_text(encoding="utf-8", errors="replace").splitlines()
                status["exit_code"] = rc
                status["error"] = next((line for line in lines if any(
                    marker in line.lower() for marker in ("failed", "rejected", "insufficient", "error"))),
                    f"native exit {rc}")
            else:
                summary, rounds = validate(job, out)
                dump(out/"rounds.json", rounds)
                summary.update(binary_sha256=status["sha256"], sdk=status["sdk"], source=status["source"])
                dump(out/"summary.json", summary)
                status["status"] = "pass"
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        status["error"] = str(exc)
    status["end"] = now()
    dump(out/"status.json", status)
    print(job.key, status["status"], status.get("error", ""), flush=True)
    return status


def collect(run):
    summaries, statuses, seen = [], [], set()
    for data in json.loads((run/"jobs.json").read_text()):
        job = Job(**{**data, "ids": tuple(data["ids"])})
        require(job.key not in seen, "duplicate job in manifest")
        seen.add(job.key)
        out = run/job.key
        status = (json.loads((out/"status.json").read_text()) if (out/"status.json").exists()
                  else {"id": job.key, "status": "not_started"})
        if status["status"] == "pass":
            require(status["id"] == job.key, "wrong job")
            summary, _ = validate(job, out)
            summary.update(binary_sha256=status["sha256"], sdk=status["sdk"], source=status["source"])
            gate = out/"gate.json"
            summary["gate_scope"] = json.loads(gate.read_text())["scope"] if gate.exists() else "legacy"
            summaries.append(summary)
        statuses.append(status)
    dump(run/"status.json", statuses)
    dump(run/"paired_ratios.json", paired_ratios(summaries))
    if summaries:
        with (run/"jobs.csv").open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
    print(f"validated={len(summaries)}/{len(statuses)}")
    return 0 if summaries and len(summaries) == len(statuses) else 1


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["plan", "run", "smoke", "collect", "replay"])
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=950)
    parser.add_argument("--wait", type=int, default=10)
    parser.add_argument("--ids", type=devices)
    parser.add_argument("--rep", type=int)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--log", type=Path)
    sizes_opt = parser.add_mutually_exclusive_group()
    sizes_opt.add_argument("--large", action="store_true")
    sizes_opt.add_argument("--sizes", type=int, nargs="+", help="smoke only, explicit FP16 logical bytes")
    a = parser.parse_args(argv)
    if (a.sizes or a.large) and a.action != "smoke":
        parser.error("--large and --sizes are for smoke only")
    if a.action in ("smoke", "run", "collect") and not a.out:
        parser.error("--out is required")
    if a.action == "replay" and not a.log:
        parser.error("--log is required")
    if a.wait < 0:
        parser.error("--wait must be nonnegative")
    if a.action == "replay":
        print(json.dumps(native(a.log.read_text(encoding="utf-8")), indent=2))
        return 0
    if a.action == "collect":
        return collect(a.out)
    if a.action in ("plan", "run"):
        require(os.environ.get("BENCH_SCREENING") != "1" or a.action == "plan",
                "single-snapshot screening is restricted to smoke tests")
        if not a.plan:
            parser.error("--plan is required")
        jobs = [j for j in plan(a.plan, a.seed) if (a.ids is None or j.ids == a.ids)
                and (a.rep is None or j.rep == a.rep)]
        require(jobs, "empty selection")
        if a.action == "plan":
            if a.out:
                with a.out.open("x", encoding="utf-8") as fh:
                    json.dump([asdict(j) for j in jobs], fh, indent=2)
            print(len(jobs), "jobs", sum(len(j.ids)*j.iters for j in jobs), "rank samples")
            return 0
    root = a.root.resolve()
    run = a.out.resolve()
    backend = os.environ["P0_BACKEND"]
    run.mkdir(parents=True)
    dump(run/"invocation.json", dict(seed=a.seed, backend=backend, start=now(), wait=a.wait,
                                    plan_sha256=hashlib.sha256(a.plan.read_bytes()).hexdigest() if a.plan else None))
    if a.action == "smoke":
        ids = idle(run, [a.ids] if a.ids else [(0, 2), (0, 3), (2, 3), (0, 1), (1, 2), (1, 3)], a.wait)
        if not ids:
            dump(run/"status.json", [{"status":"unavailable"}])
            print("no idle group")
            return 3
        # Three ranks need aligned per-peer chunks even for smoke cases.
        sizes = ([6144, 48*MIB, 96*MIB, 192*MIB] if len(ids)==3
                 else [4096, 64*MIB, 128*MIB, 256*MIB])
        if not a.large:
            sizes = sizes[:1]
        if a.sizes:
            sizes = list(dict.fromkeys(a.sizes))
        jobs = [Job(ids, size, backend=backend, phase="smoke") for size in sizes]
    require(all(j.backend == backend for j in jobs), "select one backend per invocation")
    dump(run/"jobs.json", [asdict(j) for j in jobs])
    for index, job in enumerate(jobs):
        result = execute(root, run, job, a.wait, prechecked=a.action == "smoke" and index == 0)
        if result["status"] in ("failed", "timeout") or (
                a.action == "smoke" and result["status"] != "pass"):
            break
    return collect(run)


if __name__ == "__main__":
    raise SystemExit(main())
