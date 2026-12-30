"""Run the official MTE worker and check both PE receipts for GM/UB endpoint pairs."""
import argparse
import json
import os
from pathlib import Path
import subprocess

if __package__:
    from bench.p0_runner import idle, snapshot, dump, now
    from bench.p0 import devices, require
else:
    from p0_runner import idle, snapshot, dump, now
    from p0 import devices, require

REV = "c6a1fff90385e044347ff921ec9db1a27c731d27"
PAIRS = [(0, 2), (0, 3), (2, 3), (0, 1), (1, 2), (1, 3)]
ENDPOINTS = [("get", "HBM", "HBM"), ("get", "HBM", "UB"),
             ("put", "HBM", "HBM"), ("put", "UB", "HBM")]


def variant(template, op, src, dst, window):
    require((op, src, dst) in ENDPOINTS and window in (1, 4, 8), "bad MTE path")
    replacements = [
        ('or row["execution"]["cores"] != cores',
         f'or row["execution"]["cores"] != cores or row["execution"]["source_memory"] != "{src}" '
         f'or row["execution"]["destination_memory"] != "{dst}"'),
        ("operation=put\n", f"operation={op}\n"),
        ("--source-memory HBM --destination-memory HBM", f"--source-memory {src} --destination-memory {dst}"),
        ("--ub-size 4096", "--ub-size 32768"),
        ("--window-rounds 1 --completion-every-requested 1", f"--completion-every-requested {window}"),
        ("--measurement-mode latency", "--measurement-mode " + ("latency" if window == 1 else "bandwidth")),
        ('(len(epochs) if phase == "correctness" else 0)', '(1 if phase == "correctness" else 0)'),
        ("--logical-rounds 2 --correctness-window 2", "--logical-rounds 2 --correctness-window 1 --window-rounds 1"),
        ("--warmup-iterations 2 --correctness-epochs 0 --logical-rounds 10 --correctness-window 0",
         f"--warmup-iterations 10 --correctness-epochs 0 --logical-rounds 40 --correctness-window 0 --window-rounds {window}")]
    if "UB" in (src, dst):
        # p2p_host.cpp emits core_offset_bytes only for contiguous GM RMA.
        replacements.extend([
            ('or type(row["execution"].get("core_offset_bytes")) is not int',
             'or "core_offset_bytes" in row["execution"]'),
            ('or row["execution"]["core_offset_bytes"] != core_offset_bytes', 'or core_offset_bytes != 0')])
    for old, new in replacements:
        require(template.count(old) == 1, f"unexpected smoke template: {old}")
        template = template.replace(old, new)
    return template


def run(out, sizes, fixed, wait, windows, paths):
    root = Path(__file__).resolve().parent
    bundled = root/"shmem/examples/benchmark/tests/suite/smoke_p2p_native.sh"
    template = (bundled.read_text() if bundled.is_file() else subprocess.check_output(
        ["git", "-C", os.environ.get("SHMEM_REPO", "/home/benchmark/shmem"),
         "show", REV+":examples/benchmark/tests/suite/smoke_p2p_native.sh"], text=True))
    out.mkdir(parents=True)
    results = []
    for size in sizes:
        require(32 <= size <= 32768 and size % 32 == 0, "UB span invalid")
        for window in windows:
            for key in paths:
                op, src, dst = ENDPOINTS[key]
                case = out/f"{op}-{src}-{dst}-{size}-w{window}"
                case.mkdir()
                script = case/"case.sh"
                script.write_text(variant(template, op, src, dst, window))
                ids = idle(case, [fixed] if fixed else PAIRS, wait)
                status = dict(operation=op, src=src, dst=dst, size=size, window=window,
                              time=now(), devices=ids, sdk=os.environ["ASCEND_HOME_PATH"], source=REV)
                if not ids:
                    status["status"] = "unavailable"
                else:
                    fixed = ids
                    with (case/"launcher.log").open("w") as log:
                        cmd = ["timeout", "--kill-after=10s", "195s", "bash", str(script),
                               str(root/"mte/bin/shmem_benchmark"), *map(str, ids), str(case/"raw"),
                               "--backend", "mte", "--size", str(size)]
                        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
                    (case/"npu-after.txt").write_text(snapshot())
                    status.update(status="failed", rc=rc)
                    if rc == 0:
                        data = (case/"raw/measurement.rank0.log").read_text()
                        row, = [json.loads(s.split(" ", 1)[1]) for s in data.splitlines() if s.startswith("BENCH_RESULT ")]
                        t, e = row["timing"], row["execution"]
                        require((e["source_memory"], e["destination_memory"], e["ub_size_bytes"],
                                 e["schedule"]["window_rounds"], e["schedule"]["logical_rounds"])
                                == (src, dst, 32768, window, 40), "wrong worker schedule")
                        us = t["total_cycles"] * 1e6/t["frequency_hz"]/40
                        status.update(status="pass", amortized_us=us, GBps=size/us/1000)
                print(status, flush=True)
                results.append(status)
                dump(out/"results.json", results)
                if status["status"] != "pass":
                    return 1
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[4096, 64, 512, 16384, 32768])
    p.add_argument("--windows", type=int, nargs="+", default=[1])
    p.add_argument("--paths", type=int, choices=range(4), nargs="+", default=list(range(4)),
                   help="0: Get GM-GM, 1: Get GM-UB, 2: Put GM-GM, 3: Put UB-GM")
    p.add_argument("--ids", type=devices)
    p.add_argument("--wait", type=int, default=30)
    a = p.parse_args()
    require(not a.ids or len(a.ids) == 2, "MTE requires two devices")
    os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)  # worker --fnpu uses physical IDs
    raise SystemExit(run(a.out.resolve(), a.sizes, a.ids, a.wait, a.windows, a.paths))
