"""Compare the original ping/pong UB_MEM loop and a serialized control."""
from pathlib import Path
import argparse
import csv
import os
import shutil
import socket
import subprocess
if __package__:
    from bench.p0_runner import idle, snapshot, dump, now
    from bench.p0 import require, devices
    from .p1_mte import PAIRS
else:
    from p0_runner import idle, snapshot, dump, now
    from p0 import require, devices
    from p1_mte import PAIRS

ROOT = Path(__file__).resolve().parent
SAMPLE = "asccomm/11_asccomm_ubmem_perf"


def build(modes=("double", "serial")):
    for name in modes:
        tree = ROOT/name
        src = tree/SAMPLE
        shutil.copytree(ROOT/"examples/aicore", tree)
        if name == "serial":
            file = src/"ubmem_perf_kernel.cpp"
            text = file.read_text()
            start = text.index("        load(0U, buf[0]);")
            end = text.index("\n    }", start)
            file.write_text(text[:start]+"""        for (uint64_t tile = 0; tile < tiles; ++tile) {
            load(tile, buf[0]);
            AscendC::SetFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE2_S>(EVENT_ID0);
            store(tile, buf[0]);
            AscendC::SetFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
            AscendC::WaitFlag<AscendC::HardEvent::MTE3_S>(EVENT_ID0);
        }""" + text[end:])
        subprocess.run(["cmake", "-S", src, "-B", tree/"build", "-DCMAKE_ASC_ARCHITECTURES=dav-3510"], check=True)
        subprocess.run(["cmake", "--build", tree/"build", "--parallel", "3"], check=True)


def run(out, ids, wait, repeats, double_first=False):
    out.mkdir(parents=True)
    results = []
    for rep in range(repeats):
        for name in (("serial", "double") if rep % 2 == int(double_first) else ("double", "serial")):
            case = out/f"{rep}-{name}"
            case.mkdir()
            ids = idle(case, [ids] if ids else PAIRS, wait)
            if not ids:
                dump(case/"status.json", {"status":"unavailable"})
                return 3
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                endpoint = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
            cmd = ["timeout", "--kill-after=10s", "120s", str(ROOT/name/"build/ubmem_perf"), endpoint,
                   "-t", "read,write", "--block_dim", "1", "--exponent-range", "15", "20",
                   "--metric", "bw", "--rounds", "40"]
            env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(map(str, ids)))
            dump(case/"command.json", dict(argv=cmd, devices=ids, time=now(), sdk=env["ASCEND_HOME_PATH"]))
            with (case/"stdout.log").open("w") as log:
                rc = subprocess.run(cmd, cwd=case, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            (case/"npu-after.txt").write_text(snapshot())
            (case/"native-exit.txt").write_text(str(rc))
            require(rc == 0 and "RESULT | Example=ubmem_perf | Status=PASS" in (case/"stdout.log").read_text(),
                    "UB_MEM verification failed")
            with (case/"perf_data_rank0.csv").open() as fh:
                rows = list(csv.DictReader(fh))
            require(len(rows)==12 and {(r["api"], int(r["TotalSize/B"])) for r in rows}
                    == {(op, 2**e) for op in ("read","write") for e in range(15,21)}, "incomplete curve")
            for row in rows:
                require(row["metric"]=="bw" and row["rounds"]=="40" and row["block_dim"]=="1"
                        and int(row["cycles"])>0, "bad result")
                results.append(dict(row, schedule=name, repetition=rep, devices=ids))
            dump(out/"results.json", results)
            print(case, len(rows), "pass", flush=True)
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--build", action="store_true")
    p.add_argument("--ids", type=devices)
    p.add_argument("--out", type=Path)
    p.add_argument("--wait", type=int, default=40)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--double-first", action="store_true")
    a = p.parse_args()
    if a.build:
        build()
    else:
        require(a.repeats > 0 and (not a.ids or len(a.ids)==2), "bad pipeline parameters")
        raise SystemExit(run(a.out.resolve(), a.ids, a.wait, a.repeats, a.double_first))
