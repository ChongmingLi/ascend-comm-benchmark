"""Regenerate flat, evidence-linked tables from an offline P0/P1 archive."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

from .p0 import Job, require, validate


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def scope(case):
    return read(case/"gate.json")["scope"] if (case/"gate.json").is_file() else "legacy_smoke"


def review(raw: Path, out: Path):
    out.mkdir(parents=True, exist_ok=True)
    jobs, steps, endpoints, pipeline, statuses = [], [], [], [], []
    for run in sorted(raw.iterdir()):
        if (run/"jobs.json").exists():
            for obj in read(run/"jobs.json"):
                j = Job(**{**obj, "ids": tuple(obj["ids"])})
                case = run/j.key
                st = read(case/"status.json") if (case/"status.json").exists() else {"status":"not_started"}
                statuses.append(dict(run=run.name, id=j.key, status=st["status"], detail=st.get("error","")))
                if st["status"] != "pass":
                    continue
                require(st["id"] == j.key, "job mismatch")
                summary, rounds = validate(j, case)
                summary.update(run=run.name, scope=scope(case), sdk=st["sdk"],
                               sha256=st["sha256"], revision=st["source"], evidence=case.relative_to(raw).as_posix())
                jobs.append(summary)
                for row in rounds:
                    steps.append(dict(run=run.name, id=j.key, devices=j.visible, **row))
        elif (run/"status.json").exists():
            statuses.append(dict(run=run.name, id="", status=read(run/"status.json")[0]["status"],detail=""))
        if (run/"results.json").exists() and list(run.glob("*-HBM-*")):
            for item in read(run/"results.json"):
                op, src, dst, size, window = (item[k] for k in ("operation","src","dst","size","window"))
                case = run/f"{op}-{src}-{dst}-{size}-w{window}"
                statuses.append(dict(run=run.name, id=case.name, status=item["status"], detail=item.get("rc","")))
                if item["status"] != "pass":
                    continue
                require(item["rc"] == 0, "MTE exit")
                for phase in ("correctness","measurement"):
                    for r in range(2):
                        log = case/"raw"/f"{phase}.rank{r}.log"
                        require(log.with_suffix(".rc").read_text().strip()=="0", "PE exit")
                        lines = log.read_text().splitlines()
                        values = [json.loads(s.split(" ",1)[1]) for s in lines if s.startswith("BENCH_RESULT ")]
                        require([v["epoch"] for v in values] == ([0,1] if phase=="correctness" else [None]),
                                "MTE epoch count")
                        for v in values:
                            validation, e = v["validation"], v["execution"]
                            require((v["status"],v["phase"],v["rank"],v["operation"],v["size_bytes"],
                                     e["source_memory"],e["destination_memory"],validation["failures"])
                                    == ("pass",phase,r,op,size,src,dst,0), "MTE receipt")
                            require(validation["checked_bytes"] == (size if r == int(op=="put") else 0),
                                    "MTE checked bytes")
                            if phase=="measurement" and r==0:
                                t = v["timing"]
                                require(e["schedule"]["window_rounds"]==window, "MTE window")
                                duration = t["total_cycles"]*1e6/t["frequency_hz"]/e["schedule"]["logical_rounds"]
                                require(math.isclose(duration,item["amortized_us"]), "MTE time")
                endpoints.append(dict(run=run.name, scope=scope(case), **item, evidence=case.relative_to(raw).as_posix()))
        for marker in sorted(run.glob("[0-9]*-*/status.json")):
            statuses.append(dict(run=run.name, id=marker.parent.name, status=read(marker)["status"], detail=""))
        for file in sorted(run.glob("*/perf_data_rank0.csv")):
            case = file.parent
            rep, mode = case.name.split("-")
            cmd = read(case/"command.json")
            require((case/"native-exit.txt").read_text().strip()=="0" and
                    "RESULT | Example=ubmem_perf | Status=PASS" in (case/"stdout.log").read_text(), "pipeline exit")
            with file.open(newline="") as fh:
                rows = list(csv.DictReader(fh))
            require(len(rows)==12 and {(r["api"],int(r["TotalSize/B"])) for r in rows}
                    == {(op,2**i) for op in ("read","write") for i in range(15,21)}, "incomplete curve")
            statuses.append(dict(run=run.name, id=case.name, status="pass", detail=""))
            for r in rows:
                us = int(r["cycles"])/int(r["rounds"])/1000
                require(math.isclose(us,float(r["SingleCoreTime/us"]),abs_tol=1e-6), "cycle conversion")
                pipeline.append(dict(run=run.name, scope=scope(case), rep=rep, mode=mode, devices=cmd["devices"],
                                     sdk=cmd["sdk"], **r, evidence=file.relative_to(raw).as_posix()))
    for name, rows in (("jobs",jobs),("iterations",steps),("status",statuses),("endpoints",endpoints),
                       ("pipeline",pipeline)):
        table(out/(name+".csv"),rows)
        print(name,len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    review(a.raw, a.out)
