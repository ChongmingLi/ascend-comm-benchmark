"""Build the standalone dashboard from the archived benchmark outputs."""
from pathlib import Path
import csv
import json
import re

DIST = Path(__file__).resolve().parents[1]
EXP = DIST / "experiments"
BASE = EXP / "06-leadership-followup" / "raw"
NEW = BASE / "20261229-950pr-gap"
STRICT = EXP / "09-strict-redo" / "tables"
DEGRADED = EXP / "08-degraded-main-sweep" / "tables"
FOLLOW = EXP / "10-report-followup"
SPECIAL = EXP / "08-ccu-a5-degradation" / "raw" / "r0310"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def native(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^\s*\d+\s*\|", line):
            cols = [x.strip() for x in line.split("|")]
            if cols[-1] == "success":
                yield [int(cols[0]), *map(float, (cols[1], cols[3], cols[4], cols[-2]))]


def job(r):
    return [int(r["size"]), int(r["rep"]), *[float(r[k]) for k in ("algBW", "mean_us", "p50_us", "p95_us", "max_us")],
            r.get("run", r["job_id"])]


def build():
    baseline = {}
    for path in sorted(NEW.glob("bw-*/*/stdout.log")):
        engine, operator = path.parent.name.rsplit("-bandwidth", 1)[0].rsplit("-", 1)
        baseline.setdefault(operator, {})[engine] = list(native(path))
    assert len(baseline) == 4 and all(len(pts) == 25 for group in baseline.values() for pts in group.values())
    cold = []
    for r in rows(NEW / "first-hot-summary.csv"):
        match = re.fullmatch(r"(ccu-direct|aicpu-ts)-(all_gather|all_reduce)-(first|hot)-[^-]+-r(\d+)", r["Case"])
        assert match and r["Check"] == "success"
        engine, op, state, rep = match.groups()
        cold.append([engine, op, int(r["Bytes"]), state, int(rep), float(r["Mean"])])
    assert len(cold) == 74

    direct = {}
    for label, path in [("严格", STRICT), ("降级", DEGRADED)]:
        direct[label] = [job(r) for r in rows(path/"jobs.csv") if r["phase"] == "main"]
        assert len(direct[label]) == 48
    startup = {}
    for r in rows(STRICT / "jobs.csv"):
        if r["phase"] in ("startup", "startup_aicpu"):
            startup.setdefault(r["backend"], []).append(job(r))
    assert sorted(map(len, startup.values())) == [12, 14]

    history = {}
    for label, path in [
        ("12-28 a1", BASE / "20261228-950pr-gap" / "bw-20261228-a1"),
        ("12-28 b", BASE / "20261228-950pr-gap" / "bandwidth-20261228b"),
        ("12-29", NEW / "bw-20261229T0201"),
    ]:
        log, = path.glob("ccu-direct-alltoall-bandwidth*/stdout.log")
        history[label] = [x for x in native(log) if x[0] in (64<<20, 128<<20, 256<<20)]

    follow = []
    for r in rows(FOLLOW / "summary.csv"):
        follow.append([int(r["rep"]), int(r["MiB"])<<20, float(r["algBW"]), float(r["p95_us"]),
                       "snapshot_ok" == r["load_status"], r["pre"], r["post"]])
    status_path = FOLLOW / "raw/report-followup-c0Denn/status.tsv"
    statuses = [[int(n) for n in line.split()] for line in status_path.read_text(encoding="utf-8").splitlines()]
    assert len(follow) == 11 and len(statuses) == 15
    prior = []
    for log in SPECIAL.glob("r0310-aclnn-ccu_sched/*/stdout.log"):
        prior += list(native(log))
    assert len(prior) == 3

    endpoints = [[r["operation"], r["src"].replace("HBM","GM")+"→"+r["dst"].replace("HBM","GM"),
                  int(r["size"]), float(r["amortized_us"]), r["run"], float(r["GBps"])]
                 for r in rows(STRICT/"endpoints.csv")]
    pipeline = [[r["api"], r["mode"], int(r["TotalSize/B"]), float(r["SingleCoreTime/us"]), int(r["rep"]),
                 float(r["Bandwidth/GB/s"])] for r in rows(STRICT/"pipeline.csv")]
    ops = [[r["op"], *job(r)] for r in rows(SPECIAL/"r0310-ops-d02/jobs.csv")]
    assert (len(endpoints),len(pipeline),len(ops)) == (40,48,8)

    payload = json.dumps(dict(baseline=baseline, cold=cold, direct=direct, startup=startup, history=history,
                              follow=follow,statuses=statuses,prior=sorted(prior),endpoints=endpoints,
                              pipeline=pipeline,ops=ops), ensure_ascii=False, separators=(",",":"), allow_nan=False)
    template = (DIST/"tools/calibration_charts.template.html").read_text(encoding="utf-8")
    assert template.count("___BENCHMARK_DATA___")==1
    out = DIST/"conclusions/communication-calibration-charts.html"
    out.write_text(template.replace("___BENCHMARK_DATA___", payload.replace("<",r"\u003c")), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    build()
