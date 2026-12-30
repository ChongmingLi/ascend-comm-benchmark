"""Serial, resumable plan execution on a single host."""
import hashlib, json, os, platform, sys
from pathlib import Path
from p0 import plan, require, validate
from p0_runner import execute, collect, dump, topology, usage

root = Path.cwd()
action = sys.argv[1]
if action == "inspect":
    t = Path("logs/topology.txt").read_text()
    u = usage(Path("logs/before.txt").read_text())
    for ids in [(0,2),(0,3),(0,2,3),(0,1,2,3)]:
        print(ids, "UB:", topology(t,ids), "healthy usage %:",[u.get(i,"missing/Alarm") for i in ids])
    sys.exit(0)
if action == "plans":
    for path in sorted(root.glob("*.csv")):
        jobs = plan(path)
        print(path.name, len(jobs), "jobs", sum(len(j.ids)*j.iters for j in jobs),"rank samples")
    sys.exit(0)

backend = os.environ["P0_BACKEND"]
path = root/("09-ccu-alltoall-plan.csv" if action=="main" else f"{backend}-{action}.csv")
jobs = plan(path)
require(all(j.backend==backend for j in jobs), "backend mismatch")
run = root/"raw"/(backend+"-"+action)
run.mkdir(exist_ok=True)
identity = dict(host=platform.node(), sdk=os.environ["ASCEND_HOME_PATH"], seed=950,
                plan=hashlib.sha256(path.read_bytes()).hexdigest(),
                hashes={p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in {j.binary for j in jobs}})
if (run/"identity.json").exists():
    require(json.loads((run/"identity.json").read_text())==identity,"changed host/SDK/plan/binary: start in a fresh directory")
else:
    dump(run/"identity.json",identity)
dump(run/"jobs.json",[vars(j) for j in jobs])
retry = "--retry" in sys.argv
for job in jobs:
    folder = run/job.key
    if folder.exists():
        s = folder/"status.json"
        state = json.loads(s.read_text())["status"] if s.exists() else "interrupted"
        if state=="pass":
            validate(job,folder)
            continue
        if not retry:
            continue
        old = root/"earlier"/run.name
        old.mkdir(parents=True,exist_ok=True)
        k=1
        while (old/f"{job.key}-{k}").exists():
            k+=1
        folder.rename(old/f"{job.key}-{k}")
    result = execute(root,run,job,int(os.environ.get("WAIT","45")))
    if result["status"]!="pass":
        break
sys.exit(collect(run))
