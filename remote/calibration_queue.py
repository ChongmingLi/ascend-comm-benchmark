"""One serial queue per experiment root. Only a healthy UB group can enter a worker."""
import collections
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from p0 import Job, plan, require
from p0_runner import collect, dump, execute, now, snapshot, topology, usage

ROOT = Path(__file__).resolve().parent
Q = ROOT/"queue-v1"
RUN = Q/"collective"
CSV = ROOT/"09-ccu-alltoall-plan.csv"


def jobs():
    primary = plan(CSV)
    require(len(primary)==105, "unexpected P0 matrix")
    checks = [Job((0,1,2,3),4096,phase="smoke"), Job((0,2,3),6144,phase="smoke")]
    table = [(j.key, j.ids, "ccu", j) for j in checks]
    # Take the planned two-card 256 MiB point first as the earlier resource-check retry.
    first = next(j for j in primary if j.ids==(0,2) and j.size==256<<20 and j.rep==1)
    table.append((first.key, first.ids, "ccu", first))
    for size in (4096,64,512,16384,32768):
        for path in (1,3,2,0):
            table.append((f"mte-{size}-{path}",(0,3),"mte",(size,path)))
        if size==4096:
            table.append(("reverse-pipeline",(0,3),"pipeline",None))
    table.extend((j.key,j.ids,"ccu",j) for j in primary if j!=first)
    require(len({t[0] for t in table})==len(table), "duplicate queue id")
    return table


def child(key):
    _,ids,kind,data = next(t for t in jobs() if t[0]==key)
    if kind=="ccu":
        return execute(ROOT,RUN,data,0)["status"]
    case = Q/key
    args = ["bash","p1_run.sh",kind,"--out",str(case),"--ids","|".join(map(str,ids)),"--wait","0"]
    if kind=="mte":
        args += ["--sizes",str(data[0]),"--paths",str(data[1])]
    else:
        args += ["--double-first","--repeats","1"]
    rc = subprocess.run(args).returncode
    if rc==0:
        return "pass"
    if kind=="pipeline" and rc==3:
        return "unavailable"
    if kind=="mte" and (case/"results.json").exists():
        return json.loads((case/"results.json").read_text())[-1]["status"]
    return "failed"


def main():
    import fcntl
    os.chdir(ROOT)
    Q.mkdir(exist_ok=True)
    lock = (Q/"lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    os.environ.pop("BENCH_SCREENING",None)
    items = jobs()
    RUN.mkdir(exist_ok=True)
    dump(RUN/"jobs.json",[vars(data) for _,_,kind,data in items if kind=="ccu"])
    dump(Q/"plan.json", [dict(id=k,ids=ids,kind=kind) for k,ids,kind,_ in items])
    (Q/"pid").write_text(str(os.getpid()))
    state = Q/"state.json"
    done = json.loads(state.read_text())["done"] if state.exists() else {}
    busy = {}
    def save(status, current=None):
        info = dict(timestamp=now(),pid=os.getpid(),status=status,current=current,
                    healthy_usage=busy,counts=dict(collections.Counter(done.values())),
                    total=len(items),remaining=len(items)-len(done),done=done)
        dump(Q/"state.tmp",info)
        (Q/"state.tmp").replace(state)
    def event(key,result):
        with (Q/"events.jsonl").open("a") as f:
            print(json.dumps([now(),key,result]),file=f)
    while len(done)<len(items):
        if (Q/"STOP").exists():
            save("stopped")
            return
        if shutil.disk_usage(ROOT).free < 10*(1<<30):
            save("waiting_disk")
            time.sleep(120)
            continue
        try:
            busy = usage(snapshot())
            topo = snapshot("-t","topo")
        except (OSError,subprocess.SubprocessError):
            save("waiting_smi")
            time.sleep(60)
            continue
        choices = [t for t in items if t[0] not in done and topology(topo,t[1])
                   and all(busy.get(i,101)<=5 for i in t[1])]
        if not choices:
            save("waiting_devices")
            time.sleep(45)
            continue
        # When all four are free, use the rare full group, then its paired two-card jobs.
        key,ids,kind,data = choices[0]
        folder = (RUN if kind=="ccu" else Q)/key
        if folder.exists():
            save("needs_review",key)
            return
        save("checking_or_running",key)
        event(key,"selected")
        cmd = [sys.executable,"-u",str(Path(__file__).resolve()),key]
        if kind=="ccu":
            cmd = ["bash","-c",'export P0_BACKEND=mc2_ccu_direct; source ./p0_env.sh "$P0_BACKEND" || exit 2; exec "$@"',"queue",*cmd]
        rc = subprocess.run(cmd).returncode
        status = {0:"pass",3:"unavailable",4:"timeout"}.get(rc,"failed")
        event(key,status)
        if status=="unavailable":
            # Reuse the slot only after archiving the unsuccessful preflight.
            earlier = Q/"unavailable"
            earlier.mkdir(exist_ok=True)
            folder.rename(earlier/f"{key}-{time.time_ns()}")
        else:
            done[key]=status
            save("collecting")
            if kind=="ccu":
                collect(RUN)
        save("cooldown")
        time.sleep(30)
    save("finished")


if __name__=="__main__":
    if len(sys.argv)>1:
        if sys.argv[1]=="--plan":
            print(collections.Counter(t[2] for t in jobs()))
        else:
            raise SystemExit({"pass":0,"unavailable":3,"timeout":4}.get(child(sys.argv[1]),1))
    else:
        main()
