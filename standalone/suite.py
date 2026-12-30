"""Unattended single-host A5 calibration. The control process never loads an SDK."""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import time

from matrix import matrix
from p0 import Job, OPS, REDUCE_SCATTER, devices
from p0_runner import cards, dump, idle, now, ready, snapshot, topology, execute
from p1_mte import ENDPOINTS, variant

KIT = Path(__file__).resolve().parent
BACKEND = KIT/"backend.sh"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def atomic(path, payload):
    temp = path.with_suffix(".tmp")
    dump(temp, payload)
    temp.replace(path)


def capture(path, cmd, limit, env=None, cwd=None):
    """Bound a job including children. All output stays in the job's directory."""
    with path.open("wb") as log:
        print(shlex.join(map(str, cmd)), file=sys.stderr, flush=True)
        with subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                              stderr=subprocess.STDOUT, start_new_session=True) as proc:
            try:
                return proc.wait(timeout=limit)
            except BaseException as exc:
                for s in (signal.SIGTERM, signal.SIGKILL):
                    try:
                        os.killpg(proc.pid, s)
                    except ProcessLookupError:
                        break
                    if s == signal.SIGTERM:
                        time.sleep(3)
                proc.wait()
                if isinstance(exc, subprocess.TimeoutExpired):
                    return 124
                raise


def result(status, detail="", **metrics):
    return dict(status=status, detail=detail, metrics=metrics)


def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        return f"tcp://127.0.0.1:{sock.getsockname()[1]}"


def run_native(cmd, out, env=None):
    (out/"command.txt").write_text(shlex.join(map(str,cmd))+"\n",encoding="utf8")
    with (out/"stdout.log").open("wb") as f:
        code=subprocess.run(cmd,cwd=out,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT).returncode
    (out/"native-exit.txt").write_text(str(code)+"\n")
    if code:
        raise RuntimeError(f"native exit {code}; see stdout.log")


def write_digest(out, targets):
    with (out/"binaries.sha256").open("w",encoding="utf8") as f:
        for item in targets:
            f.write(f"{hashlib.sha256(item.read_bytes()).hexdigest()}  {item}\n")


def worker(spec):
    case=spec.parent
    t=read(spec)
    ids=tuple(t["ids"])
    root=Path(os.environ["A5_WORK"])
    family=t["family"]
    kind=t["kind"]
    (case/"sdk-root.txt").write_text(os.environ["ASCEND_HOME_PATH"]+"\n",encoding="utf8")
    if kind=="collective":
        j=Job(**{**t["job"],"ids":ids})
        os.environ["P0_BACKEND"]=j.backend
        st=execute(root,case,j,0)
        sub=case/j.key
        sdk_error=sub/"stdout.log"
        if st["status"]=="failed" and sdk_error.is_file() and re.search(
            r"HcclCommInitRootInfoConfig failed.*ret=5\b", sdk_error.read_text(encoding="utf8",errors="replace")):
            return result("unsupported",st.get("error",""))
        metrics=read(sub/"summary.json") if st["status"]=="pass" else {}
        return result(st["status"],st.get("error",""),**metrics)

    if not idle(case,[ids],0):
        return result("unavailable","failed consecutive healthy/idle snapshots")
    try:
        return p2p_job(t, case, root, ids)
    finally:
        try:
            (case/"npu-after.txt").write_text(snapshot(),encoding="utf8")
        except (OSError,subprocess.SubprocessError) as exc:
            (case/"snapshot-error.txt").write_text(str(exc),encoding="utf8")


def p2p_job(t, case, root, ids):
    family=t["family"]
    if t["kind"] in ("endpoint","udma"):
        binary=root/family/"bin/shmem_benchmark"
        write_digest(case,[binary])
        template=root/"shmem/examples/benchmark/tests/suite/smoke_p2p_native.sh"
        script=template
        if family=="mte":
            script=case/"case.sh"
            script.write_text(variant(template.read_text(encoding="utf8"),*ENDPOINTS[t["path"]],1),encoding="utf8")
        run_native(["bash",str(script),str(binary),*map(str,ids),str(case/"raw"),"--backend",family,
                    "--size",str(t["size"])],case)
        log=(case/"raw/measurement.rank0.log").read_text(encoding="utf8")
        row,=[json.loads(line.split(" ",1)[1]) for line in log.splitlines() if line.startswith("BENCH_RESULT ")]
        e,timing=row["execution"],row["timing"]
        rounds=e["schedule"]["logical_rounds"]
        if family=="mte" and (row["operation"],e["source_memory"],e["destination_memory"],e["ub_size_bytes"],
                              e["schedule"]["window_rounds"],rounds)!=(*ENDPOINTS[t["path"]],32768,1,40):
            return result("failed","unexpected MTE endpoint or schedule")
        us=timing["total_cycles"]*1e6/timing["frequency_hz"]/rounds
        if us<=0 or row["size_bytes"]!=t["size"]:
            raise ValueError("invalid PE timing receipt")
        return result("pass",operation=row["operation"],bytes=t["size"],amortized_us=us,
                      GBps=t["size"]/us/1000,source_memory=e["source_memory"],
                      destination_memory=e["destination_memory"],rounds=rounds)
    if t["kind"]=="udma_perf":
        return run_udma_perftest(t,case,root,ids)
    if t["kind"]=="standard_hccl":
        name=("reduce_scatter" if t["op"]==REDUCE_SCATTER else OPS[t["op"]])+"_test"
        sdk=Path(os.environ["ASCEND_HOME_PATH"])
        candidates=[root/"hccl/bin"/name,sdk/"tools/hccl_test/bin"/name]
        available=[p for p in candidates if p.is_file() and os.access(p,os.X_OK)]
        if not available:
            return result("unsupported","SDK did not provide standard hccl_test")
        mpi=Path(os.environ["MPI_HOME"]).resolve()
        for index,binary in enumerate(available):
            deps=subprocess.run(["ldd",str(binary)],capture_output=True,text=True)
            (case/f"ldd-{index}.txt").write_text(deps.stdout+deps.stderr,encoding="utf8")
            if deps.returncode==0 and str(mpi/"lib/libmpi") in deps.stdout and "not found" not in deps.stdout:
                break
        else:
            return result("unsupported","standard hccl_test MPI runtime mismatch")
        write_digest(case,[binary])
        env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=",".join(map(str,ids)))
        n,b,end=str(len(ids)),t["size"],t["end_size"]
        run_native([str(mpi/"bin/mpirun"),"-n",n,str(root/"source/scripts/run_mpi_rank_isolated.sh"),
                    str(case),n,"0","--",str(binary),"-p",n,"-b",str(b),"-e",str(end),"-f","2","-d","fp16",
                    "-w","10","-n","20","-a","aicpu_ts"],case,env)
        text=(case/"stdout.log").read_text(encoding="utf8",errors="replace")
        rows=[s.split("|") for s in text.splitlines() if re.match(r"^\s*\d+\s*\|",s)]
        expected=[2**e for e in range(b.bit_length()-1,end.bit_length())]
        if (len(list((case/"rank_manifests").glob("rank_*.env")))!=len(ids)
                or [int(row[0]) for row in rows]!=expected
                or any(len(row)!=4 or row[-1].strip()!="success" for row in rows)):
            return result("failed","incomplete standard HCCL receipts")
        table(case/"native_points.csv",[dict(bytes=int(b),mean_us=float(us),GBps=float(bw)) for b,us,bw,_ in rows])
        return result("pass",op=t["op"],bytes=b,max_bytes=end,points=len(rows),time_scope="standard_hccl_native")
    mode=t["mode"]
    binary=root/mode/"build/ubmem_perf"
    write_digest(case,[binary])
    exps=["--exponent",str(t["exp"])] if "exp" in t else ["--exponent-range","15","20"]
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=",".join(map(str,ids)))
    run_native([str(binary),port(),"-t","read,write","--block_dim","1",*exps,"--metric","bw","--rounds","40"],case,env)
    log=(case/"stdout.log").read_text(encoding="utf8")
    if "RESULT | Example=ubmem_perf | Status=PASS" not in log:
        raise ValueError("missing UB_MEM verification marker")
    with (case/"perf_data_rank0.csv").open(encoding="utf8",newline="") as f:
        rows=list(csv.DictReader(f))
    expected_exps=(t["exp"],) if "exp" in t else range(15,21)
    actual={(r["api"],int(r["TotalSize/B"])) for r in rows}
    if actual!={(op,2**e) for op in ("read","write") for e in expected_exps} or len(rows)!=len(actual):
        raise ValueError("incomplete UB_MEM curve")
    if any(r["metric"]!="bw" or r["rounds"]!="40" or r["block_dim"]!="1" or int(r["cycles"])<=0 for r in rows):
        raise ValueError("invalid UB_MEM timing receipt")
    return result("pass",mode=mode,points=len(rows))


def run_udma_perftest(t,case,root,ids):
    binary=root/"udma_perf/bin/udma_perftest"
    write_digest(case,[binary])
    env=dict(os.environ,ASCEND_RT_VISIBLE_DEVICES=",".join(map(str,ids)),SHMEM_CYCLE_PROF_PE="0")
    ranks=str(len(ids))
    op=t.get("op","put")
    qp=t.get("qp",1)
    args=[str(binary),"--pes",ranks,"--gnpus",ranks,"--fpe","0","--fnpu","0","--ipport",port(),
          "-t",op,"-d","float","--exponent-range",str(t["exp"]),str(t["exp"]),
          "--loop-count","40","--ub-size","16","--metric",t["metric"],"--batch",str(t["batch"]),
          "--block-size",str(qp),"--shared-jetty","0"]
    (case/"output").mkdir()
    (case/"command.txt").write_text("\n".join(shlex.join(args+["--pe-id",str(r)]) for r in range(len(ids)))+"\n",encoding="utf8")
    procs=[]
    try:
        for rank in range(len(ids)):
            with (case/f"pe{rank}.log").open("wb") as log:
                procs.append(subprocess.Popen(args+["--pe-id",str(rank)],env=env,cwd=case,stdin=subprocess.DEVNULL,
                                              stdout=log,stderr=subprocess.STDOUT))
        while True:
            codes=[p.poll() for p in procs]
            if all(code is not None for code in codes) or any(code not in (None,0) for code in codes):
                break
            time.sleep(0.2)
        dump(case/"native-exit.json",codes)
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
    if codes!=[0]*len(ids) or any("[Verification] SUCCESS" not in (case/f"pe{r}.log").read_text(
            encoding="utf8",errors="replace") for r in range(len(ids))):
        return result("failed","UDMA PE exit or verification failed")
    files=list((case/"output").glob("*.csv"))
    if len(files)!=1:
        return result("failed","UDMA timing CSV missing")
    with files[0].open(encoding="utf8",newline="") as f:
        row,=csv.DictReader(f)
    size=2**t["exp"]
    if (int(row["DataSize/B"]),int(row["Npus"]),int(row["Blocks"]))!=(size,len(ids),qp):
        return result("failed","UDMA timing CSV shape mismatch")
    metrics=dict(GBps=float(row["Bandwidth/GB/s(1000)"]),amortized_us=float(row["CoreMaxTime/us"])) if t["metric"]=="bw" else {
        field:float(row[column]) for field,column in (("plain_us","PlainLat/us"),("qp_us","QpLat/us"),
               ("defer_us","DeferLat/us"),("submit_us","SubmitLat/us")) if row[column] not in ("","-","N/A")}
    if not metrics or any(not math.isfinite(value) or value<0 for value in metrics.values()) or not any(metrics.values()):
        return result("failed","invalid UDMA timing values")
    return result("pass",op=op,metric=t["metric"],bytes_per_qp=size,qp=qp,batch=t["batch"],**metrics)


def execute_worker(spec):
    try:
        value=worker(spec)
    except Exception as exc:
        value=result("failed",f"{type(exc).__name__}: {exc}")
    atomic(spec.parent/"result.json",value)
    print(value["status"],value["detail"],flush=True)
    return 0


def table(path, rows, fixed=()):
    columns=list(dict.fromkeys([*fixed, *(k for row in rows for k in row)]))
    if not columns:
        return
    temp=path.with_suffix(".tmp")
    with temp.open("w",encoding="utf8",newline="") as f:
        out=csv.DictWriter(f,fieldnames=columns)
        out.writeheader()
        out.writerows(rows)
    temp.replace(path)


def post_window(case, ids):
    paths=list(case.glob("*/npu-after.txt")) if not (case/"npu-after.txt").is_file() else [case/"npu-after.txt"]
    if len(paths)!=1:
        return "unknown"
    readings=cards(paths[0].read_text(encoding="utf8",errors="replace"))
    if not all(i in readings for i in ids):
        return "unknown"
    return "idle" if ready(readings,ids,{"health":"OK","max_usage_pct":5}) else "active_or_unhealthy"


def outputs(out, statuses, metrics, finished):
    table(out/"status.csv",statuses)
    table(out/"results.csv",metrics,("id","family","devices"))
    counts=collections.Counter(x["status"] for x in statuses)
    families=collections.defaultdict(collections.Counter)
    for row in statuses:
        families[row["family"]][row["status"]]+=1
    atomic(out/"progress.json",dict(updated=now(),finished=finished,counts=counts,backends=families))


def looks_mpi(home):
    return (home/"bin/mpirun").is_file() and (home/"include/mpi.h").is_file() and (home/"lib/libmpi.so").exists()


def environment(args, work):
    env=os.environ.copy()
    for key in ("BENCH_GATE","BENCH_GATE_MAX_USAGE","BENCH_GATE_CONSECUTIVE","BENCH_SCREENING"):
        env.pop(key,None)
    candidates=[Path(p) for p in (args.cann_env,os.environ.get("CANN_ENV")) if p]
    candidates += [Path(v)/"set_env.sh" for k in ("ASCEND_HOME_PATH","ASCEND_TOOLKIT_HOME")
                   if (v:=os.environ.get(k))]
    candidates += list(map(Path,("/usr/local/Ascend/ascend-toolkit/set_env.sh","/usr/local/Ascend/cann/set_env.sh",
                                 "/usr/local/Ascend/latest/set_env.sh")))
    fallback=next((p for p in candidates if p.is_file()),candidates[0])
    mpi_home=os.environ.get("MPI_HOME")
    mpi=Path(mpi_home).resolve() if mpi_home else work/"mpi"
    if not mpi_home:
        mpi=next((p for p in map(Path,("/usr/local/mpich","/opt/mpich")) if looks_mpi(p)),mpi)
    env.update(A5_KIT=str(KIT),A5_WORK=str(work),A5_STANDALONE="1",MPI_HOME=str(mpi),
               A5_BUILD_JOBS=str(args.build_jobs),LC_ALL="C.UTF-8")
    for key in ("CCU_CANN_ENV","AICPU_CANN_ENV","ACLNN_CCU_CANN_ENV","SHMEM_CANN_ENV"):
        env[key]=str(Path(os.environ.get(key) or fallback).expanduser().resolve())
    return env


def stage(kit,work):
    for folder in ("source","shmem","examples"):
        shutil.copytree(kit/folder,work/folder)
    for file in ("p0_runner.py","p0.py","p1_mte.py","p1_pipeline.py"):
        # The suite imports the originals directly. The pipeline builder keeps its source and binaries together.
        shutil.copy2(kit/file,work/file)


def start(args):
    os.environ["A5_STANDALONE"]="1"
    ids=devices(args.devices)
    tasks=matrix(KIT,ids,args.profile)
    if len(tasks)!=len({t["id"] for t in tasks}):
        raise ValueError("duplicate task ID")
    out=Path(args.output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    dump(out/"plan.json",tasks)
    counts=dict(collections.Counter(j["family"] for j in tasks))
    print(f"Output: {out}\nTasks: {len(tasks)} {counts}",flush=True)
    if args.plan_only:
        return 0
    statuses=[dict(id=t["id"],family=t["family"],kind=t["kind"],devices=",".join(map(str,t["ids"])),
                   status="pending",detail="",start="",end="",exit_code="") for t in tasks]
    metrics=[]
    builds={}
    (out/"logs").mkdir()
    runtime=out/"runtime.json"
    work=(Path(args.work_dir).resolve() if args.work_dir else out.with_name(out.name+".build"))
    env=environment(args,work)
    keys=("MPI_HOME","CCU_CANN_ENV","AICPU_CANN_ENV","ACLNN_CCU_CANN_ENV","SHMEM_CANN_ENV")
    dump(runtime,dict(start=now(),hostname=platform.node(),machine=platform.machine(),python=sys.version,
                      work=str(work),profile=args.profile,devices=ids,settings={k:env[k] for k in keys}))
    shutil.copy2(KIT/"revisions.json",out/"revisions.json")
    atomic(out/"builds.json",builds)
    outputs(out,statuses,metrics,False)
    started=time.monotonic()
    deadline=started+3600*args.budget_hours if args.budget_hours else float("inf")
    top_error=""
    try:
        if not re.fullmatch(r"[-A-Za-z0-9_./]+",str(work)):
            raise RuntimeError("Use --work-dir with an ASCII path without spaces for native OPP builds")
        dump(out/"tools.json",{k:shutil.which(k) for k in ("npu-smi","bash","gcc","g++","cmake","make","ldd","ss","tar","timeout")})
        top=snapshot("-t","topo")
        (out/"topology.txt").write_text(top,encoding="utf8")
        (out/"npu-before.txt").write_text(snapshot(),encoding="utf8")
        if not any(topology(top,tuple(t["ids"])) for t in tasks):
            raise RuntimeError("No planned group has the required UB topology")
        work.mkdir(parents=True,exist_ok=False)
        stage(KIT,work)
        for f in ("mpi","direct","aicpu","aclnn","hccl","mte","udma","pipeline","pipeline_serial","udma_perf"):
            if f!="mpi" and f not in counts:
                continue
            if time.monotonic()>=deadline:
                break
            if f in ("direct","aicpu","aclnn","hccl") and builds.get("mpi",{}).get("exit_code")!=0:
                builds[f]=dict(exit_code=None,status="dependency_failed",dependency="mpi")
            else:
                begin=now()
                limit=min(args.build_timeout,max(1,deadline-time.monotonic()))
                logfile=out/f"logs/build-{f}.log"
                try:
                    code=capture(logfile,["bash",str(BACKEND),f,"build"],limit,env=env)
                except (OSError,subprocess.SubprocessError) as exc:
                    code=1
                    with logfile.open("a",encoding="utf8") as log:
                        print(f"{type(exc).__name__}: {exc}",file=log)
                builds[f]=dict(exit_code=code,status="pass" if not code else "timeout" if code==124 else "failed",
                               start=begin,end=now(),log=f"logs/build-{f}.log")
            atomic(out/"builds.json",builds)
        run_tasks(args,tasks,statuses,metrics,out,work,env,builds,deadline,top)
    except (Exception,KeyboardInterrupt) as exc:
        top_error=f"{type(exc).__name__}: {exc}"
        print(top_error,file=sys.stderr)
    finally:
        for r in statuses:
            if r["status"]=="pending":
                r.update(status="not_started",detail=top_error or "suite time limit reached")
        outputs(out,statuses,metrics,True)
        atomic(out/"finished.json",dict(time=now(),error=top_error,seconds=round(time.monotonic()-started,2)))
        try:
            archive=out/"results.tar.gz"
            temp=out/".results.tar.gz.tmp"
            with tarfile.open(temp,"w:gz") as tar:
                for item in sorted(out.iterdir()):
                    if item!=temp:
                        tar.add(item,arcname=item.name,filter=lambda entry: entry if entry.isfile() or entry.isdir() else None)
            with temp.open("rb") as f:
                digest=hashlib.sha256()
                for chunk in iter(lambda:f.read(1<<20), b""):
                    digest.update(chunk)
            temp.replace(archive)
            (out/"results.tar.gz.sha256").write_text(digest.hexdigest()+"  results.tar.gz\n",encoding="ascii")
        except OSError as exc:
            print(f"Archive failed, use raw output: {exc}",file=sys.stderr)
    print(f"Finished. See {out/'status.csv'}",flush=True)
    return 0 if not top_error and any(r["status"]=="pass" for r in statuses) else 1


def missing_binary(t,work):
    family=t["family"]
    if t["kind"]=="collective":
        j=Job(**{**t["job"],"ids":tuple(t["ids"])})
        return not (work/j.binary).is_file()
    if t["kind"]=="pipeline":
        return not (work/t["mode"]/"build/ubmem_perf").is_file()
    if t["kind"]=="standard_hccl":
        return False
    return not (work/family/"bin"/("udma_perftest" if family=="udma_perf" else "shmem_benchmark")).is_file()


def run_tasks(args,tasks,statuses,metrics,out,work,env,builds,deadline,top):
    (out/"raw").mkdir()
    pending=[]
    for t,r in zip(tasks,statuses):
        family="aclnn" if t["family"]=="ccu_ms" else t["family"]
        if not topology(top,tuple(t["ids"])):
            r.update(status="unavailable",detail="group does not have verified UB topology")
        elif missing_binary(t,work) or builds.get(family,{}).get("status")=="timeout":
            r.update(status="build_failed",detail=f"missing or incomplete binary; see logs/build-{family}.log")
        elif family=="hccl" and builds.get("mpi",{}).get("status")!="pass":
            r.update(status="build_failed",detail="MPI unavailable; see logs/build-mpi.log")
        else:
            pending.append((t,r))
    outputs(out,statuses,metrics,False)
    idle_deadline=time.monotonic()+args.window_wait
    while pending and time.monotonic()<deadline:
        try:
            npu=cards(snapshot())
        except (OSError,subprocess.SubprocessError):
            npu={}
        policy={"health":"OK","max_usage_pct":5}
        index=next((i for i,(t,_) in enumerate(pending) if ready(npu,t["ids"],policy)),None)
        if index is None:
            if time.monotonic()>=idle_deadline:
                for _,r in pending:
                    r.update(status="unavailable",detail="no healthy low-utilization group in the remaining window")
                break
            time.sleep(min(5,max(0,idle_deadline-time.monotonic()),max(0,deadline-time.monotonic())))
            continue
        t,r=pending.pop(index)
        case=out/"raw"/t["id"]
        case.mkdir()
        atomic(case/"task.json",t)
        r["start"]=now()
        print(f"{r['start']} {t['id']} {t['ids']}",flush=True)
        limit=min(args.task_timeout,max(1,deadline-time.monotonic()))
        try:
            code=capture(case/"worker.log",["bash",str(BACKEND),t["family"],"run",str(case/"task.json")],
                         limit,env=env)
            r["exit_code"]=code
            if code==124:
                value=result("timeout",f"worker exceeded {round(limit)} seconds")
            elif (case/"result.json").is_file():
                value=read(case/"result.json")
            else:
                value=result("failed",f"worker exit {code}; see worker.log")
        except Exception as exc:
            value=result("failed",f"{type(exc).__name__}: {exc}")
        atomic(case/"result.json",value)
        r.update(status=value["status"],detail=value["detail"],end=now(),post_window=post_window(case,t["ids"]))
        if r["status"]=="pass":
            m=value["metrics"]
            metrics.append(dict(id=t["id"],family=t["family"],devices=r["devices"],**m))
        # A race at launch can be retried once after all other eligible work.
        if r["status"]=="unavailable" and not t.get("retried"):
            t["retried"]=True
            # Keep the unsuccessful attempt under a distinct path with its evidence.
            case.rename(case.with_name(case.name+".attempt1"))
            r.update(status="pending",detail="waiting for one retry")
            pending.append((t,r))
        else:
            idle_deadline=time.monotonic()+args.window_wait
        outputs(out,statuses,metrics,False)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",nargs="?",default="a5-results-"+time.strftime("%Y%m%d-%H%M%S"))
    p.add_argument("--devices",default="0|1|2|3|4|5|6|7")
    p.add_argument("--cann-env",help="absolute CANN set_env.sh path")
    p.add_argument("--profile",choices=("full","smoke"),default="full")
    p.add_argument("--plan-only",action="store_true")
    p.add_argument("--work-dir")
    p.add_argument("--build-jobs",type=int,default=min(8,os.cpu_count() or 1))
    p.add_argument("--window-wait",type=int,default=300)
    p.add_argument("--build-timeout",type=int,default=3600)
    p.add_argument("--task-timeout",type=int,default=270)
    p.add_argument("--budget-hours",type=float,default=0)
    p.add_argument("--worker",type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if args.worker:
        return execute_worker(args.worker)
    if any(n<1 for n in (args.build_jobs,args.build_timeout,args.task_timeout)) or args.window_wait<0 or args.budget_hours<0:
        p.error("invalid jobs/time limit")
    return start(args)


if __name__=="__main__":
    raise SystemExit(main())
