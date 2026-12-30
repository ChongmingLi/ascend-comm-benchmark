"""Cases for the reviewed report plus an eight-card scaling extension."""
from dataclasses import asdict, replace
from itertools import permutations
from pathlib import Path

from p0 import AICPU, CCU, MIB, OPS, REDUCE_SCATTER, Job, plan


def matrix(kit: Path, devices: tuple, profile: str):
    # Positions, not physical IDs, preserve the historical 0,2 pair and remap the 105-case matrix.
    mapping = dict(enumerate(devices))
    pair = (devices[0], devices[2]) if len(devices) > 2 else devices[:2]
    tasks = []

    def add(family, ids, kind, name, **params):
        tasks.append(dict(family=family, ids=ids, kind=kind, id=name, **params))

    def coll(family, job):
        add(family, job.ids, "collective", job.key, job=asdict(job))

    for family, backend in [("direct", CCU), ("aicpu", AICPU), ("aclnn", "ccu_sched_aclnn")]:
        coll(family, Job(pair, 4096, backend=backend, phase="smoke"))
    coll("ccu_ms",Job(pair, 4096, backend="ccu_ms_aclnn", phase="capability"))
    add("mte",pair,"endpoint","endpoint-r1-path0-b4096",size=4096,path=0)
    add("udma",pair,"udma","udma-put-b64",size=64)
    for mode in ("serial","double"):
        add("pipeline_serial" if mode=="serial" else "pipeline",pair,"pipeline",f"pipeline-r1-{mode}",mode=mode)
    if profile == "smoke":
        return tasks

    for rank in (3,4,8):
        if rank <= len(devices):
            ids=devices[:rank]
            for family,backend in (("direct",CCU),("aicpu",AICPU)):
                coll(family,Job(ids,6144 if rank==3 else 4096,backend=backend,phase="smoke"))

    for j in plan(kit/"plans/09-ccu-alltoall-plan.csv"):
        if len(devices)==2:
            if j.ids==(0,2):
                coll("direct",replace(j,ids=pair))
        elif all(i in mapping for i in j.ids):
            coll("direct",replace(j,ids=tuple(mapping[i] for i in j.ids)))

    if len(devices)>=4:
        group=devices[:4]
        for op in ("AllGather","AllReduce"):
            add("hccl",pair,"standard_hccl",f"hccl-two-card-{op}-size4096",op=op,size=4096,end_size=4096)
        for op in (*OPS, REDUCE_SCATTER):
            add("hccl",group,"standard_hccl",f"hccl-four-card-{op}-sweep",op=op,size=16,end_size=256*MIB)
        for size in (2**n for n in range(4,29)):
            coll("aicpu",Job(group,size,REDUCE_SCATTER,AICPU,phase="hccl_comparison"))
        for family,backend in (("direct",CCU),("aicpu",AICPU)):
            for op in OPS:
                for size in (2**n for n in range(4,29)):
                    coll(family,Job(group,size,op,backend,phase="four_card_scale"))
            for rep in range(1,6):
                for op in ("AllGather","AllReduce"):
                    for size in (4096, MIB):
                        for phase,warmup,iters in (("first",0,1),("hot",10,20)):
                            coll(family,Job(group,size,op,backend,warmup,iters,rep,phase))

    for family, filename in (("direct","10-ccu-startup-plan.csv"),("aicpu","11-aicpu-startup-plan.csv")):
        for j in plan(kit/"plans"/filename):
            coll(family,replace(j,ids=pair))
    for k in (1,4,16,64,256,1024,4096,16384,32768):
        coll("direct",Job(pair,k*1024,phase="ladder"))
    for op in ("AllGather","AllReduce","AllToAllV"):
        for b in (64,128,256):
            for rep in (1,2):
                coll("direct",Job(pair,b*MIB,op,rep=rep,phase="op_control"))

    for rep,order in enumerate(permutations((64,128,256)),1):
        for m in order:
            coll("aclnn",Job(pair,m*MIB,backend="ccu_sched_aclnn",rep=rep,phase="large_repeat"))
    coll("aicpu",Job(pair,64*MIB,backend=AICPU,phase="large_control"))
    for m in (384,512,768):
        coll("direct",Job(pair,m*MIB,phase="boundary"))

    for rep in (1,2):
        for size in (4096,64,512,16384,32768):
            for path in (1,3,2,0):
                if (rep,size,path)!=(1,4096,0):
                    add("mte",pair,"endpoint",f"endpoint-r{rep}-path{path}-b{size}",size=size,path=path)
    for b in (4096,16384,32768):
        add("udma",pair,"udma",f"udma-put-b{b}",size=b)
    for exp in (6,12,20):
        for mode,batch in (("bw",1),("bw",0),("bw",4),("lat",100)):
            add("udma_perf",pair,"udma_perf",f"udma-perf-{mode}-b{batch}-e{exp}",exp=exp,metric=mode,batch=batch)
    for mode in ("double","serial"):
        add("pipeline_serial" if mode=="serial" else "pipeline",pair,"pipeline",f"pipeline-r2-{mode}",mode=mode)
    for exp in (6,12,20):
        add("pipeline",pair,"pipeline",f"ubmem-smoke-e{exp}",mode="double",exp=exp)

    if len(devices)==8:
        # Fixed per-rank and fixed per-peer comparisons. Deduplicate equal tensor sizes.
        for rep in (1,2,3):
            for rank in ((2,4,8) if rep%2 else (8,4,2)):
                ids=pair if rank==2 else devices[:rank]
                for m in sorted({64,128,256,8*rank,16*rank,32*rank}):
                    coll("direct",Job(ids,m*MIB,rep=rep,phase="eight_card_scale"))
        for family,backend in (("direct",CCU),("aicpu",AICPU)):
            for op in OPS:
                for b in (4096,MIB,64*MIB,256*MIB):
                    coll(family,Job(devices,b,op,backend,phase="eight_card_ops"))
    if len(devices)>=4:
        # Same operator/metric/QP combinations as remote/run_udma_sweep.sh.
        udma_modes=(("put","bw",0,1),("put","bw",1,1),("put","lat",100,1),
                    ("bi_put","bw",0,1),("get","bw",0,1),("bi_get","bw",0,1),
                    ("put_signal","bw",0,1),("put","bw",0,4),("bi_put","bw",0,4))
        for exp in range(3,29):
            for op,mode,batch,qp in udma_modes:
                name=f"udma-four-card-{op}-{mode}-b{batch}-q{qp}-e{exp}"
                add("udma_perf",devices[:4],"udma_perf",name,exp=exp,metric=mode,batch=batch,op=op,qp=qp)
    return tasks
