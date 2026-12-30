"""Build the self-contained source kit from the three reviewed revisions."""
from pathlib import Path
from io import BytesIO
import tarfile, hashlib, sys, json, csv, io

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
WORK = BASE/"vendor"
sys.path.insert(0, str(HERE.parent))
import p0_stage

revs = dict(shmem="c6a1fff90385e044347ff921ec9db1a27c731d27",
            hccl_api_test=p0_stage.REV, **{"asc-comm":"f192bd81c128247ef3a5476aa9ce21c57884058f"})
target = Path(sys.argv[1])
json_header = WORK/"shmem/3rdparty/json/single_include/nlohmann/json.hpp"
header = (Path(sys.argv[2]) if len(sys.argv)>2 else json_header).read_bytes()
expected = (WORK/"shmem/examples/benchmark/config/json.sha256").read_text().splitlines()[-1].split()[0]
if hashlib.sha256(header).hexdigest()!=expected:
    raise SystemExit("Incorrect nlohmann header")
with tarfile.open(target, "x:gz") as tar:
    def add(name, data, mode=0o644):
        info = tarfile.TarInfo("npu-kit/"+name)
        info.mode, info.size = mode, len(data)
        tar.addfile(info, BytesIO(data))
    def local(file):
        add(file.name, file.read_bytes().replace(b"\r\n",b"\n"))
    for repo, prefix in [("hccl_api_test","source/"),("asc-comm",""),("shmem","shmem/")]:
        root = WORK/repo
        for f in sorted(root.rglob("*")):
            if not f.is_file() or f==json_header:
                continue
            content = f.read_bytes()
            name = prefix+f.relative_to(root).as_posix()
            if name in ("source/src/hccl_api_test.cc","source/mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc"):
                content = p0_stage.instrument(content.decode(), "mc2_ccu" in name).encode()
                add(str(Path(name).parent.as_posix())+"/p0_rank.h",(HERE.parent/"p0_rank.h").read_bytes())
            shell = f.suffix==".sh"
            add(name,content.replace(b"\r\n",b"\n") if shell else content,0o755 if shell else 0o644)
    add("source/source.commit",(p0_stage.REV+"\n").encode())
    add("shmem/3rdparty/json/single_include/nlohmann/json.hpp",header)
    add("revisions.json",json.dumps(revs,indent=2).encode())
    for file in ("p0.py","p0_runner.py"):
        local(BASE/"bench"/file)
    for file in ("p0_env.sh","p0_run.sh","p0_rank.h","p0_stage.py","p1_pipeline.py","p1_mte.py"):
        local(HERE.parent/file)
    for file in ("go.sh","dispatch.py","RUNBOOK.md"):
        local(HERE/file)
    plan = BASE/"plans/09-ccu-alltoall-plan.csv"
    local(plan)
    fields = plan.read_text().splitlines()[0].split(",")
    for backend in ("mc2_ccu_direct","aicpu_ts"):
        for startup in (True,False):
            buf = io.StringIO()
            writer = csv.DictWriter(buf,fields,lineterminator="\n")
            writer.writeheader()
            for ids in ("0|2","0|1|2|3"):
                ops = ["AllReduce","AllGather"] if startup else ["AllReduce","AllGather","AllToAllV"]
                if backend=="aicpu_ts" and not startup:
                    ops.append("AllToAll")
                for op in ops:
                    for size in ([4096,1048576,134217728] if startup else [64<<20,128<<20,256<<20]):
                        for phase in (["first","hot"] if startup else ["extension"]):
                            writer.writerow(dict(phase=phase,devices_in_rank_order=ids,ranks=len(ids.split("|")),
                                operator=op,backend=backend,dtype="fp16",request_bytes_per_rank=size,
                                warmup=0 if phase=="first" else 10,iters=1 if phase=="first" else 20,
                                independent_jobs=5 if startup else 1,gate=1,block_dim=1,status="planned"))
            add(backend+("-startup.csv" if startup else "-extension.csv"),buf.getvalue().encode())
print(target,hashlib.sha256(target.read_bytes()).hexdigest())
