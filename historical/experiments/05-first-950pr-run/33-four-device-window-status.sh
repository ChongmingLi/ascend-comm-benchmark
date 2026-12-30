set -u
run=/tmp/fusion-bench-950pr.eVGO1n
date -Is
echo '--- four-card occupancy since watch start ---'
python3 - "$run/native-four-rank/availability.txt" <<'PY'
import ast, sys
from pathlib import Path
out=[]
for line in Path(sys.argv[1]).read_text().splitlines():
    timestamp, sep, values = line.partition(" ")
    if sep and timestamp.startswith("2026-") and values.startswith("{"):
        out.append((timestamp, ast.literal_eval(values)))
print("count=",len(out))
if out:
    print("first=",out[0], "last=",out[-1])
    print("simultaneous <=5%:",sum(all(d.get(n,101)<=5 for n in range(4)) for _, d in out))
    for n in range(4):
        u=[d[n] for _,d in out if n in d]
        if u: print("npu=",n, "samples=",len(u), "busy=",sum(x>5 for x in u), "last=",u[-1])
PY
if test -f "$run/native-four-rank/status.tsv"; then cat "$run/native-four-rank/status.tsv"; fi
if test -f "$run/targeted-p2p-followup/status.tsv"; then cat "$run/targeted-p2p-followup/status.tsv"; fi
