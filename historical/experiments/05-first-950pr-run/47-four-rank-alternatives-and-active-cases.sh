set -u
base=/tmp/fusion-bench-950pr.eVGO1n/native-four-rank-verified
date -Is
echo '--- current status ---'
test ! -f "$base/status.tsv" || cat "$base/status.tsv"
echo '--- sdk alternatives ---'
for p in /usr/local/Ascend/cann-9.2.0 /opt/ascend-sdks/9.2.1/cann-9.2.1 /data/shared/cxy/cann93/cann-9.3.0-beta.1; do
  echo "$p"
  for f in tools/hccl_test/bin/all_gather_test tools/hccl_test/Makefile lib64/libhccl.so; do
    if test -f "$p/$f"; then ls -l "$p/$f"; fi
  done
done
echo '--- actual AICPU initialization errors ---'
find "$base/hccl-allgather" -name 'device-*.log' -print0 |
  xargs -0 -r grep -iEn 'RunAicpuCommInit|\[ERROR\].*(HCCL|HCOMM|CCL)|CCL.*(fail|error)' |
  sed "s|$base/||" | cut -c1-520 | head -20
echo '--- active owned launchers ---'
python3 - "$base" <<'PY'
from pathlib import Path
import os, sys
base=sys.argv[1]
for entry in Path("/proc").iterdir():
    if not entry.name.isnumeric():
        continue
    try:
        cwd=os.readlink(entry/"cwd")
        if not cwd.startswith(base + "/"):
            continue
        args=(entry/"cmdline").read_bytes().split(b"\0")
        if args[0] not in (b"timeout", b"/usr/local/mpich/bin/mpirun"):
            continue
        print(entry.name, cwd, args[0].decode())
    except OSError:
        pass
PY
