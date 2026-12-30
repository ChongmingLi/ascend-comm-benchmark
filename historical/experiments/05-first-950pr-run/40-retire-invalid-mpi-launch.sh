set -u
run=/tmp/fusion-bench-950pr.eVGO1n
dir="$run/native-four-rank-retry"
python3 - "$dir" <<'PY'
import os, signal, sys
from pathlib import Path
target_cwd = sys.argv[1]
parents = {}
selected = []
for folder in Path("/proc").iterdir():
    if not folder.name.isdigit():
        continue
    pid = int(folder.name)
    try:
        stat = (folder / "stat").read_text()
        parents[pid] = int(stat.rsplit(")",1)[-1].split()[1])
        if os.readlink(folder / "cwd") != target_cwd:
            continue
        cmd = (folder / "cmdline").read_bytes().split(b"\0")
    except (OSError, IndexError, ValueError):
        continue
    if (cmd and cmd[0].endswith(b"bash")
        and any(b'NATIVE_4R' in arg and b'native-four-rank-retry' in arg for arg in cmd[1:])):
        selected.append(pid)
for pid in selected:
    tree = [pid]
    for current in tree:
        tree.extend(child for child, parent in parents.items() if parent == current)
    for current in reversed(tree):
        try:
            os.kill(current, signal.SIGTERM)
        except ProcessLookupError:
            pass
    print("Stopped invalid MPI launch tree", pid)
PY
echo '--- native MPI library resolution from failed command ---'
grep -E 'libmpi|libfabric|libpmi' "$dir/aicpu-ts-allgather/ldd.txt" "$dir/hccl-allgather/ldd.txt" "$dir/mc2-ccu-direct-allgather/ldd.txt" | head -20
repo=/home/benchmark/hccl_api_test
grep -n 'MPICH_DIR}/lib\|MPICH_DIR}/bin\|RANK_WRAPPER_PATH=' "$repo/run_benchmark_aicpu.sh" | head -22
