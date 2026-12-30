python3 - <<'PY'
import base64, os, re, signal
from pathlib import Path
root = "/tmp/fusion-bench-950pr.eVGO1n"
processes = {}
for folder in Path("/proc").iterdir():
    if not folder.name.isdigit():
        continue
    try:
        stat = (folder / "stat").read_text()
        parent = int(stat.rsplit(")", 1)[-1].split()[1])
    except (OSError, ValueError, IndexError):
        continue
    processes[int(folder.name)] = parent
tags = ("Waiting for native collective queue ownership to finish.", 'tee -a "$run/logs/smoke-status.tsv"')
for pid in tuple(processes):
    if pid in {os.getpid(), os.getppid()}:
        continue
    try:
        args = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        continue
    if len(args) < 3 or not args[0].endswith(b"bash") or args[1] != b"-c":
        continue
    match = re.search(rb"printf %s '([A-Za-z0-9+/=]+)' \| base64 -d \| bash", args[2])
    if not match:
        continue
    code = base64.b64decode(match.group(1)).decode("utf-8", "replace")
    if not code.startswith("set -u\nset -o pipefail") or root not in code or not any(tag in code for tag in tags):
        continue
    targets = [pid]
    for target in targets:
        targets.extend(child for child, parent in processes.items() if parent == target)
    for target in reversed(targets):
        try:
            os.kill(target, signal.SIGTERM)
        except ProcessLookupError:
            pass
    print("Stopped superseded readiness queue:", pid)
PY
run=/tmp/fusion-bench-950pr.eVGO1n
date -Is
if test -f "$run/native-four-rank/status.tsv"; then cat "$run/native-four-rank/status.tsv"; fi
grep -E '^20[0-9]{2}-' "$run/native-four-rank/availability.txt" | tail -6
