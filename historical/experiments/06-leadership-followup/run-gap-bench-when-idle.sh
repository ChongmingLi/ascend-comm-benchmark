#!/usr/bin/env bash
# Wait for a four-card idle window on physical NPU 0-3, then run run-gap-bench.sh.
# The bench script keeps its own short gate; this wrapper only avoids burning a
# result directory on an immediate "no window" exit in a busy shared container.
set -u
set -o pipefail
mode=${1:-}
result_root=${2:-}
run=${PREVIOUS_RUN:-}
wait_seconds=${MAX_WAIT_SECONDS:-1800}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bench=${BENCH_SCRIPT:-$script_dir/run-gap-bench.sh}
if [[ -z "$mode" || -z "$result_root" || "$result_root" != /* || -z "$run" ]]; then
    echo 'Usage: PREVIOUS_RUN=<run dir> run-gap-bench-when-idle.sh {bandwidth|first} NEW_ABSOLUTE_RESULT_DIR' >&2
    exit 2
fi
mkdir -p "$run/logs" || exit 2
gate_log="$run/logs/idle-gate-$(date +%Y%m%dT%H%M%S)-$mode.txt"
if ! python3 - "$wait_seconds" "$gate_log" <<'PY'
import collections
import datetime
import subprocess
import sys
import time

budget = int(sys.argv[1])
deadline = time.time() + budget
recent = collections.deque(maxlen=3)
with open(sys.argv[2], "w", buffering=1) as log:
    while time.time() < deadline:
        snapshot = subprocess.check_output(["npu-smi", "info"], text=True)
        usage = {}
        active = None
        for line in snapshot.splitlines():
            row = [field.strip() for field in line.split("|")]
            if len(row) != 6:
                continue
            if row[1] in ("0", "1", "2", "3") and row[2] == "Ascend950PR":
                active = int(row[1]) if row[3] == "OK" else None
            elif active is not None and not row[1] and ":" in row[3]:
                tokens = row[4].split()
                if tokens and tokens[0].isdigit():
                    usage[active] = int(tokens[0])
                active = None
        recent.append(usage)
        log.write(f"{datetime.datetime.now().isoformat()} {usage}\n")
        if len(recent) == 3 and all(
            all(sample.get(device, 101) <= 5 for device in range(4))
            for sample in recent
        ):
            sys.exit(0)
        time.sleep(1)
sys.exit(3)
PY
then
    echo 'No four-card idle window within the wait budget.' | tee "$run/logs/idle-gate-status.txt"
    exit 3
fi
echo 'Four-card idle window obtained.' | tee -a "$run/logs/idle-gate-status.txt"
export PREVIOUS_RUN="$run"
exec bash "$bench" "$mode" "$result_root"