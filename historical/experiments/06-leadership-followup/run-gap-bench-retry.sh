#!/usr/bin/env bash
# Retry run-gap-bench.sh until a four-card idle window is obtained.
# Each attempt uses a fresh result directory; only availability failures
# (exit 3 with the availability status file) are retried.
set -u
set -o pipefail
mode=${1:-}
base=${2:-}
run=${PREVIOUS_RUN:-}
attempts=${MAX_ATTEMPTS:-8}
script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
bench=${BENCH_SCRIPT:-$script_dir/run-gap-bench.sh}
if [[ -z "$mode" || -z "$base" || "$base" != /* || -z "$run" ]]; then
    echo 'Usage: PREVIOUS_RUN=<run dir> run-gap-bench-retry.sh {bandwidth|first} ABSOLUTE_RESULT_BASE' >&2
    exit 2
fi
mkdir -p "$run/logs" || exit 2
log="$run/logs/retry-$mode.log"
export PREVIOUS_RUN="$run"
for ((attempt = 1; attempt <= attempts; ++attempt)); do
    dir="${base}-a${attempt}"
    {
        printf '=== attempt %s %s dir=%s\n' "$attempt" "$(date -Is)" "$dir"
    } >> "$log"
    bash "$bench" "$mode" "$dir" >> "$log" 2>&1
    rc=$?
    printf '=== attempt %s rc=%s dir=%s\n' "$attempt" "$rc" "$dir" >> "$log"
    if (( rc == 0 )); then
        printf 'SUCCESS %s\n' "$dir" | tee -a "$log"
        exit 0
    fi
    if (( rc == 3 )) && grep -q 'availability window was not obtained' "$dir/status.txt" 2>/dev/null; then
        sleep 15
        continue
    fi
    printf 'STOP rc=%s dir=%s\n' "$rc" "$dir" | tee -a "$log"
    exit "$rc"
done
printf 'GAVE_UP after %s attempts\n' "$attempts" | tee -a "$log"
exit 3