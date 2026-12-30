run=/tmp/fusion-bench-950pr.eVGO1n
date -Is
if test -f "$run/native-four-rank/status.tsv"; then cat "$run/native-four-rank/status.tsv"; fi
if test -f "$run/native-four-rank/devices.txt"; then cat "$run/native-four-rank/devices.txt"; fi
grep -E '^20[0-9]{2}-' "$run/native-four-rank/availability.txt" | tail -12
