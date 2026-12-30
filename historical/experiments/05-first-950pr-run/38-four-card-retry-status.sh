run=/tmp/fusion-bench-950pr.eVGO1n
date -Is
dir="$run/native-four-rank-retry"
if test -f "$dir/status.tsv"; then cat "$dir/status.tsv"; fi
if test -f "$dir/devices.txt"; then cat "$dir/devices.txt"; fi
if test -f "$dir/availability.txt"; then
  grep -Ec '^20[0-9]{2}-' "$dir/availability.txt"
  grep -E '^20[0-9]{2}-' "$dir/availability.txt" | tail -8
fi
for f in "$dir"/*/stdout.log; do
  if test -f "$f"; then echo "=== $f"; tail -3 "$f"; fi
done
