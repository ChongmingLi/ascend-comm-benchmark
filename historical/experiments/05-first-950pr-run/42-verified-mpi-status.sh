run=/tmp/fusion-bench-950pr.eVGO1n
dir="$run/native-four-rank-verified"
date -Is
if test -f "$dir/status.tsv"; then cat "$dir/status.tsv"; fi
if test -f "$dir/devices.txt"; then cat "$dir/devices.txt"; fi
if test -f "$dir/availability.txt"; then grep -E '^20[0-9]{2}-' "$dir/availability.txt" | tail -5; fi
for f in "$dir"/*/stdout.log; do
  if test -f "$f"; then echo "=== $f"; grep -m1 'ranks=' "$f" || true; tail -4 "$f"; fi
done
