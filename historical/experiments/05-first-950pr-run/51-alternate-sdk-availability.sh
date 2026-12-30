base=/tmp/fusion-bench-950pr.eVGO1n/hccl-cann93-followup
date -Is
test ! -f "$base/status.tsv" || cat "$base/status.tsv"
if test -f "$base/availability.txt"; then
  grep -Ec '^20[0-9]{2}-' "$base/availability.txt"
  grep -E '^20[0-9]{2}-' "$base/availability.txt" | tail -7
fi
for x in "$base"/*/stdout.log; do
  if test -f "$x"; then echo "=== $x"; tail -4 "$x"; fi
done
