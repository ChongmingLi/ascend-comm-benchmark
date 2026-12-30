base=/tmp/fusion-bench-950pr.eVGO1n
date -Is
for dir in "$base/native-four-rank-verified" "$base/hccl-cann93-followup"; do
  echo "=== $dir"
  if test -f "$dir/status.tsv"; then cat "$dir/status.tsv"; fi
done
log="$base/native-four-rank-verified/mc2-ccu-direct-allreduce/stdout.log"
if test -f "$log"; then
  grep -m1 ranks= "$log" || true
  printf 'passed_rows='; grep -cE '\| success *$' "$log" || true
  tail -6 "$log"
fi
if test -f "$base/hccl-cann93-followup/availability.txt"; then
  grep -E '^20[0-9]{2}-' "$base/hccl-cann93-followup/availability.txt" | tail -3
fi
