run=/tmp/fusion-bench-950pr.eVGO1n
base="$run/native-four-rank-verified"
date -Is
for d in "$base"/hccl-allgather "$base"/aicpu-ts-allgather "$base"/mc2-ccu-direct-allgather; do
  if test -d "$d"; then
    echo "=== $d"
    find "$d" -name 'plog-*.log' -print0 |
      xargs -0 -r grep -iEn '\[ERROR\]|\[EVENT\].*(fail|error)' |
      sed "s|$base/||" | cut -c1-520 | head -30
    if test -f "$d/stdout.log"; then tail -6 "$d/stdout.log"; fi
  fi
done
test ! -f "$base/status.tsv" || cat "$base/status.tsv"
