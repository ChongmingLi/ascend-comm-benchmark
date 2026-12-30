set -u
run=/tmp/fusion-bench-950pr.eVGO1n
dir="$run/native-four-rank-retry"
date -Is
cat "$dir/status.tsv"
for p in "$dir"/*/stdout.log; do
    if test -e "$p"; then
      echo "--- $p"
      head -24 "$p"
      grep -inE 'MPI|repeat|init|failed|incorrect|not support' "$p" | head -7 || true
    fi
done
