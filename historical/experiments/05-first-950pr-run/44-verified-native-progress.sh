run=/tmp/fusion-bench-950pr.eVGO1n
dir="$run/native-four-rank-verified"
date -Is
if test -f "$dir/status.tsv"; then cat "$dir/status.tsv"; fi
for f in "$dir"/*/stdout.log; do
  if test -f "$f"; then
    echo "=== $f"
    grep -m1 -E 'ranks=|minbytes' "$f" || true
    echo "PASS_ROWS=$(grep -cE '\| success *$' "$f" || true)"
    tail -4 "$f"
  fi
done
