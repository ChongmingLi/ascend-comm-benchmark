run=/tmp/fusion-bench-950pr.eVGO1n
date -Is
for name in native-four-rank targeted-p2p-followup; do
  echo "=== $name ==="
  if test -f "$run/$name/status.tsv"; then cat "$run/$name/status.tsv"; fi
  if test -f "$run/$name/availability.txt"; then grep -E '^20[0-9]{2}-' "$run/$name/availability.txt" | tail -6; fi
done
