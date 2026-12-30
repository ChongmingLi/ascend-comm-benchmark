run=/tmp/fusion-bench-950pr.eVGO1n
target="$run/hccl-two-rank-measured/benchmark_20261228_191959/initial"
date -Is
echo '--- device profiling diagnostics ---'
find "$target" -type f \( -name 'plog-*.log' -o -name 'device-*.log' \) -print0 |
 xargs -0 -r grep -iEn 'profiling.*(fail|error|permission|unavailable)|msprof.*(fail|error|permission|unavailable)|failed.*(profiling|msprof)' |
 sed "s|$run/||" | cut -c1-490 | head -28
echo '--- follow-up state ---'
dir="$run/targeted-p2p-followup"
for f in "$dir/status.tsv" "$dir/ccu-p2p.log" "$dir/udma-native.log"; do
  if test -f "$f"; then echo "=== $f"; tail -9 "$f"; fi
done
if test -f "$run/native-four-rank-retry/availability.txt"; then
    grep -E '^20[0-9]{2}-' "$run/native-four-rank-retry/availability.txt" | tail -5
fi
