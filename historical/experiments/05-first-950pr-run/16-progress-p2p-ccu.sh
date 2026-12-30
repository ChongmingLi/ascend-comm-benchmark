set -u
run=/tmp/fusion-bench-950pr.eVGO1n
echo "TIME=$(date -Is)"
for f in "$run/logs/smoke-v3-status.tsv" "$run/logs/collective-execution.tsv" "$run/logs/build-status.txt" "$run/logs/asccomm-host-only.status"; do
  if test -f "$f"; then echo "== $f"; cat "$f"; fi
done
for f in "$run/ccu-smoke/stdout.log" "$run/logs/shmem-mte-s64.out" "$run/logs/shmem-udma-s64.out" "$run/logs/build-asccomm-host-only.log"; do
  if test -f "$f"; then echo "== $f"; tail -15 "$f"; fi
done
ps -eo pid,ppid,etime,pcpu,args | grep -E '(bash build.sh --soc-type Ascend950 --case p2p|bisheng.*p2p_udma|python3 - (2 |4 )?/tmp/fusion-bench-950pr)' | cut -c1-230 | head -17
