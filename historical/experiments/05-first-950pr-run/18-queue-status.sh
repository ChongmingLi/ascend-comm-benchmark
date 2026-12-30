run=/tmp/fusion-bench-950pr.eVGO1n
date -Is
cat "$run/logs/smoke-v3-status.tsv"
for phase in ccu-smoke shmem-mte shmem-udma hccl-two-rank-measured hccl-four-rank-sweep; do
  find "$run" -maxdepth 3 -path "$run/$phase*" -type f | tail -4
  if test -f "$run/logs/$phase-availability.txt"; then echo "--- $phase"; grep -E '^20[0-9]{2}-' "$run/logs/$phase-availability.txt" | tail -3; fi
done
tail -6 "$run/logs/build-status.txt"
tail -5 "$run/logs/build-asccomm-host-only.log"
