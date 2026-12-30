set -u
run=/tmp/fusion-bench-950pr.eVGO1n
printf 'TIME='; date -Is
for f in "$run"/logs/{build-status.txt,smoke-v3-status.tsv,collective-execution.tsv}; do
  if test -f "$f"; then echo "=== $f"; cat "$f"; fi
done
for p in "$run"/ubmem-v3-s* "$run"/ccu-smoke "$run"/shmem-*-s* "$run"/hccl-two-rank-measured "$run"/hccl-four-rank-sweep; do
  if test -d "$p"; then echo "=== $p"; find "$p" -maxdepth 2 -type f | head -10; test ! -f "$p/stdout.log" || tail -9 "$p/stdout.log"; fi
done
for a in "$run"/logs/*v3-availability.txt "$run"/logs/{ccu-smoke,shmem-mte,shmem-udma,hccl-two-rank-measured,hccl-four-rank-sweep}-availability.txt; do
  if test -f "$a"; then echo "=== $a"; grep -E '^20[0-9]{2}-' "$a" | tail -3; fi
done
tail -5 "$run/logs/build-udma.log"
