declare -r run=/tmp/fusion-bench-950pr.eVGO1n
echo '=== Table fields ==='
npu-smi info | python3 -c 'import sys; [print(repr(x.split("|"))) for x in sys.stdin if "0000:" in x or "Ascend950PR" in x]'
echo '=== Per-card utilization fields ==='
for n in 0 1 2 3; do echo "dev=$n"; npu-smi info -t usages -i "$n" | grep -E 'NPU Utilization|Aivector'; done
echo '=== Live queues ==='
ps -eo pid,ppid,args | grep -E '^ *[0-9]+ +[0-9]+ (python3 - /tmp/fusion-bench-950pr|.*shmem_benchmark|.*ubmem_perf|.*mpirun)' | cut -c1-240 | head -22
tail -6 "$run/logs/build-status.txt"
