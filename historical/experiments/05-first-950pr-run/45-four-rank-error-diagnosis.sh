set -u
run=/tmp/fusion-bench-950pr.eVGO1n
case_dir="$run/native-four-rank-verified/hccl-allgather"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
date -Is
test_root="$ASCEND_HOME_PATH/tools/hccl_test"
p=$(find "$test_root" -name 'hccl_allgather_rootinfo_test.cc' | head -1)
echo "source=$p"
if test -n "$p"; then nl -ba "$p" | sed -n '148,166p'; fi
find "$ASCEND_HOME_PATH" -maxdepth 4 -name 'hccl_types.h' -print | while read -r file; do grep -n -E 'HCCL_[A-Z_]+.*(= 15|=15|TIMEOUT)' "$file" | head -8; done
echo '--- rank manifests ---'
grep -h -E '^(global_rank|local_rank|physical_device|visible_device|node_key|pid)' "$case_dir/rank_manifests/"*.env | sort
echo '--- current own log errors ---'
find "$case_dir" -name 'plog-*.log' -print0 | xargs -0 -r grep -iEn 'E[0-9]{5}|\[ERROR\]|resource|timeout' | cut -c1-450 | head -30
echo '--- four-case progress ---'
test ! -f "$run/native-four-rank-verified/status.tsv" || cat "$run/native-four-rank-verified/status.tsv"
