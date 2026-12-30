set -u
date -Is
hostname
id
pwd
echo '--- DEVICE VISIBILITY ---'
printenv ASCEND_RT_VISIBLE_DEVICES ASCEND_HOME_PATH ASCEND_CANN_PACKAGE_PATH || true
npu-smi info
npu-smi info -t topo
for n in 0 1 2 3; do npu-smi info -t usages -i "$n" 2>&1 | head -25; done
echo '--- TOOLS ---'
command -v npu-smi cmake gcc python3 hccn_tool || true
ls -ld /dev/davinci* /opt/ascend-sdks/9.2.1/ascend-toolkit /opt/ascend-sdks/cann93/ascend-toolkit /usr/local/Ascend/ascend-toolkit
echo '--- NPU SOFTWARE AND REPOS ---'
for d in /opt/ascend-sdks/9.2.1/ascend-toolkit /opt/ascend-sdks/cann93/ascend-toolkit /usr/local/Ascend/ascend-toolkit; do
  echo "$d"
  readlink -f "$d"
  ls -l "$d/set_env.sh" "$d/latest/lib64/libhcomm.so" || true
done
for r in asc-comm hccl_api_test shmem codeAgent; do
  d="/home/benchmark/$r"
  echo "--- $r ---"
  if test -d "$d"; then
    git -C "$d" rev-parse HEAD
    git -C "$d" status --short -uno
    find "$d" -maxdepth 5 -type f \( -name '*udma_perftest' -o -name 'mte_perftest' -o -name 'ubmem_perf' -o -name '*p2p*worker*' -o -name '*all*test' \) | head -25
  fi
done
ls -ld /usr/local/mpich /home/benchmark /tmp

