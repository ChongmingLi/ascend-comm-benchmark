#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
export LC_ALL=C.UTF-8
[[ ! -r ./local.env ]] || source ./local.env
export MPI_HOME="${MPI_HOME:-/usr/local/mpich}"
export CCU_CANN_ENV="${CCU_CANN_ENV:-/usr/local/Ascend/ascend-toolkit/set_env.sh}"
export MTE_CANN_ENV="${MTE_CANN_ENV:-$CCU_CANN_ENV}"
export AICPU_CANN_ENV="${AICPU_CANN_ENV:-$CCU_CANN_ENV}"
export AICPU_VENDOR="${AICPU_VENDOR:-$PWD/opp/vendors/customize}"
export SHMEM_REPO="$PWD/shmem"
export WAIT="${WAIT:-45}"
unset BENCH_SCREENING HCCL_TEST_USE_DEVS
mkdir -p raw logs
task=${1:-help}
shift || true
if [[ "$task" == export ]]; then
    name="npu-results-$(date +%Y%m%d-%H%M%S).tgz"
    tar --exclude='*/nodes' --exclude='*.listener' -czf "$name" raw logs revisions.json *.csv *.py *.sh RUNBOOK.md $(test ! -d earlier || echo earlier)
    sha256sum "$name" > "$name.sha256"
    cat "$name.sha256"
    exit
fi
exec > >(tee -a "logs/$task.log") 2>&1
date -Is
case "$task" in
plans) python3 dispatch.py plans ;;
check)
    python3 -c 'import sys;print(sys.version);assert sys.version_info>=(3,10)'
    python3 dispatch.py plans
    npu-smi info -t topo | tee logs/topology.txt
    npu-smi info > logs/before.txt
    python3 dispatch.py inspect
    echo "CANN: $CCU_CANN_ENV ; MPI: $MPI_HOME"
    source ./p0_env.sh mc2_ccu_direct
    for cmd in cmake g++ make timeout bisheng; do command -v "$cmd"; done
    test -x "$MPI_HOME/bin/mpirun" && test -f "$MPI_HOME/include/mpi.h" || { echo 'Check MPI_HOME'; exit 2; }
    "$MPI_HOME/bin/mpirun" --version | head -20
    echo CHECK_OK ;;
build-ccu)
    source ./p0_env.sh mc2_ccu_direct
    cmake -S source/mc2_ccu_direct_bench -B ccu -DMPI_HOME="$MPI_HOME"
    cmake --build ccu --parallel 4 --target mc2_alltoall_test mc2_all_gather_test mc2_all_reduce_test mc2_alltoallv_test
    sha256sum ccu/bin/* > logs/ccu.sha256 ;;
build-aicpu)
    if [[ ! -f "$AICPU_VENDOR/hccl_api_test_package.info" ]]; then
        [[ "$AICPU_VENDOR" == "$PWD/opp/vendors/customize" ]] || { echo "Invalid vendor"; exit 2; }
        ( source "$AICPU_CANN_ENV"; unset ASCEND_CUSTOM_OPP_PATH CUSTOM_OP_DIR
          bash source/custom_op_aicpu/build.sh
          pkg=(source/custom_op_aicpu/build_out/custom_opp_*.run)
          [[ ${#pkg[@]} == 1 && -f "${pkg[0]}" ]]
          mkdir -p opp
          bash "${pkg[0]}" --quiet --install-path="$PWD/opp" )
    fi
    source ./p0_env.sh aicpu_ts
    make -C source -j3 ASCEND_DIR="$ASCEND_HOME_PATH" MPI_HOME="$MPI_HOME" bin/alltoall_test bin/all_reduce_test bin/all_gather_test bin/alltoallv_test
    sha256sum source/bin/* > logs/aicpu.sha256 ;;
build-mte|mte)
    source "$MTE_CANN_ENV"
    export PATH="$MPI_HOME/bin:$PATH"
    command -v ss
    if [[ "$task" == build-mte ]]; then
        (cd shmem/3rdparty/json && sha256sum -c ../../examples/benchmark/config/json.sha256)
        (cd shmem/examples/benchmark && bash build.sh --soc-type Ascend950 --case p2p --engine mte --build-dir "$SHMEM_REPO/../mte")
        sha256sum mte/bin/shmem_benchmark > logs/mte.sha256
    else
        export LD_LIBRARY_PATH="$PWD/mte/lib:${LD_LIBRARY_PATH:-}"
        python3 p1_mte.py --wait "$WAIT" "$@"
    fi ;;
build-pipe|pipe)
    source ./p0_env.sh mc2_ccu_direct
    if [[ "$task" == build-pipe ]]; then
        python3 p1_pipeline.py --build
        sha256sum serial/build/ubmem_perf double/build/ubmem_perf > logs/pipeline.sha256
    else
        python3 p1_pipeline.py --wait "$WAIT" "$@"
    fi ;;
smoke|main|extension|startup)
    export P0_BACKEND="${1:-mc2_ccu_direct}"
    shift || true
    source ./p0_env.sh "$P0_BACKEND"
    if [[ "$task" == smoke ]]; then
        python3 p0_runner.py smoke --wait "$WAIT" "$@"
    else
        python3 dispatch.py "$task" "$@"
    fi ;;
*) echo 'plans check build-ccu build-aicpu build-mte build-pipe smoke main extension startup mte pipe export'; exit 2 ;;
esac
