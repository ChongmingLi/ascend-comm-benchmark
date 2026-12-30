#!/usr/bin/env bash
# Build and execute one backend in a separate process and SDK environment.
set -eo pipefail
family=$1
action=$2
shift 2
root=$A5_WORK
kit=$A5_KIT
cd "$root"
if [[ "$family" == mpi ]]; then
    if [[ -r "$MPI_HOME/include/mpi.h" && -x "$MPI_HOME/bin/mpirun" && -e "$MPI_HOME/lib/libmpi.so" ]]; then
        "$MPI_HOME/bin/mpirun" --version
        exit 0
    fi
    [[ "$MPI_HOME" == "$root/mpi" ]] || { echo "Incompatible MPI_HOME: $MPI_HOME"; exit 2; }
    tar -xzf "$kit/vendor/mpich-4.1.3.tar.gz" -C "$root"
    mkdir "$root/mpich-build"
    cd "$root/mpich-build"
    "$root/mpich-4.1.3/configure" --prefix="$MPI_HOME" --with-device=ch3:sock --disable-fortran --disable-cxx
    make -j "$A5_BUILD_JOBS"
    make install
    exit
fi

case "$family" in
    direct|pipeline|pipeline_serial) cann_env=$CCU_CANN_ENV ;;
    aicpu|hccl) cann_env=$AICPU_CANN_ENV ;;
    aclnn|ccu_ms) cann_env=$ACLNN_CCU_CANN_ENV ;;
    mte|udma|udma_perf) cann_env=$SHMEM_CANN_ENV ;;
    *) echo "Unknown backend: $family"; exit 2 ;;
esac
unset ASCEND_CUSTOM_OPP_PATH CUSTOM_OP_DIR HCCL_TEST_USE_DEVS HCCL_TEST_PROFILING_PATH
unset ASCEND_RT_VISIBLE_DEVICES ASCEND_VISIBLE_DEVICES HCCL_API_TEST_CAPTURE_MODE
unset ASCEND_HOME_PATH ASCEND_TOOLKIT_HOME ASCEND_CANN_PACKAGE_PATH ASCEND_OPP_PATH
unset HCCL_API_TEST_COMM_ONLY HCCL_API_TEST_ALG_CONFIG HCCL_API_TEST_ALG_OP HCCL_OP_EXPANSION_MODE
unset HCCL_TOPO_FILE_PATH
source "$cann_env" >&2
test -n "$ASCEND_HOME_PATH"
export HCCL_TEST_PROFILING=0
export PATH="$MPI_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$MPI_HOME/lib:$ASCEND_HOME_PATH/lib64:${LD_LIBRARY_PATH:-}"
export HYDRA_LAUNCHER=fork

if [[ "$action" == build ]]; then
    case "$family" in
        direct)
            cmake -S "$root/source/mc2_ccu_direct_bench" -B "$root/ccu" -DMPI_HOME="$MPI_HOME"
            rc=0
            for op in all_gather all_reduce alltoall alltoallv; do
                cmake --build "$root/ccu" --parallel "$A5_BUILD_JOBS" --target "mc2_${op}_test" || rc=1
            done
            exit "$rc"
            ;;
        aicpu|aclnn)
            if [[ "$family" == aicpu ]]; then
                sub=custom_op_aicpu
                bin="$root/source/bin"
            else
                sub=custom_op_ccu
                bin="$root/ccu_aclnn/bin"
            fi
            # The vendor names match, so install each package into its own writable prefix.
            prefix="$root/opp-$family"
            mkdir -p "$prefix"
            export ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH"
            cmake --preset default -S "$root/source/$sub" -B "$root/source/$sub/build_out" \
                  -DASCEND_CANN_PACKAGE_PATH="$ASCEND_CANN_PACKAGE_PATH" -DASCEND_COMPUTE_UNIT=ascend950
            cmake --build "$root/source/$sub/build_out" --parallel "$A5_BUILD_JOBS" --target binary
            cmake --build "$root/source/$sub/build_out" --parallel "$A5_BUILD_JOBS" --target package
            packages=("$root/source/$sub/build_out/"custom_opp_*.run)
            [[ "${#packages[@]}" == 1 && -f "${packages[0]}" ]]
            bash "${packages[0]}" --quiet --install-path="$prefix"
            export ASCEND_CUSTOM_OPP_PATH="$prefix/vendors/customize"
            export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
            test -f "$ASCEND_CUSTOM_OPP_PATH/hccl_api_test_package.info"
            targets=()
            for op in all_gather all_reduce alltoall alltoallv; do targets+=("$bin/${op}_test"); done
            if [[ "$family" == aicpu ]]; then targets+=("$bin/reduce_scatter_test"); fi
            make -k -C "$root/source" -j "$A5_BUILD_JOBS" ASCEND_DIR="$ASCEND_HOME_PATH" \
                 MPI_HOME="$MPI_HOME" CUSTOM_OP_DIR="$CUSTOM_OP_DIR" BIN_DIR="$bin" "${targets[@]}"
            ;;
        hccl)
            src="$ASCEND_HOME_PATH/tools/hccl_test"
            if [[ -f "$src/Makefile" ]]; then
                mkdir "$root/hccl"
                cp -a "$src/." "$root/hccl/"
                make -k -C "$root/hccl" -j "$A5_BUILD_JOBS" MPI_HOME="$MPI_HOME" ASCEND_DIR="$ASCEND_HOME_PATH"
            else
                echo "SDK hccl_test Makefile absent. Will check for installed SDK binaries."
            fi
            ;;
        mte|udma)
            cd "$root/shmem/examples/benchmark"
            export CMAKE_BUILD_PARALLEL_LEVEL="$A5_BUILD_JOBS"
            bash build.sh --soc-type Ascend950 --case p2p --engine "$family" --build-dir "$root/$family"
            ;;
        pipeline|pipeline_serial)
            mode=double
            [[ "$family" != pipeline_serial ]] || mode=serial
            python3 -c 'import sys; from p1_pipeline import build; build((sys.argv[1],))' "$mode"
            ;;
        udma_perf)
            cmake -S "$root/shmem" -B "$root/udma_perf" \
                  -DSOC_TYPE=Ascend950 -DUSE_EXAMPLES=ON -DUSE_UNIT_TEST=OFF -DENABLE_CANN_BUILD=OFF \
                  -DACLSHMEM_RDMA_SUPPORT=OFF -DACLSHMEM_SIMT_SUPPORT=OFF -DPYEXPAND_EXAMPLE=OFF \
                  -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER="$ASCEND_HOME_PATH/bin/bisheng" \
                  -DCMAKE_CXX_COMPILER="$ASCEND_HOME_PATH/bin/bisheng"
            cmake --build "$root/udma_perf" --parallel "$A5_BUILD_JOBS" --target aclshmem_bootstrap_config_store udma_perftest
            ;;
    esac
    exit
fi

case "$family" in
    aicpu|aclnn|ccu_ms)
        vendor=$family
        [[ "$vendor" != ccu_ms ]] || vendor=aclnn
        export ASCEND_CUSTOM_OPP_PATH="$root/opp-$vendor/vendors/customize"
        export CUSTOM_OP_DIR="$ASCEND_CUSTOM_OPP_PATH/op_api"
        export LD_LIBRARY_PATH="$CUSTOM_OP_DIR/lib:$LD_LIBRARY_PATH"
        test -f "$ASCEND_CUSTOM_OPP_PATH/hccl_api_test_package.info"
        ;;
    mte|udma|udma_perf) export LD_LIBRARY_PATH="$root/$family/lib:$LD_LIBRARY_PATH" ;;
esac
exec python3 -u "$kit/suite.py" --worker "$@"
