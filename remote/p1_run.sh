#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
mode="$1"
shift
export SHMEM_REPO="${SHMEM_REPO:-/home/benchmark/shmem}"
case "$mode" in
    mte|build-mte)
        source "${MTE_CANN_ENV:-/opt/ascend-sdks/9.2.1/ascend-toolkit/set_env.sh}"
        export PATH="${MPI_HOME:-/usr/local/mpich}/bin:$PATH"
        if [[ "$mode" == build-mte ]]; then
            test "$(git -C "$SHMEM_REPO" rev-parse HEAD)" = c6a1fff90385e044347ff921ec9db1a27c731d27
            git -C "$SHMEM_REPO" diff --quiet HEAD -- examples/benchmark src include
            dest="$PWD/mte"
            (cd "$SHMEM_REPO/examples/benchmark" && bash build.sh --soc-type Ascend950 --case p2p --engine mte --build-dir "$dest")
            sha256sum mte/bin/shmem_benchmark > mte.sha256
        else
            export LD_LIBRARY_PATH="$PWD/mte/lib:${LD_LIBRARY_PATH:-}"
            python3 p1_mte.py "$@"
        fi ;;
    pipeline|build-pipeline)
        source ./p0_env.sh mc2_ccu_direct
        if [[ "$mode" == build-pipeline ]]; then
            python3 p1_pipeline.py --build
            sha256sum serial/build/ubmem_perf double/build/ubmem_perf > pipeline.sha256
        else
            python3 p1_pipeline.py "$@"
        fi ;;
    *) echo "Expected build-mte, build-pipeline, mte or pipeline" >&2; exit 2 ;;
esac
