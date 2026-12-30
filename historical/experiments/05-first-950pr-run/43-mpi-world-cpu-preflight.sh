set -euo pipefail
run=/tmp/fusion-bench-950pr.eVGO1n
repo=/home/benchmark/hccl_api_test
mkdir "$run/mpi-world-preflight"
cd "$run/mpi-world-preflight"
cat > world.c <<'C'
#include <mpi.h>
#include <stdio.h>
int main(int argc, char **argv)
{
    int rank = -1;
    int size = 0;
    if (MPI_Init(&argc, &argv) != MPI_SUCCESS) {
        return 1;
    }
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    printf("actual_world=%d rank=%d\n", size, rank);
    MPI_Finalize();
    return size == 4 ? 0 : 2;
}
C
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3 HCCL_TEST_PROFILING=0
export LD_LIBRARY_PATH="/usr/local/mpich/lib:${LD_LIBRARY_PATH:-}"
/usr/local/mpich/bin/mpicc -o world world.c
ldd ./world | grep -E 'libmpi|libpmi' | tee ldd.txt
/usr/local/mpich/bin/mpirun -n 4 "$repo/scripts/run_mpi_rank_isolated.sh" "$PWD" 4 1 -- "$PWD/world" </dev/null | tee stdout.log
test "$(grep -c '^actual_world=4 rank=' stdout.log)" -eq 4
find rank_manifests -name 'rank_*.env' -print | sort
