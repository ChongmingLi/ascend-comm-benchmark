#!/bin/bash

set -euo pipefail

script_path=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=../scripts/benchmark_environment.sh
source "${script_path}/../scripts/benchmark_environment.sh"
build_dir="${script_path}/build_out"
package_target="${1:-package}"
cann_path="$(hccl_test_cann_root /usr/local/Ascend/cann)"

compute_unit="${HCCL_API_TEST_COMPUTE_UNIT:-ascend950}"

if [ ! -d "${cann_path}" ]; then
    echo "[ERROR] CANN package path does not exist: ${cann_path}" >&2
    echo "        Source the CANN environment, or set ASCEND_HOME_PATH / ASCEND_CANN_PACKAGE_PATH before running build.sh." >&2
    exit 1
fi

if command -v nproc >/dev/null 2>&1; then
    jobs=$(nproc)
else
    jobs=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 8)
fi

hccl_test_use_cann_environment "${cann_path}"
cmake -E remove_directory "${build_dir}"
cmake -S "${script_path}" -B "${build_dir}" --preset=default \
    -DASCEND_CANN_PACKAGE_PATH="${cann_path}" \
    -DASCEND_COMPUTE_UNIT="${compute_unit}" \
    -DHCCL_API_TEST_ALG_OP="${HCCL_API_TEST_ALG_OP:-}" \
    -DHCCL_API_TEST_ALG_CONFIG="${HCCL_API_TEST_ALG_CONFIG:-}"
cmake --build "${build_dir}" --target binary -j"${jobs}"
cmake --build "${build_dir}" --target "${package_target}" -j"${jobs}"

echo "[INFO] custom operator build finished: ${build_dir}"
