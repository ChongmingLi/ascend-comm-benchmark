#!/usr/bin/env bash
# Copyright (c) 2026 Huawei Technologies Co., Ltd.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
MPI_HOME_VALUE=""
ARCH="dav-3510"
JOBS="$(nproc 2>/dev/null || echo 8)"
CLEAN=0

usage()
{
    cat <<EOF
usage: bash build.sh [options]
  --mpi-home <path>   MPI prefix (default: resolve mpi from PATH)
  --arch <arch>       CMAKE_ASC_ARCHITECTURES (default: ${ARCH})
  -j <N>              parallel make jobs (default: ${JOBS})
  --clean             remove the build directory first
  -h, --help          show this help
EOF
}

fatal()
{
    printf '[ERROR] %s\n' "$*" >&2
    exit 1
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mpi-home)
            [[ $# -ge 2 ]] || fatal "--mpi-home requires a value"
            MPI_HOME_VALUE="$2"
            shift 2
            ;;
        --arch)
            [[ $# -ge 2 ]] || fatal "--arch requires a value"
            ARCH="$2"
            shift 2
            ;;
        -j)
            [[ $# -ge 2 ]] || fatal "-j requires a value"
            JOBS="$2"
            shift 2
            ;;
        --clean)
            CLEAN=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            usage
            fatal "unknown option: $1"
            ;;
    esac
done

[[ -n "${ASCEND_HOME_PATH:-}" ]] ||
    fatal "ASCEND_HOME_PATH is not set; source the CANN set_env.sh first"
[[ -x "${ASCEND_HOME_PATH}/bin/atc" || -d "${ASCEND_HOME_PATH}/asc" ]] ||
    fatal "${ASCEND_HOME_PATH} does not look like a CANN toolkit installation"

MC2_INCLUDE_DIR=""
for candidate in "${ASCEND_HOME_PATH}/include" \
    "${ASCEND_HOME_PATH}/asc/include" \
    "${ASCEND_HOME_PATH}/aarch64-linux/asc/include" \
    "${ASCEND_HOME_PATH}/x86_64-linux/asc/include"; do
    if [[ -f "${candidate}/adv_api/hccl/hccl_mc2.h" ]]; then
        MC2_INCLUDE_DIR="${candidate}"
        break
    fi
done
MC2_LIB_DIR=""
for candidate in "${ASCEND_HOME_PATH}/lib64" "${ASCEND_HOME_PATH}/aarch64-linux/lib64"; do
    if [[ -f "${candidate}/libmc2_client.so" ]]; then
        MC2_LIB_DIR="${candidate}"
        break
    fi
done
[[ -n "${MC2_INCLUDE_DIR}" ]] ||
    fatal "adv_api/hccl/hccl_mc2.h was not found under ${ASCEND_HOME_PATH}/include or ${ASCEND_HOME_PATH}/asc/include; ASCEND_HOME_PATH must point at a CANN package that provides the MC2 direct-launch API"
[[ -n "${MC2_LIB_DIR}" ]] ||
    fatal "libmc2_client.so not found under ${ASCEND_HOME_PATH}/lib64 or ${ASCEND_HOME_PATH}/aarch64-linux/lib64"
# libmc2_client.so carries a DT_NEEDED on the compat shim of the same package.
[[ -f "${MC2_LIB_DIR}/libmc2_compat.so" ]] ||
    fatal "libmc2_compat.so not found under ${MC2_LIB_DIR}"

if command -v readelf >/dev/null 2>&1; then
    # Captured first: `readelf | grep -q` would trip pipefail through SIGPIPE.
    mc2_symbols="$(readelf --dyn-syms -W "${MC2_LIB_DIR}/libmc2_client.so" 2>/dev/null || true)"
    for required_symbol in Mc2AcquireCcResCtx Mc2CcKernelLaunch Mc2GetCcArgs CheckOpResSufficient; do
        grep -qE " ${required_symbol}\$" <<<"${mc2_symbols}" ||
            fatal "${MC2_LIB_DIR}/libmc2_client.so does not export ${required_symbol}; ASCEND_HOME_PATH must point at a CANN package that provides the MC2 direct-launch API"
    done
fi

if (( CLEAN == 1 )); then
    rm -rf "${BUILD_DIR}"
fi
mkdir -p "${BUILD_DIR}"

CMAKE_ARGS=(
    -S "${SCRIPT_DIR}"
    -B "${BUILD_DIR}"
    "-DCMAKE_ASC_ARCHITECTURES=${ARCH}"
    "-DMC2_INCLUDE_DIR=${MC2_INCLUDE_DIR}"
    "-DMC2_LIB_DIR=${MC2_LIB_DIR}"
)
if [[ -n "${MPI_HOME_VALUE}" ]]; then
    CMAKE_ARGS+=("-DMPI_HOME=${MPI_HOME_VALUE}")
fi

printf '[INFO] ASCEND_HOME_PATH=%s\n' "${ASCEND_HOME_PATH}"
printf '[INFO] MC2_INCLUDE_DIR=%s\n' "${MC2_INCLUDE_DIR}"
printf '[INFO] MC2_LIB_DIR=%s\n' "${MC2_LIB_DIR}"
printf '[INFO] arch=%s jobs=%s\n' "${ARCH}" "${JOBS}"

cmake "${CMAKE_ARGS[@]}"
make -C "${BUILD_DIR}" -j "${JOBS}"

printf '[INFO] binaries:\n'
ls -1 "${BUILD_DIR}/bin"
