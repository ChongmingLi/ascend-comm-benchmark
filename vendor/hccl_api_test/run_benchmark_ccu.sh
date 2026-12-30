#!/usr/bin/env bash
#
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
#
# Run isolated HCCL/hccl_api_test CCU profiling sweeps, analyze the raw PROF
# directories, and retry missing probe data or anomalous start skew. Supports single-
# node and multi-node runs; multi-node artifacts are collected with rsync.

set -Eeuo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
readonly INVOCATION_DIR="$(pwd -P)"

# shellcheck source=scripts/benchmark_environment.sh
source "${SCRIPT_DIR}/scripts/benchmark_environment.sh"

MODE="all"
COMM_ONLY=0
CCU_MODE="ccu_sched"
SOC_TARGET="a5"
COMPUTE_UNIT="ascend950"
SYNC_MODE="mpi"
BATCH_MODE=1
NODE_BOOT_IDS=""
OPS_OPTION="allgather,reducescatter,allreduce,alltoall,alltoallv"
DTYPES_OPTION="int8,fp16,fp32,bf16"
DTYPES_OPTION_SET=0
NPUS=8
NPUS_PER_NODE=8
HOSTFILE=""
SSH_USER="root"
ENABLE_MULTINODE_SKEW_RETRY=0
MIN_BYTES="16"
MAX_BYTES="33554432"
STEP_FACTOR="2"
MPICH_DIR="$(hccl_test_mpi_root)"
TOPO_FILE="/mnt/hccl/topo.json"
HCCL_SKEW_THRESHOLD_US="200"
API_SKEW_THRESHOLD_US="50"
FORCED_ALG=""
SKIP_BUILD=0
REBUILD=0
DRY_RUN=0
CHECK_ONLY=0
RETRY_ENABLED=0
PROBE_RETRY_ENABLED=1
COLLECT_ALG=0
NPUS_EXPLICIT=0
# Maximum start-skew retry attempts for each path/operator/dtype/size.
# Edit this value directly when a different retry budget is needed.
MAX_RETRIES=5
# Probe gaps use fresh single-size jobs, independently of start-skew retries.
MAX_PROBE_RETRIES=3
# Maximum wall-clock time for one mpirun test case. This protects setup,
# collective initialization, measured execution, and process teardown.
CASE_TIMEOUT_SECONDS=180
# Grace period after SIGTERM before GNU timeout escalates to SIGKILL.
CASE_KILL_GRACE_SECONDS=10
# Retry and timeout policy for collecting node-local profiling artifacts after
# a successful multi-node MPI job. These are internal constants by design.
ARTIFACT_SYNC_RETRIES=3
ARTIFACT_SYNC_TIMEOUT_SECONDS=600
SSH_CONNECT_TIMEOUT_SECONDS=10

readonly WARMUP_ITERS=10
readonly MEASURED_ITERS=20
readonly PARSER_JOBS=4

readonly -a ALL_OP_ALIASES=(
    "allgather"
    "reducescatter"
    "allreduce"
    "alltoall"
    "alltoallv"
    "alltoallv_write"
)
readonly -a ALL_OP_NAMES=(
    "AllGather"
    "ReduceScatter"
    "AllReduce"
    "AllToAll"
    "AllToAllV"
    "AllToAllVWrite"
)
readonly -a ALL_OP_BINARIES=(
    "all_gather_test"
    "reduce_scatter_test"
    "all_reduce_test"
    "alltoall_test"
    "alltoallv_test"
    "alltoallv_write_test"
)
declare -a OP_ALIASES=()
declare -a OP_NAMES=()
declare -a OP_BINARIES=()
declare -a SELECTED_DTYPES=()
declare -a HCCL_DTYPES=()
declare -a API_DTYPES=()
declare -a HOSTFILE_HOSTS=()
SELECTED_OPS_CSV=""
SELECTED_OP_NAMES_CSV=""
SELECTED_DTYPES_CSV=""

readonly PYTHON_BIN="${PYTHON_BIN:-python3}"
readonly MAKE_BIN="${MAKE_BIN:-make}"
readonly ANALYZER_PATH="${BENCHMARK_ANALYZER:-${SCRIPT_DIR}/scripts/analyze_hccl_ccu_profiling.py}"
readonly RANK_WRAPPER_PATH="${SCRIPT_DIR}/scripts/run_mpi_rank_isolated.sh"
MSPROF_BIN="${MSPROF_BIN:-}"

RUN_DIR=""
FINAL_CSV=""
BENCHMARK_LOG=""
HCCL_TEST_ROOT=""
ASCEND_DIR=""
HCCL_DIR="${HCCL_DIR:-}"
CUSTOM_OP_ROOT=""
CUSTOM_OP_VENDOR_ROOT=""
HAD_ISSUES=0
HCCL_READY=0
API_READY=0
RETRY_CASE_COUNT=0
TIMEOUT_BIN=""
MULTI_NODE=0
NODE_COUNT=1
RUN_OVERVIEW_ACTIVE=0
RUN_PHASE="not_started"
PHASE_STARTED_NS=""
PHASE_CASE=""

# Diagnostic timers never replace an execution error or alter measurement clocks.
set_run_phase()
{
    local next_phase="$1"
    local next_case="${2:-}"
    local now
    now="$(monotonic_time_ns)"
    if [[ -n "${RUN_DIR}" && -n "${PHASE_STARTED_NS}" ]]; then
        local -a timing_args=(record --root "${RUN_DIR}" --phase "${RUN_PHASE}"
            --start-ns "${PHASE_STARTED_NS}" --end-ns "${now}")
        [[ -z "${PHASE_CASE}" ]] || timing_args+=(--case "${PHASE_CASE}")
        if ! "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/benchmark_phase_timings.py" "${timing_args[@]}"; then
            log_warning "could not record phase timing: ${RUN_PHASE}"
        fi
    fi
    RUN_PHASE="${next_phase}"
    PHASE_CASE="${next_case}"
    PHASE_STARTED_NS="${now}"
}

configure_collection_diagnosis()
{
    # Internal partition controls belong to this invocation, never its parent shell.
    unset HCCL_TEST_CCU_PARTITION_SIZES HCCL_TEST_CCU_STARTUP_EXEMPT HCCL_TEST_CCU_ENTRY_CAPTURE HCCL_TEST_NODE_BOOT_IDS
    case "${MC2_BENCH_CCU_PROBE_RETRY_DISABLE:-0}" in
        0) ;;
        1) PROBE_RETRY_ENABLED=0; log_info "CCU probe recollection disabled for diagnosis; original coverage remains visible" ;;
        *) fatal "MC2_BENCH_CCU_PROBE_RETRY_DISABLE must be 0 or 1" ;;
    esac
}

usage()
{
    cat <<'EOF'
Usage: bash run_benchmark_ccu.sh [options]

Options:
  --mode <hccl|api|all>              Run HCCL only, API only, or both (default: all)
      --ccu-mode <ccu_sched|ccu_ms>  CCU expansion mode (default: ccu_sched)
      --sync <device|mpi>            API measured-loop rank sync: device dual-stream
                                     gate (align op on control stream) or MPI
                                     allreduce (default: mpi). Only passed to the
                                     API binaries; HCCL baseline is unaffected.
      --batch-mode <0|1>             API data-size execution mode: one MPI job per
                                     size (0) or one job for the range (1, default)
      --ops <op1,op2,...>            Operators to run (default: allgather,
                                     reducescatter,allreduce,alltoall,alltoallv;
                                     alltoallv_write targets CcuHalfAll2AllVMesh1D
                                     and is API-only)
  -d, --dtypes <dtype1,dtype2,...>   Data types to run (default:
                                     int8,fp16,fp32,bf16)
  -n, --ranks <count>                Total MPI rank count (default: 8)
  -p, --npus-per-node <count>        Local NPU count per node (default: 8)
      --hostfile <file>              MPICH hostfile; required for multi-node runs
      --ssh-user <user>              SSH user used to collect remote artifacts
                                     (default: root)
      --enable-multinode-skew-retry  Retry multi-node anomalies using the worst
                                     within-node Rank start skew
  -b, --minbytes <size>              Minimum data size (default: 16)
  -e, --maxbytes <size>              Maximum data size (default: 33554432)
  -f, --stepfactor <factor>          Multiplicative size factor (default: 2)
      --mpich-dir <dir>              MPI root; overrides MPI_HOME / MPI_PATH
      --topo-file <file>             HCCL topology JSON (default: /mnt/hccl/topo.json)
      --hccl-skew-threshold-us <us>  HCCL absolute skew threshold (default: 200)
      --api-skew-threshold-us <us>   API absolute skew threshold (default: 50)
      --soc <a5|a6>                  Target SoC (default: a5). a6 uses
                                     ASCEND_COMPUTE_UNIT=ascend960dt.
      --alg <config>                 Request an algorithm for one API operator,
                                     e.g. 'sole[mesh]' or 'parallel[mesh,nhr]'
                                     (support and fallback are decided by the SDK)
      --collect-alg                  Collect api算法/hccl算法 in a separate
                                     pass (DEBUG logs, no profiling) and append
                                     them to the final CSV. The measured run keeps
                                     the normal log level, so its performance is
                                     not affected. Disabled by default.
      --comm-only                    Enable KFC probes and export per-stage timings;
                                     accept >=50%, or >=25% with >=10 samples;
                                     recollect other points
                                     in up to 3 fresh single-size MPI jobs.
      --retry                        Retry high-skew cases (default: disabled)
      --no-retry                     Disable start-skew and missing-probe retries
      --skip-build                   Reuse an installed automatic-selection
                                     CCU custom-op package and test binaries
      --rebuild                      Force rebuild/install of operators and test programs
      --dry-run                      Preview the test plan without build/install/MPI
      --check                        Preview and check local prerequisites; no MPI
  -h, --help                         Show this help

Environment:
  MSPROF_BIN                         Optional path to CANN msprof. CCU
                                     profiles are exported before parsing.
  HCCL_DIR                            Optional Host HCCL package root. Use a
                                      matching base CANN package when the active
                                      asc-devkit package has no public HCCL SDK.

CANN environment:
  Reuse ASCEND_HOME_PATH, or ASCEND_CANN_PACKAGE_PATH when ASCEND_HOME_PATH is unset.
  When both differ, ASCEND_HOME_PATH takes precedence for build and run.
MPI selection:
  --mpich-dir overrides MPI_HOME, then MPI_PATH. Otherwise use an installed
  /usr/local/mpich or /usr/local/mpi/mpich (fallback: /usr/local/mpich).

Examples:
  bash run_benchmark_ccu.sh
  bash run_benchmark_ccu.sh --mode api
  bash run_benchmark_ccu.sh --mode api --ccu-mode ccu_ms
  bash run_benchmark_ccu.sh --mode api --ops allgather --alg 'sole[mesh]'
  bash run_benchmark_ccu.sh --mode api --skip-build
  bash run_benchmark_ccu.sh --mode hccl -n 2 -p 2 -b 16 -e 64 -f 2
  bash run_benchmark_ccu.sh --mode api --ops allgather -d int8,fp16 \
    -n 16 -p 8 --hostfile ./hostfile --ssh-user root --skip-build \
    -b 16 -e 32M -f 2

Multi-node prerequisites:
  Disable firewalls, configure passwordless SSH, set HCCL_SOCKET_IFNAME,
  deploy identical artifacts (repository, CCU custom-op package, test
  binaries, and the topology file) at the same absolute paths on every
  node, and use --skip-build. The first hostfile entry must be the launch
  node. Node-local profiling is collected with rsync; msprof export runs
  on the launch node after collection. --alg is unavailable for multi-node
  runs. Multi-node anomaly retries require --enable-multinode-skew-retry
  (which implies --retry).
EOF
}

fatal()
{
    echo "[FATAL] $*" >&2
    exit 2
}

log_info()
{
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [INFO] $*"
}

log_warning()
{
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] [WARNING] $*" >&2
}

mark_issue()
{
    HAD_ISSUES=1
    log_warning "$*"
}

monotonic_time_ns()
{
    "${PYTHON_BIN}" -c \
        'import time; print(time.clock_gettime_ns(time.CLOCK_MONOTONIC))'
}

format_duration_ns()
{
    local elapsed_ns="$1"
    "${PYTHON_BIN}" - "${elapsed_ns}" <<'PY'
import sys

elapsed_ns = max(0, int(sys.argv[1]))
elapsed_seconds = elapsed_ns / 1_000_000_000
hours, remainder = divmod(elapsed_seconds, 3600)
minutes, seconds = divmod(remainder, 60)
print(
    f"{int(hours):02d}:{int(minutes):02d}:{seconds:06.3f} "
    f"({elapsed_seconds:.3f}s)"
)
PY
}

file_size_bytes()
{
    local path="$1"
    if [[ ! -f "${path}" ]]; then
        printf '0'
        return
    fi
    wc -c <"${path}" | tr -d '[:space:]'
}

truncate_file_to_size()
{
    local path="$1"
    local size="$2"
    "${PYTHON_BIN}" - "${path}" "${size}" <<'PY'
import sys
from pathlib import Path

_, path_text, size_text = sys.argv
path = Path(path_text)
with path.open("r+b") as handle:
    handle.truncate(int(size_text))
PY
}

write_case_status()
{
    local case_dir="$1"
    local status="$2"
    local path_type="$3"
    local operator="$4"
    local dtype="$5"
    local min_bytes="$6"
    local max_bytes="$7"
    local exit_code="$8"
    local elapsed_ns="$9"
    local status_path="${case_dir}/case_status.txt"
    local temp_path="${status_path}.tmp.$$"

    {
        printf 'status=%s\n' "${status}"
        printf 'path_type=%s\n' "${path_type}"
        printf 'operator=%s\n' "${operator}"
        printf 'dtype=%s\n' "${dtype}"
        printf 'min_bytes=%s\n' "${min_bytes}"
        printf 'max_bytes=%s\n' "${max_bytes}"
        [[ -z "${partition_sizes:-}" ]] || printf 'partition_sizes=%s\n' "${partition_sizes}"
        printf 'accelerator=%s\n' "${CCU_MODE}"
        printf 'sync=%s\n' "${SYNC_MODE}"
        printf 'exit_code=%s\n' "${exit_code}"
        printf 'elapsed_ns=%s\n' "${elapsed_ns}"
    } >"${temp_path}"
    mv -f "${temp_path}" "${status_path}"
}

read_case_status()
{
    local status_path="$1/case_status.txt"
    [[ -f "${status_path}" ]] || return 1
    local status
    status="$(sed -n 's/^status=//p' "${status_path}" | head -n 1)"
    [[ -n "${status}" ]] || return 1
    printf '%s' "${status}"
}

resolve_timeout_binary()
{
    local candidate
    for candidate in timeout gtimeout; do
        if command -v "${candidate}" >/dev/null 2>&1; then
            TIMEOUT_BIN="$(command -v "${candidate}")"
            break
        fi
    done
    [[ -n "${TIMEOUT_BIN}" ]] ||
        fatal "GNU timeout is required to enforce the ${CASE_TIMEOUT_SECONDS}s case timeout"

    local help_text
    help_text="$("${TIMEOUT_BIN}" --help 2>&1 || true)"
    if [[ "${help_text}" != *"--kill-after"* ||
        "${help_text}" != *"--signal"* ]]; then
        fatal "${TIMEOUT_BIN} is not GNU timeout or lacks --signal/--kill-after support"
    fi
}

resolve_msprof_binary()
{
    if [[ -n "${MSPROF_BIN}" ]]; then
        [[ -x "${MSPROF_BIN}" ]] ||
            fatal "MSPROF_BIN is not executable: ${MSPROF_BIN}"
        MSPROF_BIN="$(cd -- "$(dirname -- "${MSPROF_BIN}")" && pwd -P)/$(basename -- "${MSPROF_BIN}")"
        export MSPROF_BIN
        return
    fi

    local candidate
    for candidate in \
        "${ASCEND_DIR}/tools/profiler/bin/msprof" \
        "${ASCEND_DIR}/tools/profiler/bin/msprof.py"; do
        if [[ -x "${candidate}" ]]; then
            MSPROF_BIN="${candidate}"
            export MSPROF_BIN
            return
        fi
    done
    if command -v msprof >/dev/null 2>&1; then
        MSPROF_BIN="$(command -v msprof)"
        export MSPROF_BIN
        return
    fi
    fatal "CCU profiling requires msprof; add it to PATH or set MSPROF_BIN"
}

require_option_value()
{
    local option="$1"
    local remaining="$2"
    if (( remaining < 2 )); then
        fatal "${option} requires a value"
    fi
}

parse_arguments()
{
    while (( $# > 0 )); do
        case "$1" in
            --mode)
                require_option_value "$1" "$#"
                MODE="$2"
                shift 2
                ;;
            --mode=*)
                MODE="${1#*=}"
                shift
                ;;
            --ccu-mode)
                require_option_value "$1" "$#"
                CCU_MODE="$2"
                shift 2
                ;;
            --ccu-mode=*)
                CCU_MODE="${1#*=}"
                shift
                ;;
            --sync)
                require_option_value "$1" "$#"
                SYNC_MODE="$2"
                shift 2
                ;;
            --sync=*)
                SYNC_MODE="${1#*=}"
                shift
                ;;
            --batch-mode)
                require_option_value "$1" "$#"
                BATCH_MODE="$2"
                shift 2
                ;;
            --batch-mode=*)
                BATCH_MODE="${1#*=}"
                shift
                ;;
            --ops)
                require_option_value "$1" "$#"
                OPS_OPTION="$2"
                shift 2
                ;;
            --ops=*)
                OPS_OPTION="${1#*=}"
                shift
                ;;
            -d|--dtypes)
                require_option_value "$1" "$#"
                DTYPES_OPTION="$2"
                DTYPES_OPTION_SET=1
                shift 2
                ;;
            --dtypes=*)
                DTYPES_OPTION="${1#*=}"
                DTYPES_OPTION_SET=1
                shift
                ;;
            -n|--ranks)
                require_option_value "$1" "$#"
                NPUS="$2"
                NPUS_EXPLICIT=1
                shift 2
                ;;
            --ranks=*)
                NPUS="${1#*=}"
                NPUS_EXPLICIT=1
                shift
                ;;
            -p|--npus-per-node)
                require_option_value "$1" "$#"
                NPUS_PER_NODE="$2"
                shift 2
                ;;
            --npus-per-node=*)
                NPUS_PER_NODE="${1#*=}"
                shift
                ;;
            --hostfile)
                require_option_value "$1" "$#"
                HOSTFILE="$2"
                shift 2
                ;;
            --hostfile=*)
                HOSTFILE="${1#*=}"
                shift
                ;;
            --ssh-user)
                require_option_value "$1" "$#"
                SSH_USER="$2"
                shift 2
                ;;
            --ssh-user=*)
                SSH_USER="${1#*=}"
                shift
                ;;
            --enable-multinode-skew-retry)
                ENABLE_MULTINODE_SKEW_RETRY=1
                shift
                ;;
            -b|--minbytes)
                require_option_value "$1" "$#"
                MIN_BYTES="$2"
                shift 2
                ;;
            --minbytes=*)
                MIN_BYTES="${1#*=}"
                shift
                ;;
            -e|--maxbytes)
                require_option_value "$1" "$#"
                MAX_BYTES="$2"
                shift 2
                ;;
            --maxbytes=*)
                MAX_BYTES="${1#*=}"
                shift
                ;;
            -f|--stepfactor)
                require_option_value "$1" "$#"
                STEP_FACTOR="$2"
                shift 2
                ;;
            --stepfactor=*)
                STEP_FACTOR="${1#*=}"
                shift
                ;;
            --mpich-dir)
                require_option_value "$1" "$#"
                MPICH_DIR="$2"
                shift 2
                ;;
            --mpich-dir=*)
                MPICH_DIR="${1#*=}"
                shift
                ;;
            --topo-file)
                require_option_value "$1" "$#"
                TOPO_FILE="$2"
                shift 2
                ;;
            --topo-file=*)
                TOPO_FILE="${1#*=}"
                shift
                ;;
            --hccl-skew-threshold-us)
                require_option_value "$1" "$#"
                HCCL_SKEW_THRESHOLD_US="$2"
                shift 2
                ;;
            --hccl-skew-threshold-us=*)
                HCCL_SKEW_THRESHOLD_US="${1#*=}"
                shift
                ;;
            --api-skew-threshold-us)
                require_option_value "$1" "$#"
                API_SKEW_THRESHOLD_US="$2"
                shift 2
                ;;
            --api-skew-threshold-us=*)
                API_SKEW_THRESHOLD_US="${1#*=}"
                shift
                ;;
            --soc)
                require_option_value "$1" "$#"
                SOC_TARGET="$2"
                shift 2
                ;;
            --soc=*)
                SOC_TARGET="${1#*=}"
                shift
                ;;
            --alg)
                require_option_value "$1" "$#"
                FORCED_ALG="$2"
                [[ -n "${FORCED_ALG}" ]] || fatal "--alg must not be empty"
                shift 2
                ;;
            --alg=*)
                FORCED_ALG="${1#*=}"
                [[ -n "${FORCED_ALG}" ]] || fatal "--alg must not be empty"
                shift
                ;;
            --collect-alg)
                COLLECT_ALG=1
                shift
                ;;
            --comm-only)
                COMM_ONLY=1
                shift
                ;;
            --retry)
                RETRY_ENABLED=1
                PROBE_RETRY_ENABLED=1
                shift
                ;;
            --no-retry)
                RETRY_ENABLED=0
                PROBE_RETRY_ENABLED=0
                shift
                ;;
            --rebuild)
                REBUILD=1
                shift
                ;;
            --dry-run)
                DRY_RUN=1
                shift
                ;;
            --check)
                CHECK_ONLY=1
                shift
                ;;
            --skip-build)
                SKIP_BUILD=1
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                fatal "unknown option: $1"
                ;;
        esac
    done
}

csv_contains()
{
    local csv="$1"
    local value="$2"
    [[ ",${csv}," == *",${value},"* ]]
}

join_by_comma()
{
    local result=""
    local value
    for value in "$@"; do
        if [[ -n "${result}" ]]; then
            result+=","
        fi
        result+="${value}"
    done
    printf '%s' "${result}"
}

configure_selections()
{
    local normalized_ops
    normalized_ops="$(
        printf '%s' "${OPS_OPTION}" |
            tr '[:upper:]' '[:lower:]' |
            tr -d '[:space:]'
    )"
    [[ -n "${normalized_ops}" ]] || fatal "--ops must not be empty"

    local -a requested_ops=()
    IFS=',' read -r -a requested_ops <<<"${normalized_ops}"
    local requested_op
    local index
    for requested_op in "${requested_ops[@]}"; do
        [[ -n "${requested_op}" ]] || fatal "--ops contains an empty item"
        local matched_index=""
        for index in "${!ALL_OP_ALIASES[@]}"; do
            if [[ "${ALL_OP_ALIASES[index]}" == "${requested_op}" ]]; then
                matched_index="${index}"
                break
            fi
        done
        [[ -n "${matched_index}" ]] ||
            fatal "unsupported operator in --ops: ${requested_op}"
        if ! csv_contains "${SELECTED_OPS_CSV}" "${requested_op}"; then
            OP_ALIASES+=("${ALL_OP_ALIASES[matched_index]}")
            OP_NAMES+=("${ALL_OP_NAMES[matched_index]}")
            OP_BINARIES+=("${ALL_OP_BINARIES[matched_index]}")
            SELECTED_OPS_CSV="$(join_by_comma "${OP_ALIASES[@]}")"
        fi
    done
    (( ${#OP_ALIASES[@]} > 0 )) || fatal "--ops selected no operators"
    SELECTED_OP_NAMES_CSV="$(join_by_comma "${OP_NAMES[@]}")"

    local normalized_dtypes
    normalized_dtypes="$(
        printf '%s' "${DTYPES_OPTION}" |
            tr '[:upper:]' '[:lower:]' |
            tr -d '[:space:]'
    )"
    [[ -n "${normalized_dtypes}" ]] || fatal "--dtypes must not be empty"

    local -a requested_dtypes=()
    IFS=',' read -r -a requested_dtypes <<<"${normalized_dtypes}"
    local dtype
    for dtype in "${requested_dtypes[@]}"; do
        [[ -n "${dtype}" ]] || fatal "--dtypes contains an empty item"
        if [[ "${dtype}" == "bfp16" ]]; then
            dtype="bf16"
        fi
        case "${dtype}" in
            int8|fp16|fp32|bf16) ;;
            *) fatal "unsupported data type in --dtypes: ${dtype}" ;;
        esac
        if ! csv_contains "${SELECTED_DTYPES_CSV}" "${dtype}"; then
            SELECTED_DTYPES+=("${dtype}")
            API_DTYPES+=("${dtype}")
            if [[ "${dtype}" != "bf16" ]]; then
                HCCL_DTYPES+=("${dtype}")
            fi
            SELECTED_DTYPES_CSV="$(join_by_comma "${SELECTED_DTYPES[@]}")"
        fi
    done
    (( ${#SELECTED_DTYPES[@]} > 0 )) || fatal "--dtypes selected no data types"

    if [[ "${MODE}" == "hccl" && "${DTYPES_OPTION_SET}" == "1" ]] &&
        (( ${#HCCL_DTYPES[@]} != ${#SELECTED_DTYPES[@]} )); then
        fatal "hccl mode does not support bf16; use --mode api or all"
    fi
    if [[ "${MODE}" == "hccl" ]]; then
        SELECTED_DTYPES_CSV="$(join_by_comma "${HCCL_DTYPES[@]}")"
    else
        SELECTED_DTYPES_CSV="$(join_by_comma "${SELECTED_DTYPES[@]}")"
    fi
}

mode_has_hccl()
{
    [[ "${MODE}" == "hccl" || "${MODE}" == "all" ]] &&
        (( ${#HCCL_DTYPES[@]} > 0 ))
}

mode_has_api()
{
    [[ "${MODE}" == "api" || "${MODE}" == "all" ]] &&
        (( ${#API_DTYPES[@]} > 0 ))
}

validate_scalar_arguments()
{
    if (( REBUILD == 1 && SKIP_BUILD == 1 )); then
        fatal "--rebuild cannot be used together with --skip-build"
    fi
    # Honour an explicit topology override. The default is /mnt/hccl/topo.json;
    # an invalid override is rejected by the common file validation below.
    if [[ -n "${HCCL_TOPO_FILE_PATH:-}" && -f "${HCCL_TOPO_FILE_PATH}" ]]; then
        TOPO_FILE="${HCCL_TOPO_FILE_PATH}"
    fi
    case "${SOC_TARGET}" in
        a5|ascend950) COMPUTE_UNIT="ascend950" ;;
        a6|ascend960dt) COMPUTE_UNIT="ascend960dt" ;;
        *) fatal "--soc must be a5 or a6; got ${SOC_TARGET}" ;;
    esac
    # Single-node backward compatibility: the old CLI used -p as the total
    # rank count. If -n was not given and no hostfile is used, run only the
    # local NPUs instead of requiring --hostfile for the default 8 ranks.
    if (( NPUS_EXPLICIT == 0 )) && [[ -z "${HOSTFILE}" ]] && (( NPUS != NPUS_PER_NODE )); then
        log_info "single-node compatibility: --ranks not set, using --npus-per-node=${NPUS_PER_NODE} as total ranks"
        NPUS="${NPUS_PER_NODE}"
    fi
    case "${MODE}" in
        hccl|api|all) ;;
        *) fatal "--mode must be hccl, api, or all; got ${MODE}" ;;
    esac

    case "${CCU_MODE}" in
        ccu_sched|ccu_ms) ;;
        *) fatal "--ccu-mode must be ccu_sched or ccu_ms; got ${CCU_MODE}" ;;
    esac

    case "${BATCH_MODE}" in
        0|1) ;;
        *) fatal "--batch-mode must be 0 or 1; got ${BATCH_MODE}" ;;
    esac

    if [[ -n "${FORCED_ALG}" ]]; then
        if [[ "${MODE}" == "hccl" ]]; then
            fatal "--alg requires --mode api or all"
        fi
        if (( ${#OP_ALIASES[@]} != 1 )); then
            fatal "--alg requires exactly one operator in --ops"
        fi
        # Match the AICPU transport checks; the SDK owns algorithm semantics.
        local LC_ALL=C
        local safe_alg_pattern='^[][A-Za-z0-9_.:=,+-]+$'
        if (( ${#FORCED_ALG} > 127 )) ||
            [[ ! "${FORCED_ALG}" =~ ${safe_alg_pattern} ]]; then
            fatal "--alg must be 1-127 ASCII characters: letters, digits, _ . : = , + - [ ]; no whitespace or quotes"
        fi
    fi

    if [[ ! "${NPUS}" =~ ^[1-9][0-9]*$ ]]; then
        fatal "--ranks must be a positive integer; got ${NPUS}"
    fi
    if [[ ! "${NPUS_PER_NODE}" =~ ^[1-9][0-9]*$ ]]; then
        fatal "--npus-per-node must be a positive integer; got ${NPUS_PER_NODE}"
    fi
    if [[ ! "${SSH_USER}" =~ ^[A-Za-z_][A-Za-z0-9_.-]*\$?$ ]]; then
        fatal "--ssh-user contains unsupported characters: ${SSH_USER}"
    fi
    if (( NPUS % NPUS_PER_NODE != 0 )); then
        fatal "--ranks (${NPUS}) must be divisible by --npus-per-node (${NPUS_PER_NODE})"
    fi
    NODE_COUNT=$((NPUS / NPUS_PER_NODE))
    if (( NODE_COUNT > 1 )); then
        MULTI_NODE=1
        [[ -n "${HOSTFILE}" ]] || fatal "--hostfile is required when --ranks exceeds --npus-per-node"
    elif [[ -n "${HOSTFILE}" ]]; then
        MULTI_NODE=1
    fi
    if (( MULTI_NODE == 1 )); then
        [[ -z "${FORCED_ALG}" ]] ||
            fatal "--alg is unavailable for multi-node runs"
        (( SKIP_BUILD == 1 )) ||
            fatal "multi-node runs require --skip-build and predeployed artifacts on every node"
        if (( ENABLE_MULTINODE_SKEW_RETRY == 1 && RETRY_ENABLED == 0 && PROBE_RETRY_ENABLED == 1 )); then
            RETRY_ENABLED=1
            log_info "--enable-multinode-skew-retry enables multi-node anomaly retries"
        fi
    elif (( SKIP_BUILD == 1 )) && [[ -n "${FORCED_ALG}" ]]; then
        fatal "--skip-build cannot be used together with --alg"
    fi

    "${PYTHON_BIN}" - \
        "${ANALYZER_PATH}" \
        "${MIN_BYTES}" \
        "${MAX_BYTES}" \
        "${STEP_FACTOR}" \
        "${NPUS}" \
        "${HCCL_SKEW_THRESHOLD_US}" \
        "${API_SKEW_THRESHOLD_US}" \
        "${SELECTED_OP_NAMES_CSV}" <<'PY'
import importlib.util
import math
import sys
from pathlib import Path

(
    _,
    analyzer_path,
    min_text,
    max_text,
    factor_text,
    npus_text,
    hccl_threshold_text,
    api_threshold_text,
    operators_text,
) = sys.argv

path = Path(analyzer_path)
if not path.is_file():
    raise SystemExit(f"profiling analyzer does not exist: {path}")

spec = importlib.util.spec_from_file_location("hccl_api_prof_analyzer", path)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot load profiling analyzer: {path}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

try:
    min_bytes = module.parse_size(min_text)
    max_bytes = module.parse_size(max_text)
    factor = module.float32_value(factor_text)
    npus = int(npus_text)
except Exception as exc:
    raise SystemExit(f"invalid benchmark range: {exc}") from exc

if max_bytes < min_bytes:
    raise SystemExit(
        f"maxbytes must be >= minbytes: {max_bytes} < {min_bytes}"
    )
if not math.isfinite(factor) or factor <= 1:
    raise SystemExit(f"stepfactor must be greater than 1: {factor_text}")

for operator in operators_text.split(","):
    try:
        sizes = module.generate_data_sizes(
            min_bytes, max_bytes, factor, operator, npus
        )
    except Exception as exc:
        raise SystemExit(f"{operator} data-size generation failed: {exc}") from exc
    if not sizes:
        raise SystemExit(f"{operator} generated no data sizes")

for label, text in (
    ("HCCL skew threshold", hccl_threshold_text),
    ("API skew threshold", api_threshold_text),
):
    try:
        value = float(text)
    except ValueError as exc:
        raise SystemExit(f"{label} must be numeric: {text}") from exc
    if not math.isfinite(value) or value < 0:
        raise SystemExit(f"{label} must be finite and non-negative: {text}")
PY
}

create_run_directory()
{
    local timestamp
    timestamp="$(date '+%Y%m%d_%H%M%S')"
    RUN_DIR="${INVOCATION_DIR}/benchmark_${timestamp}"
    FINAL_CSV="${INVOCATION_DIR}/benchmark_${timestamp}.csv"
    BENCHMARK_LOG="${RUN_DIR}/benchmark.log"

    [[ ! -e "${RUN_DIR}" ]] || fatal "output directory already exists: ${RUN_DIR}"
    [[ ! -e "${FINAL_CSV}" ]] || fatal "output CSV already exists: ${FINAL_CSV}"

    mkdir -p "${RUN_DIR}/build" "${RUN_DIR}/initial" "${RUN_DIR}/analysis" \
        "${RUN_DIR}/retries"
    : >"${BENCHMARK_LOG}"
    exec > >(tee -a "${BENCHMARK_LOG}") 2>&1
}

initialize_run_overview()
{
    RUN_OVERVIEW_ACTIVE=1
    set_run_phase "prepare"
    trap 'finish_benchmark "$?"' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM
    if ! run_overview_command init "$@"; then
        log_warning "could not record the run overview plan; benchmark execution will continue"
    fi
}

run_overview_command()
{
    local action="$1"
    shift
    local -a options=(
        "${action}" --run-dir "${RUN_DIR:-${INVOCATION_DIR}}"
        --launcher "${SCRIPT_DIR}/run_benchmark_ccu.sh"
        --invocation-dir "${INVOCATION_DIR}" --engine "${CCU_MODE}"
        --mode "${MODE}" --ops "${SELECTED_OP_NAMES_CSV}"
        --api-dtypes "$(join_by_comma "${API_DTYPES[@]+"${API_DTYPES[@]}"}")"
        --hccl-dtypes "$(join_by_comma "${HCCL_DTYPES[@]+"${HCCL_DTYPES[@]}"}")"
        --ranks "${NPUS}" --npus-per-node "${NPUS_PER_NODE}"
        --min-bytes "${MIN_BYTES}" --max-bytes "${MAX_BYTES}"
        --step-factor "${STEP_FACTOR}" --batch-mode "${BATCH_MODE}"
        --sync "${SYNC_MODE}" --requested-alg "${FORCED_ALG}"
        --mpi-root "${MPICH_DIR}" --hostfile "${HOSTFILE}"
        --ssh-user "${SSH_USER}" --topo-file "${TOPO_FILE}" --soc "${SOC_TARGET}"
        --hccl-skew-threshold-us "${HCCL_SKEW_THRESHOLD_US}"
        --api-skew-threshold-us "${API_SKEW_THRESHOLD_US}"
    )
    (( COLLECT_ALG == 0 )) || options+=(--collect-alg)
    (( SKIP_BUILD == 0 )) || options+=(--skip-build)
    (( REBUILD == 0 )) || options+=(--rebuild)
    (( RETRY_ENABLED == 0 )) || options+=(--retry)
    (( ENABLE_MULTINODE_SKEW_RETRY == 0 )) || options+=(--enable-multinode-skew-retry)
    options+=(--original-args "$@")
    env MAKE_BIN="${MAKE_BIN}" "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/benchmark_run_report.py" "${options[@]}"
}

finish_benchmark()
{
    local exit_code="$1"
    local completed_phase="${RUN_PHASE}"
    trap - EXIT INT TERM
    # The overview is diagnostic: a rendering failure cannot replace the
    # benchmark's status or hide a setup error, timeout, or interruption.
    set +e
    if [[ -n "${RUN_DIR}" && -d "${RUN_DIR}" ]]; then
        set_run_phase "finished"
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/benchmark_phase_timings.py" finish --root "${RUN_DIR}" --status "${exit_code}" || true
    fi
    if (( RUN_OVERVIEW_ACTIVE == 1 )) && [[ -d "${RUN_DIR}" ]]; then
        if ! "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/benchmark_run_report.py" render \
            --run-dir "${RUN_DIR}" --exit-code "${exit_code}" \
            --phase "${completed_phase}"; then
            log_warning "could not generate the run overview; inspect ${BENCHMARK_LOG}"
        fi
    fi
    exit "${exit_code}"
}

load_cann_environment()
{
    local set_env="/usr/local/Ascend/cann/set_env.sh"

    if [[ -n "${ASCEND_HOME_PATH:-${ASCEND_CANN_PACKAGE_PATH:-}}" ]]; then
        hccl_test_use_cann_environment || fatal "unable to resolve the configured CANN environment"
        log_info "using the existing CANN environment ASCEND_HOME_PATH=${ASCEND_HOME_PATH}"
    elif [[ -f "${set_env}" ]]; then
        log_info "loading CANN environment from ${set_env}"
        set +u
        # shellcheck disable=SC1090
        source "${set_env}"
        set -u
        hccl_test_use_cann_environment || fatal "CANN environment did not provide ASCEND_HOME_PATH or ASCEND_CANN_PACKAGE_PATH"
    else
        fatal "ASCEND_HOME_PATH and ASCEND_CANN_PACKAGE_PATH are unset and CANN set_env.sh was not found at ${set_env}"
    fi

    if [[ -z "${ASCEND_HOME_PATH:-}" ]]; then
        fatal "CANN environment does not provide ASCEND_HOME_PATH after sourcing ${set_env}"
    fi
    ASCEND_DIR="${ASCEND_HOME_PATH}"
    if [[ ! -d "${ASCEND_DIR}/include" || ! -d "${ASCEND_DIR}/lib64" ]]; then
        fatal "invalid CANN root ${ASCEND_DIR}: include/ or lib64/ is missing"
    fi
    if [[ -z "${HCCL_DIR}" ]]; then
        HCCL_DIR="${ASCEND_DIR}"
    fi
    HCCL_DIR="${HCCL_DIR%/}"
    if [[ ! -f "${HCCL_DIR}/include/hccl/hccl.h" ||
        ! -f "${HCCL_DIR}/lib64/libhccl.so" ]]; then
        fatal "invalid HCCL root ${HCCL_DIR}: include/hccl/hccl.h or lib64/libhccl.so is missing"
    fi
    if [[ "${HCCL_DIR}" != "${ASCEND_DIR}" ]]; then
        log_info "using Host HCCL from HCCL_DIR=${HCCL_DIR}"
    fi
    if [[ -z "${ASCEND_OPP_PATH:-}" && -z "${ASCEND_CUSTOM_OPP_PATH:-}" &&
        -d "${ASCEND_DIR}/opp" ]]; then
        export ASCEND_OPP_PATH="${ASCEND_DIR}/opp"
        log_info "derived ASCEND_OPP_PATH=${ASCEND_OPP_PATH} from ASCEND_HOME_PATH"
    fi
}

validate_common_environment()
{
    resolve_timeout_binary
    resolve_msprof_binary
    [[ -x "${MPICH_DIR}/bin/mpirun" ]] ||
        fatal "MPICH mpirun is not executable: ${MPICH_DIR}/bin/mpirun"
    [[ -d "${MPICH_DIR}/include" ]] ||
        fatal "MPICH include directory is missing: ${MPICH_DIR}/include"
    [[ -d "${MPICH_DIR}/lib" ]] ||
        fatal "MPICH library directory is missing: ${MPICH_DIR}/lib"
    [[ -f "${TOPO_FILE}" ]] ||
        fatal "topology file does not exist: ${TOPO_FILE}"
    [[ -f "${ANALYZER_PATH}" ]] ||
        fatal "profiling analyzer does not exist: ${ANALYZER_PATH}"
    [[ -x "${RANK_WRAPPER_PATH}" ]] ||
        fatal "MPI rank wrapper is not executable: ${RANK_WRAPPER_PATH}"

    if [[ -n "${HOSTFILE}" ]]; then
        [[ -f "${HOSTFILE}" ]] || fatal "hostfile does not exist: ${HOSTFILE}"
        HOSTFILE="$(cd -- "$(dirname -- "${HOSTFILE}")" && pwd -P)/$(basename -- "${HOSTFILE}")"
        local hostfile_summary
        hostfile_summary="$("${PYTHON_BIN}" - "${HOSTFILE}" "${NPUS_PER_NODE}" <<'PY'
import re
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = int(sys.argv[2])
entries = []
for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
    line = raw.split("#", 1)[0].strip()
    if not line:
        continue
    match = re.fullmatch(r"([^\s:]+)(?::(\d+)|\s+slots=(\d+))?", line)
    if match is None:
        raise SystemExit(f"unsupported hostfile line {number}: {raw!r}")
    slots = int(match.group(2) or match.group(3) or expected)
    if slots != expected:
        raise SystemExit(
            f"hostfile line {number} declares {slots} slots; expected {expected}"
        )
    entries.append((match.group(1), slots))
if not entries:
    raise SystemExit("hostfile contains no hosts")
print(f"{len(entries)} {sum(slots for _, slots in entries)}")
for host, _ in entries:
    print(host)
PY
)" || fatal "invalid hostfile: ${HOSTFILE}"
        local -a hostfile_lines=()
        mapfile -t hostfile_lines <<<"${hostfile_summary}"
        local hostfile_nodes hostfile_slots
        read -r hostfile_nodes hostfile_slots <<<"${hostfile_lines[0]}"
        HOSTFILE_HOSTS=("${hostfile_lines[@]:1}")
        [[ "${hostfile_slots}" == "${NPUS}" ]] ||
            fatal "hostfile provides ${hostfile_slots} slots, but --ranks is ${NPUS}"
        (( ${#HOSTFILE_HOSTS[@]} == hostfile_nodes )) ||
            fatal "failed to retain all hosts parsed from ${HOSTFILE}"
        NODE_COUNT="${hostfile_nodes}"
        MULTI_NODE=$((hostfile_nodes > 1 ? 1 : 0))
    fi

    "${PYTHON_BIN}" -m py_compile "${ANALYZER_PATH}" ||
        fatal "profiling analyzer syntax check failed"
    "${PYTHON_BIN}" "${ANALYZER_PATH}" --help >/dev/null ||
        fatal "profiling analyzer cannot be loaded"

    export MPI_HOME="${MPICH_DIR}"
    export MPI_PATH="${MPICH_DIR}"
    export PATH="${MPICH_DIR}/bin:${PATH}"
    if [[ "${HCCL_DIR}" != "${ASCEND_DIR}" ]]; then
        export LD_LIBRARY_PATH="${MPICH_DIR}/lib:${ASCEND_DIR}/lib64:${HCCL_DIR}/lib64${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    else
        export LD_LIBRARY_PATH="${MPICH_DIR}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    fi
    export HCCL_TOPO_FILE_PATH="${TOPO_FILE}"
    export HCCL_TEST_PROFILING=1
    export ASCEND_SLOG_PRINT_TO_STDOUT=0
    export ASCEND_GLOBAL_LOG_LEVEL="${ASCEND_GLOBAL_LOG_LEVEL:-3}"
}

host_is_local()
{
    "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/benchmark_nodes.py" is-local "$1"
}

remote_command()
{
    local host="$1"
    shift
    ssh \
        -o BatchMode=yes \
        -o "ConnectTimeout=${SSH_CONNECT_TIMEOUT_SECONDS}" \
        "${SSH_USER}@${host}" "$@"
}

validate_multinode_remote_environment()
{
    (( MULTI_NODE == 1 )) || return 0
    (( ${#HOSTFILE_HOSTS[@]} > 1 )) ||
        fatal "multi-node run has no remote hosts in ${HOSTFILE}"
    command -v ssh >/dev/null 2>&1 || fatal "ssh is required for multi-node collection"
    command -v rsync >/dev/null 2>&1 || fatal "rsync is required for multi-node collection"
    host_is_local "${HOSTFILE_HOSTS[0]}" ||
        fatal "the first hostfile entry (${HOSTFILE_HOSTS[0]}) must be the launch node"
    NODE_BOOT_IDS="$("${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/benchmark_nodes.py" preflight \
        --user "${SSH_USER}" --output "${RUN_DIR}/node_identities.json" "${HOSTFILE_HOSTS[@]}")" ||
        fatal "hostfile physical-node validation failed"

    local -a required_paths=("${SCRIPT_DIR}" "${RANK_WRAPPER_PATH}" "${TOPO_FILE}")
    local index binary
    if (( HCCL_READY == 1 )); then
        for binary in "${OP_BINARIES[@]}"; do
            # alltoallv_write 仅有 api 二进制，hccl 基线路径不部署
            if [[ "${binary}" == "alltoallv_write_test" ]]; then
                continue
            fi
            required_paths+=("${HCCL_TEST_ROOT}/bin/${binary}")
        done
    fi
    if (( API_READY == 1 )); then
        for binary in "${OP_BINARIES[@]}"; do
            required_paths+=("${SCRIPT_DIR}/bin/${binary}")
        done
    fi

    local remote_script='command -v rsync >/dev/null 2>&1 || exit 41
for path in "$@"; do
    if [[ "$path" == *.json ]]; then
        [[ -f "$path" ]] || exit 44
    elif [[ "$path" == */bin/* || "$path" == */scripts/* ]]; then
        [[ -x "$path" ]] || exit 42
    else
        [[ -d "$path" ]] || exit 43
    fi
done'
    for (( index = 1; index < ${#HOSTFILE_HOSTS[@]}; ++index )); do
        local host="${HOSTFILE_HOSTS[index]}"
        if ! remote_command "${host}" bash -s -- "${required_paths[@]}" \
            <<<"${remote_script}"; then
            fatal "remote artifact preflight failed on ${SSH_USER}@${host}"
        fi
        log_info "remote artifact preflight passed: ${SSH_USER}@${host}"
    done
}

resolve_hccl_test_root()
{
    if [[ -n "${HCCL_TEST_DIR:-}" ]]; then
        HCCL_TEST_ROOT="${HCCL_TEST_DIR}"
        return
    fi

    HCCL_TEST_ROOT="${HCCL_DIR}/tools/hccl_test"
}

resolve_custom_op_root()
{
    if [[ -n "${CUSTOM_OP_DIR:-}" ]]; then
        CUSTOM_OP_ROOT="${CUSTOM_OP_DIR%/}"
    elif [[ -n "${ASCEND_CUSTOM_OPP_PATH:-}" ]]; then
        local -a custom_opp_paths=()
        local custom_opp_path
        while IFS= read -r custom_opp_path; do
            [[ -n "${custom_opp_path}" ]] && custom_opp_paths+=("${custom_opp_path%/}")
        done < <(printf '%s' "${ASCEND_CUSTOM_OPP_PATH}" | tr ':' '\n')
        if [[ ${#custom_opp_paths[@]} -ne 1 ]]; then
            log_warning "ASCEND_CUSTOM_OPP_PATH must contain exactly one non-empty vendor path: ${ASCEND_CUSTOM_OPP_PATH}"
            return 1
        fi
        CUSTOM_OP_ROOT="${custom_opp_paths[0]}/op_api"
    elif [[ -n "${ASCEND_OPP_PATH:-}" ]]; then
        CUSTOM_OP_ROOT="${ASCEND_OPP_PATH%/}/vendors/customize/op_api"
    else
        CUSTOM_OP_ROOT="${ASCEND_DIR}/opp/vendors/customize/op_api"
    fi

    if [[ "$(basename -- "${CUSTOM_OP_ROOT}")" != "op_api" ]]; then
        log_warning "CUSTOM_OP_DIR must point to a vendor op_api directory: ${CUSTOM_OP_ROOT}"
        return 1
    fi
    CUSTOM_OP_VENDOR_ROOT="$(dirname -- "${CUSTOM_OP_ROOT}")"
    return 0
}

check_binary_dependencies()
{
    local binary_path="$1"
    if ! command -v ldd >/dev/null 2>&1; then
        log_warning "ldd is unavailable; dependency validation skipped for ${binary_path}"
        return 0
    fi

    local ldd_output
    local ldd_status
    set +e
    ldd_output="$(ldd "${binary_path}" 2>&1)"
    ldd_status=$?
    set -e
    if grep -q 'not found' <<<"${ldd_output}"; then
        log_warning "binary has unresolved dependencies: ${binary_path}"
        printf '%s\n' "${ldd_output}" >&2
        return 1
    fi
    if (( ldd_status != 0 )); then
        log_warning "ldd could not inspect ${binary_path}; executable check passed"
    fi
    return 0
}

verify_selected_binaries()
{
    local binary_root="$1"
    local label="$2"
    local binary
    for binary in "${OP_BINARIES[@]}"; do
        # hccl_test 基线集合不含 alltoallv_write（仅有 api 二进制）
        if [[ "${label}" == "hccl_test" && "${binary}" == "alltoallv_write_test" ]]; then
            continue
        fi
        local binary_path="${binary_root}/${binary}"
        if [[ ! -x "${binary_path}" ]]; then
            log_warning "${label} binary is missing or not executable: ${binary_path}"
            return 1
        fi
        if ! check_binary_dependencies "${binary_path}"; then
            return 1
        fi
    done
    return 0
}

verify_custom_op_marker()
{
    local expected_operator="$1"
    local expected_algorithm="$2"
    local allow_legacy="$3"
    local marker_path="${CUSTOM_OP_VENDOR_ROOT}/hccl_api_test_package.info"

    if [[ ! -f "${marker_path}" ]]; then
        if (( allow_legacy == 1 )); then
            log_warning \
                "legacy custom-op package has no hccl_api_test_package.info; " \
                "CCU signature and artifact checks passed, but package " \
                "version/provenance cannot be fully proven"
            return 0
        fi
        log_warning "installed custom-op marker is missing: ${marker_path}"
        return 1
    fi

    local marker_values
    if ! marker_values="$("${PYTHON_BIN}" - "${marker_path}" <<'PY'
import sys
from pathlib import Path

path = Path(sys.argv[1])
expected = {"package", "feature_version", "mode", "operator", "algorithm"}
values = {}
for line_number, raw_line in enumerate(
    path.read_text(encoding="utf-8").splitlines(), start=1
):
    if not raw_line or "=" not in raw_line:
        raise SystemExit(f"invalid marker line {line_number}: {raw_line!r}")
    key, value = raw_line.split("=", 1)
    if key not in expected or key in values or not value:
        raise SystemExit(f"invalid marker field at line {line_number}: {key!r}")
    values[key] = value
if set(values) != expected:
    missing = sorted(expected - set(values))
    extra = sorted(set(values) - expected)
    raise SystemExit(f"marker fields mismatch: missing={missing}, extra={extra}")
print("\t".join(values[key] for key in (
    "package", "feature_version", "mode", "operator", "algorithm"
)))
PY
    )"; then
        log_warning "installed custom-op marker is malformed: ${marker_path}"
        return 1
    fi

    local package_name feature_version package_mode package_operator package_algorithm
    IFS=$'\t' read -r \
        package_name feature_version package_mode package_operator package_algorithm \
        <<<"${marker_values}"
    if [[ "${package_name}" != "hccl_api_test" ||
        "${feature_version}" != "0.1.0" ||
        "${package_mode}" != "ccu" ]]; then
        log_warning \
            "custom-op marker is incompatible: package=${package_name}, " \
            "version=${feature_version}, mode=${package_mode}"
        return 1
    fi
    if [[ "${package_operator}" != "${expected_operator}" ||
        "${package_algorithm}" != "${expected_algorithm}" ]]; then
        log_warning \
            "custom-op marker does not match the requested build: " \
            "operator=${package_operator}, algorithm=${package_algorithm}; " \
            "expected=${expected_operator}/${expected_algorithm}"
        return 1
    fi
    return 0
}

verify_custom_op_artifacts()
{
    local expected_operator="$1"
    local expected_algorithm="$2"
    local allow_legacy="$3"

    if ! resolve_custom_op_root; then
        return 1
    fi
    local library_path="${CUSTOM_OP_ROOT}/lib/libcust_opapi.so"
    if [[ ! -f "${library_path}" ]]; then
        log_warning "API custom-op library is missing: ${library_path}"
        return 1
    fi

    local tiling_library_root="${CUSTOM_OP_VENDOR_ROOT}/op_impl/ai_core/tbe/op_tiling/lib/linux"
    local -a tiling_libraries=()
    while IFS= read -r -d '' path; do
        tiling_libraries+=("${path}")
    done < <(find "${tiling_library_root}" -mindepth 2 -maxdepth 2 -type f \
        -name 'libcust_opmaster_rt2.0.so' -print0 2>/dev/null)
    if [[ ${#tiling_libraries[@]} -ne 1 ]]; then
        log_warning "expected exactly one installed CCU tiling library under ${tiling_library_root}, found ${#tiling_libraries[@]}"
        return 1
    fi
    local tiling_library="${tiling_libraries[0]}"
    if ! grep -a -q 'CreateCcuTask' "${tiling_library}" ||
        grep -a -q 'RunAicpuKfcSrvLaunch' "${tiling_library}"; then
        log_warning "installed custom-op tiling library is not a CCU package: ${tiling_library}"
        return 1
    fi

    local -a api_headers=(
        "aclnn_all_gather_custom_v3.h"
        "aclnn_reduce_scatter_custom_v3.h"
        "aclnn_all_reduce_custom_v3.h"
        "aclnn_all_to_all_custom_v3.h"
        "aclnn_all_to_all_v_custom_v3.h"
        "aclnn_all_to_all_v_write_custom_v3.h"
    )
    local header
    for header in "${api_headers[@]}"; do
        if [[ ! -f "${CUSTOM_OP_ROOT}/include/${header}" ]]; then
            log_warning "API custom-op header is missing: ${CUSTOM_OP_ROOT}/include/${header}"
            return 1
        fi
    done

    local kernel_root="${CUSTOM_OP_VENDOR_ROOT}/op_impl/ai_core/tbe/kernel/${COMPUTE_UNIT}"
    local op_alias
    for op_alias in "${ALL_OP_ALIASES[@]}"; do
        local kernel_dir
        case "${op_alias}" in
            allgather) kernel_dir="all_gather_custom_v3" ;;
            reducescatter) kernel_dir="reduce_scatter_custom_v3" ;;
            allreduce) kernel_dir="all_reduce_custom_v3" ;;
            alltoall) kernel_dir="all_to_all_custom_v3" ;;
            alltoallv) kernel_dir="all_to_all_v_custom_v3" ;;
            alltoallv_write) kernel_dir="all_to_all_v_write_custom_v3" ;;
        esac
        local full_kernel_dir="${kernel_root}/${kernel_dir}"
        if [[ ! -d "${full_kernel_dir}" ]] ||
            [[ -z "$(find "${full_kernel_dir}" -maxdepth 1 -type f -name '*.o' -print -quit)" ]] ||
            [[ -z "$(find "${full_kernel_dir}" -maxdepth 1 -type f -name '*.json' -print -quit)" ]]; then
            log_warning "API custom-op kernel artifacts are incomplete: ${full_kernel_dir}"
            return 1
        fi
    done

    verify_custom_op_marker \
        "${expected_operator}" "${expected_algorithm}" "${allow_legacy}"
}

run_build_pipeline()
{
    local label="$1"
    local log_path="$2"
    shift 2
    local -a command=("$@")
    local -a statuses

    log_info "building ${label}"
    set +e
    "${command[@]}" 2>&1 | tee -a "${log_path}"
    statuses=("${PIPESTATUS[@]}")
    set -e
    if (( statuses[0] != 0 || statuses[1] != 0 )); then
        log_warning "${label} build failed: command=${statuses[0]}, tee=${statuses[1]}"
        return 1
    fi
    log_info "${label} build completed"
    return 0
}

build_and_install_custom_op()
{
    set_run_phase "api-package"
    local custom_op_dir="${SCRIPT_DIR}/custom_op_ccu"
    if [[ ! -x "${custom_op_dir}/build.sh" ]]; then
        log_warning "CCU custom-op build script is missing: ${custom_op_dir}/build.sh"
        return 1
    fi

    local alg_operator=""
    if [[ -n "${FORCED_ALG}" ]]; then
        alg_operator="${OP_ALIASES[0]}"
    fi
    local expected_operator="${alg_operator:-none}"
    local expected_algorithm="${FORCED_ALG:-auto}"
    local -a build_command=(
        env
        "HCCL_API_TEST_ALG_OP=${alg_operator}"
        "HCCL_API_TEST_ALG_CONFIG=${FORCED_ALG}"
        "HCCL_API_TEST_COMPUTE_UNIT=${COMPUTE_UNIT}"
        "${custom_op_dir}/build.sh"
    )
    if ! run_build_pipeline \
        "custom_op_ccu" "${RUN_DIR}/build/custom_op_ccu.log" \
        "${build_command[@]}"; then
        return 1
    fi

    local -a packages=()
    local package
    while IFS= read -r package; do
        packages+=("${package}")
    done < <(
        find "${custom_op_dir}/build_out" -mindepth 1 -maxdepth 1 \
            -type f -name 'custom_opp_*.run' -print | sort
    )
    if (( ${#packages[@]} != 1 )); then
        log_warning \
            "expected exactly one custom-op installer, found ${#packages[@]} " \
            "under ${custom_op_dir}/build_out"
        return 1
    fi
    package="${packages[0]}"
    if [[ ! -x "${package}" ]]; then
        log_warning "custom-op installer is not executable: ${package}"
        return 1
    fi
    if ! run_build_pipeline \
        "custom_op_ccu installer" "${RUN_DIR}/build/custom_op_ccu_install.log" \
        "${package}"; then
        return 1
    fi

    if ! verify_custom_op_artifacts "${expected_operator}" "${expected_algorithm}" 0; then
        return 1
    fi
    return 0
}

build_hccl()
{
    set_run_phase "hccl-backend-build"
    resolve_hccl_test_root
    if [[ ! -f "${HCCL_TEST_ROOT}/Makefile" ]]; then
        log_warning "hccl_test Makefile is missing: ${HCCL_TEST_ROOT}/Makefile"
        return 1
    fi

    local -a build_command=(
        "${MAKE_BIN}"
        "-C" "${HCCL_TEST_ROOT}"
        "MPI_HOME=${MPICH_DIR}"
        "ASCEND_DIR=${HCCL_DIR}"
    )
    (( REBUILD == 0 )) || build_command+=(-B)
    build_command+=("${OP_BINARIES[@]}")
    if ! run_build_pipeline \
        "hccl_test" "${RUN_DIR}/build/hccl.log" "${build_command[@]}"; then
        return 1
    fi

    verify_selected_binaries "${HCCL_TEST_ROOT}/bin" "hccl_test"
}

build_api()
{
    set_run_phase "api-backend-build"
    if ! resolve_custom_op_root; then
        return 1
    fi
    if [[ ! -f "${CUSTOM_OP_ROOT}/lib/libcust_opapi.so" ]]; then
        log_warning "API custom-op library is missing: ${CUSTOM_OP_ROOT}/lib/libcust_opapi.so"
        return 1
    fi

    local -a build_command=(
        "${MAKE_BIN}"
        # Preserve the CCU host build's existing forced relink policy.
        "-B"
        "-C" "${SCRIPT_DIR}"
        "MPI_HOME=${MPICH_DIR}"
        "ASCEND_DIR=${ASCEND_DIR}"
        "HCCL_DIR=${HCCL_DIR}"
        "CUSTOM_OP_DIR=${CUSTOM_OP_ROOT}"
        "all"
    )
    if ! run_build_pipeline \
        "hccl_api_test" "${RUN_DIR}/build/api.log" "${build_command[@]}"; then
        return 1
    fi

    verify_selected_binaries "${SCRIPT_DIR}/bin" "hccl_api_test"
}

reuse_hccl_build()
{
    resolve_hccl_test_root
    verify_selected_binaries "${HCCL_TEST_ROOT}/bin" "hccl_test"
}

reuse_api_build()
{
    set_run_phase "api-verification"
    if ! verify_custom_op_artifacts "none" "auto" 1; then
        return 1
    fi
    verify_selected_binaries "${SCRIPT_DIR}/bin" "hccl_api_test"
}

write_case_banner()
{
    local path_type="$1"
    local dtype="$2"
    local op_name="$3"
    local stdout_path="$4"
    local aggregate_path="$5"
    local archive_aggregate_path="${6:-}"
    local upper_type
    upper_type="$(printf '%s' "${path_type}" | tr '[:lower:]' '[:upper:]')"

    local -a output_paths=("${stdout_path}" "${aggregate_path}")
    if [[ -n "${archive_aggregate_path}" &&
        "${archive_aggregate_path}" != "${aggregate_path}" ]]; then
        output_paths+=("${archive_aggregate_path}")
    fi

    {
        printf '====================== %s %s ======================\n' \
            "${upper_type}" "${dtype}"
        printf '====================== %s ======================\n' "${op_name}"
    } | tee -a "${output_paths[@]}"
}

count_profiles()
{
    local root="$1"
    find "${root}" -mindepth 1 -type d \
        -name 'PROF_*' -print | wc -l | tr -d '[:space:]'
}

count_rank_manifests()
{
    local root="$1"
    find "${root}" -path '*/rank_manifests/rank_*.env' -type f -print \
        2>/dev/null | wc -l | tr -d '[:space:]'
}

validate_artifact_subset()
{
    local root="$1"
    local first_rank="$2"
    local rank_count="$3"
    if [[ -n "${entry_plan_path:-}" && -f "${entry_plan_path}" ]]; then
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/ccu_entry_capture.py" validate \
            "${root}" "${entry_plan_path}" --first-rank "${first_rank}" \
            --rank-count "${rank_count}" --per-node "${NPUS_PER_NODE}"
        return $?
    fi
    "${PYTHON_BIN}" - \
        "${root}" "${first_rank}" "${rank_count}" "${NPUS_PER_NODE}" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
first_rank = int(sys.argv[2])
rank_count = int(sys.argv[3])
npus_per_node = int(sys.argv[4])
expected_ranks = set(range(first_rank, first_rank + rank_count))

manifests = {}
for path in sorted(root.rglob("rank_manifests/rank_*.env")):
    values = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, value = line.partition("=")
        if separator:
            values[key.strip()] = value.strip()
    try:
        rank = int(values["global_rank"])
        local_rank = int(values["local_rank"])
        local_device = int(values["local_device"])
        manifest_npus = int(values["npus_per_node"])
        node_key = values["node_key"]
        pid = int(values["pid"])
    except (KeyError, ValueError) as exc:
        raise SystemExit(f"invalid rank manifest {path}: {exc}")
    if rank in manifests:
        raise SystemExit(f"duplicate global rank {rank}: {manifests[rank][0]} and {path}")
    expected_local = rank % npus_per_node
    if (
        manifest_npus != npus_per_node
        or local_rank != expected_local
        or local_device < 0
    ):
        raise SystemExit(
            f"inconsistent placement in {path}: rank={rank}, local_rank={local_rank}, "
            f"local_device={local_device}, npus_per_node={manifest_npus}"
        )
    manifests[rank] = (path, node_key, pid, local_device)

if set(manifests) != expected_ranks:
    raise SystemExit(
        f"manifest ranks {sorted(manifests)} do not match expected "
        f"{sorted(expected_ranks)} under {root}"
    )

profiles = {}
for profile in sorted(path for path in root.rglob("PROF_*") if path.is_dir()):
    info_path = profile / "host" / "info.json"
    if not info_path.is_file():
        continue
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        pid = int(info["pid"])
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SystemExit(f"invalid profile identity {info_path}: {exc}")
    try:
        node_key = profile.parent.parent.name
    except IndexError:
        raise SystemExit(f"profile is outside nodes/<node>/profiling: {profile}")
    key = (node_key, pid)
    if key in profiles:
        raise SystemExit(f"duplicate profile identity {key}: {profiles[key]} and {profile}")
    profiles[key] = profile

if len(profiles) != rank_count:
    raise SystemExit(
        f"found {len(profiles)} profiles, expected {rank_count} under {root}"
    )
for rank, (_, node_key, pid, local_device) in manifests.items():
    profile = profiles.get((node_key, pid))
    if profile is None:
        raise SystemExit(
            f"rank {rank} manifest node={node_key}, pid={pid} has no profile"
        )
    if len([p for p in profile.glob("device_*") if p.is_dir()]) != 1:
        raise SystemExit(
            f"rank {rank} profile {profile} must have one physical device directory"
        )
PY
}

sync_remote_case_artifacts()
{
    local case_dir="$1"
    (( MULTI_NODE == 1 )) || return 0

    local current_profiles current_manifests
    current_profiles="$(count_profiles "${case_dir}")"
    current_manifests="$(count_rank_manifests "${case_dir}")"
    if [[ "${current_profiles}" == "${expected_profiles:-${NPUS}}" &&
        "${current_manifests}" == "${NPUS}" ]]; then
        validate_artifact_subset "${case_dir}" 0 "${NPUS}" || return 1
        log_info "all ${NPUS} rank artifacts are already visible; remote sync skipped"
        return 0
    fi

    validate_artifact_subset "${case_dir}" 0 "${NPUS_PER_NODE}" || {
        log_warning "launch-node artifacts are incomplete under ${case_dir}"
        return 1
    }

    local staging_root="${case_dir}/.artifact_sync"
    mkdir -p "${staging_root}"
    local host_index host safe_host host_stage attempt sync_ok relative_path
    for (( host_index = 1; host_index < ${#HOSTFILE_HOSTS[@]}; ++host_index )); do
        host="${HOSTFILE_HOSTS[host_index]}"
        safe_host="$(printf '%s' "${host}" | tr -c 'A-Za-z0-9_.-' '_')"
        host_stage="${staging_root}/node_${host_index}_${safe_host}"
        mkdir -p "${host_stage}/nodes" "${host_stage}/rank_manifests"
        sync_ok=0
        for (( attempt = 1; attempt <= ARTIFACT_SYNC_RETRIES; ++attempt )); do
            log_info \
                "collecting artifacts from ${SSH_USER}@${host}, " \
                "attempt=${attempt}/${ARTIFACT_SYNC_RETRIES}"
            local rsync_status=0
            for relative_path in nodes rank_manifests; do
                set +e
                "${TIMEOUT_BIN}" \
                    --signal=TERM \
                    --kill-after="${CASE_KILL_GRACE_SECONDS}s" \
                    "${ARTIFACT_SYNC_TIMEOUT_SECONDS}s" \
                    rsync -a --partial --protect-args \
                    -e "ssh -o BatchMode=yes -o ConnectTimeout=${SSH_CONNECT_TIMEOUT_SECONDS}" \
                    "${SSH_USER}@${host}:${case_dir}/${relative_path}/" \
                    "${host_stage}/${relative_path}/"
                rsync_status=$?
                set -e
                (( rsync_status == 0 )) || break
            done
            if (( rsync_status == 0 )) && validate_artifact_subset \
                "${host_stage}" \
                "$((host_index * NPUS_PER_NODE))" \
                "${NPUS_PER_NODE}"; then
                sync_ok=1
                break
            fi
            log_warning \
                "artifact sync attempt ${attempt} failed for ${SSH_USER}@${host}"
        done
        (( sync_ok == 1 )) || return 1
    done

    # Validate the complete logical rank set before publishing staged files.
    local combined_root="${staging_root}/combined"
    mkdir -p "${combined_root}/nodes" "${combined_root}/rank_manifests"
    local path destination
    while IFS= read -r -d '' path; do
        destination="${combined_root}/nodes/$(basename -- "${path}")/profiling"
        [[ ! -e "${destination}" ]] || {
            log_warning "duplicate staged node directory: ${destination}"
            return 1
        }
        mkdir -p "${destination}"
        local profile_path
        while IFS= read -r -d '' profile_path; do
            local relative_profile="${profile_path#"${path}/profiling/"}"
            mkdir -p "$(dirname -- "${destination}/${relative_profile}")"
            ln -s "${profile_path}" \
                "${destination}/${relative_profile}"
            if [[ -f "$(dirname -- "${profile_path}")/ccu_entry_capture.json" ]]; then
                ln -s "$(dirname -- "${profile_path}")/ccu_entry_capture.json" \
                    "$(dirname -- "${destination}/${relative_profile}")/ccu_entry_capture.json"
            fi
        done < <(find "${path}/profiling" -mindepth 1 \
            -type d -name 'PROF_*' -print0)
    done < <(find "${case_dir}/nodes" "${staging_root}"/node_*/nodes \
        -mindepth 1 -maxdepth 1 -type d -print0 2>/dev/null)
    while IFS= read -r -d '' path; do
        destination="${combined_root}/rank_manifests/$(basename -- "${path}")"
        [[ ! -e "${destination}" ]] || {
            log_warning "duplicate staged rank manifest: ${destination}"
            return 1
        }
        ln -s "${path}" "${destination}"
    done < <(find "${case_dir}/rank_manifests" "${staging_root}"/node_*/rank_manifests \
        -mindepth 1 -maxdepth 1 -type f -name 'rank_*.env' -print0 2>/dev/null)
    validate_artifact_subset "${combined_root}" 0 "${NPUS}" || return 1
    "${PYTHON_BIN}" - "${staging_root}" "${combined_root}" <<'PY'
import shutil
import sys
from pathlib import Path

staging = Path(sys.argv[1]).resolve()
combined = Path(sys.argv[2]).resolve()
if staging.name != ".artifact_sync" or combined.parent != staging:
    raise SystemExit(f"refusing to remove unexpected combined view: {combined}")
shutil.rmtree(combined)
PY

    for (( host_index = 1; host_index < ${#HOSTFILE_HOSTS[@]}; ++host_index )); do
        host="${HOSTFILE_HOSTS[host_index]}"
        safe_host="$(printf '%s' "${host}" | tr -c 'A-Za-z0-9_.-' '_')"
        host_stage="${staging_root}/node_${host_index}_${safe_host}"
        while IFS= read -r -d '' path; do
            destination="${case_dir}/nodes/$(basename -- "${path}")"
            [[ ! -e "${destination}" ]] || return 1
            mv "${path}" "${destination}"
        done < <(find "${host_stage}/nodes" -mindepth 1 -maxdepth 1 \
            -type d -print0)
        while IFS= read -r -d '' path; do
            destination="${case_dir}/rank_manifests/$(basename -- "${path}")"
            [[ ! -e "${destination}" ]] || return 1
            mv "${path}" "${destination}"
        done < <(find "${host_stage}/rank_manifests" -mindepth 1 -maxdepth 1 \
            -type f -name 'rank_*.env' -print0)
    done
    validate_artifact_subset "${case_dir}" 0 "${NPUS}" || return 1
    "${PYTHON_BIN}" - "${case_dir}" "${staging_root}" <<'PY'
import shutil
import sys
from pathlib import Path

case_dir = Path(sys.argv[1]).resolve()
staging = Path(sys.argv[2]).resolve()
if staging.name != ".artifact_sync" or staging.parent != case_dir:
    raise SystemExit(f"refusing to remove unexpected staging path: {staging}")
shutil.rmtree(staging)
PY
    log_info "collected and validated all ${NPUS} rank artifacts for ${case_dir}"
}

run_test_case()
{
    local path_type="$1"
    local dtype="$2"
    local op_alias="$3"
    local op_name="$4"
    local binary="$5"
    local min_bytes="$6"
    local max_bytes="$7"
    local case_dir="$8"
    local aggregate_path="$9"
    local archive_aggregate_path="${10:-}"
    local collect_only="${11:-0}"
    local partition_sizes="${12:-}"
    local startup_exempt="${13:-0}"
    local entry_capture="${14:-0}"
    local entry_plan_path=""
    local expected_profiles="${NPUS}"
    if [[ "${entry_capture}" == "1" ]]; then
        entry_plan_path="${case_dir}/ccu_entry_plan.json"
        local entry_sizes
        entry_sizes="$(generate_operator_sizes "${op_name}" | paste -sd, -)" || return 1
        "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/ccu_entry_capture.py" plan \
            "${case_dir}" "${entry_sizes}" --ranks "${NPUS}" \
            --warmup "${WARMUP_ITERS}" --iterations "${MEASURED_ITERS}" || return 1
        local entry_count
        entry_count="$(awk -F, '{print NF}' <<<"${entry_sizes}")"
        expected_profiles=$((NPUS * entry_count))
    fi
    set_run_phase "${path_type}-collection" "${case_dir}"

    mkdir -p "${case_dir}/logs"
    : >"${case_dir}/stdout.log"
    touch "${aggregate_path}"
    if [[ -n "${archive_aggregate_path}" ]]; then
        touch "${archive_aggregate_path}"
    fi
    local aggregate_size_before
    local archive_aggregate_size_before=""
    aggregate_size_before="$(file_size_bytes "${aggregate_path}")"
    if [[ -n "${archive_aggregate_path}" &&
        "${archive_aggregate_path}" != "${aggregate_path}" ]]; then
        archive_aggregate_size_before="$(
            file_size_bytes "${archive_aggregate_path}"
        )"
    fi
    if ! write_case_status \
        "${case_dir}" "RUNNING" "${path_type}" "${op_name}" "${dtype}" \
        "${min_bytes}" "${max_bytes}" "-" "0"; then
        log_warning "failed to create case status marker under ${case_dir}"
        return 1
    fi
    write_case_banner \
        "${path_type}" "${dtype}" "${op_name}" \
        "${case_dir}/stdout.log" "${aggregate_path}" \
        "${archive_aggregate_path}"

    local executable
    local working_directory
    local command_dtype="${dtype}"
    if [[ "${path_type}" == "hccl" ]]; then
        executable="${HCCL_TEST_ROOT}/bin/${binary}"
        working_directory="${HCCL_TEST_ROOT}"
    else
        executable="${SCRIPT_DIR}/bin/${binary}"
        working_directory="${SCRIPT_DIR}"
        if [[ "${dtype}" == "bf16" ]]; then
            command_dtype="bfp16"
        fi
    fi

    local run_warmup="${WARMUP_ITERS}"
    local run_iters="${MEASURED_ITERS}"
    if (( collect_only == 1 )); then
        run_warmup=0
        run_iters=1
    fi
    local -a command=("${MPICH_DIR}/bin/mpirun")
    if [[ -n "${HOSTFILE}" ]]; then
        command+=("-f" "${HOSTFILE}")
    fi
    command+=("-n" "${NPUS}")
    if (( MULTI_NODE == 1 || entry_capture == 1 )) || [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}${ASCEND_VISIBLE_DEVICES:-}${HCCL_TEST_USE_DEVS:-}" ]]; then
        command+=(
            "${RANK_WRAPPER_PATH}" "${case_dir}" "${NPUS_PER_NODE}" "1" "--"
        )
    fi
    command+=(
        "${executable}"
        "-p" "${NPUS_PER_NODE}"
        "-b" "${min_bytes}"
        "-e" "${max_bytes}"
        "-d" "${command_dtype}"
        "-a" "${CCU_MODE}"
        "-w" "${run_warmup}"
        "-n" "${run_iters}"
    )
    if [[ -n "${partition_sizes}" ]]; then
        command+=("-i" "$((max_bytes-min_bytes > 0 ? max_bytes-min_bytes : 1))")
    else
        command+=("-f" "${STEP_FACTOR}")
    fi
    if [[ "${path_type}" == "api" ]]; then
        command+=("-t" "0")
        local api_sync="${SYNC_MODE}"
        if (( collect_only == 1 )); then
            api_sync="mpi"
        fi
        command+=("-s" "${api_sync}")
    fi

    log_info \
        "running ${path_type} ${op_alias}/${dtype}, " \
        "range=${min_bytes}..${max_bytes}, " \
        "case_timeout=${CASE_TIMEOUT_SECONDS}s"
    local -a statuses
    local -a output_paths=("${case_dir}/stdout.log" "${aggregate_path}")
    if [[ -n "${archive_aggregate_path}" &&
        "${archive_aggregate_path}" != "${aggregate_path}" ]]; then
        output_paths+=("${archive_aggregate_path}")
    fi
    local case_start_ns
    local case_elapsed_ns
    case_start_ns="$(monotonic_time_ns)"
    local -a case_env=("ASCEND_PROCESS_LOG_PATH=${case_dir}/logs"
        "HCCL_TEST_CCU_ENTRY_CAPTURE=${entry_capture}"
        "HCCL_TEST_NODE_BOOT_IDS=${NODE_BOOT_IDS:-}"
        "HCCL_TEST_CCU_PARTITION_SIZES=${partition_sizes}"
        "HCCL_TEST_CCU_STARTUP_EXEMPT=${startup_exempt}")
    if (( collect_only == 1 )); then
        case_env+=("ASCEND_GLOBAL_LOG_LEVEL=0")
        case_env+=("HCCL_TEST_PROFILING=0")
    else
        case_env+=("HCCL_TEST_PROFILING_PATH=${case_dir}")
        if (( COMM_ONLY == 1 )); then
            case_env+=("PROFILING_MODE=true" 'PROFILING_OPTIONS={"task_time":"l1"}')
        fi
    fi
    set +e
    (
        cd "${working_directory}"
        env "${case_env[@]}" \
            "${TIMEOUT_BIN}" \
                --signal=TERM \
                --kill-after="${CASE_KILL_GRACE_SECONDS}s" \
                "${CASE_TIMEOUT_SECONDS}s" \
                "${command[@]}" </dev/null
    ) 2>&1 | tee -a "${output_paths[@]}"
    statuses=("${PIPESTATUS[@]}")
    set -e
    case_elapsed_ns=$((
        $(monotonic_time_ns) - case_start_ns
    ))

    if (( statuses[0] != 0 || statuses[1] != 0 )); then
        local case_status="FAILED"
        if (( statuses[0] == 124 || statuses[0] == 137 )); then
            case_status="TIMEOUT"
        fi
        if ! truncate_file_to_size \
            "${aggregate_path}" "${aggregate_size_before}"; then
            log_warning \
                "failed to remove partial output from ${aggregate_path}"
        fi
        if [[ -n "${archive_aggregate_size_before}" ]]; then
            if ! truncate_file_to_size \
                "${archive_aggregate_path}" \
                "${archive_aggregate_size_before}"; then
                log_warning \
                    "failed to remove partial output from " \
                    "${archive_aggregate_path}"
            fi
        fi
        if ! write_case_status \
            "${case_dir}" "${case_status}" "${path_type}" "${op_name}" \
            "${dtype}" "${min_bytes}" "${max_bytes}" \
            "${statuses[0]}" "${case_elapsed_ns}"; then
            log_warning "failed to finalize case status under ${case_dir}"
        fi
        if [[ "${case_status}" == "TIMEOUT" ]]; then
            log_warning \
                "${path_type} ${op_alias}/${dtype} timed out after " \
                "${CASE_TIMEOUT_SECONDS}s; the MPI process group was sent " \
                "SIGTERM and then SIGKILL after ${CASE_KILL_GRACE_SECONDS}s " \
                "if needed; range=${min_bytes}..${max_bytes}, " \
                "timeout=${statuses[0]}, tee=${statuses[1]}, " \
                "elapsed=$(format_duration_ns "${case_elapsed_ns}")"
        else
            log_warning \
                "${path_type} ${op_alias}/${dtype} failed: " \
                "range=${min_bytes}..${max_bytes}, " \
                "mpirun=${statuses[0]}, tee=${statuses[1]}, " \
                "elapsed=$(format_duration_ns "${case_elapsed_ns}")"
        fi
        return 1
    fi

    if (( collect_only == 1 )); then
        if ! write_case_status \
            "${case_dir}" "PASS" "${path_type}" "${op_name}" "${dtype}" \
            "${min_bytes}" "${max_bytes}" "0" "${case_elapsed_ns}"; then
            log_warning "failed to finalize algorithm-collection case status"
            return 1
        fi
        return 0
    fi

    if (( MULTI_NODE == 1 )) && ! sync_remote_case_artifacts "${case_dir}"; then
        if ! truncate_file_to_size \
            "${aggregate_path}" "${aggregate_size_before}"; then
            log_warning \
                "failed to remove incomplete output from ${aggregate_path}"
        fi
        if [[ -n "${archive_aggregate_size_before}" ]]; then
            if ! truncate_file_to_size \
                "${archive_aggregate_path}" \
                "${archive_aggregate_size_before}"; then
                log_warning \
                    "failed to remove incomplete output from " \
                    "${archive_aggregate_path}"
            fi
        fi
        if ! write_case_status \
            "${case_dir}" "FAILED" "${path_type}" "${op_name}" \
            "${dtype}" "${min_bytes}" "${max_bytes}" \
            "artifact_sync_failed" "${case_elapsed_ns}"; then
            log_warning "failed to finalize case status under ${case_dir}"
        fi
        log_warning \
            "${path_type} ${op_alias}/${dtype} completed, but multi-node " \
            "artifact collection failed; remote data was left untouched"
        return 1
    fi

    local profile_count
    local manifest_count="${NPUS}"
    profile_count="$(count_profiles "${case_dir}")"
    if (( MULTI_NODE == 1 || entry_capture == 1 )) || [[ -n "${ASCEND_RT_VISIBLE_DEVICES:-}${ASCEND_VISIBLE_DEVICES:-}${HCCL_TEST_USE_DEVS:-}" ]]; then
        manifest_count="$(count_rank_manifests "${case_dir}")"
    fi
    if [[ "${profile_count}" != "${expected_profiles}" || "${manifest_count}" != "${NPUS}" ]] ||
        { [[ "${entry_capture}" == "1" ]] && ! validate_artifact_subset "${case_dir}" 0 "${NPUS}"; }; then
        if ! truncate_file_to_size \
            "${aggregate_path}" "${aggregate_size_before}"; then
            log_warning \
                "failed to remove incomplete output from ${aggregate_path}"
        fi
        if [[ -n "${archive_aggregate_size_before}" ]]; then
            if ! truncate_file_to_size \
                "${archive_aggregate_path}" \
                "${archive_aggregate_size_before}"; then
                log_warning \
                    "failed to remove incomplete output from " \
                    "${archive_aggregate_path}"
            fi
        fi
        if ! write_case_status \
            "${case_dir}" "FAILED" "${path_type}" "${op_name}" \
            "${dtype}" "${min_bytes}" "${max_bytes}" \
            "profile_count_${profile_count}_manifest_count_${manifest_count}" \
            "${case_elapsed_ns}"; then
            log_warning "failed to finalize case status under ${case_dir}"
        fi
        log_warning \
            "${path_type} ${op_alias}/${dtype} generated " \
            "${profile_count} PROF_* directories and ${manifest_count} " \
            "rank manifests, expected ${expected_profiles} profiles and ${NPUS} manifests"
        return 1
    fi
    if ! write_case_status \
        "${case_dir}" "PASS" "${path_type}" "${op_name}" "${dtype}" \
        "${min_bytes}" "${max_bytes}" "0" "${case_elapsed_ns}"; then
        if ! truncate_file_to_size \
            "${aggregate_path}" "${aggregate_size_before}"; then
            log_warning \
                "failed to remove output after status update failure from " \
                "${aggregate_path}"
        fi
        if [[ -n "${archive_aggregate_size_before}" ]]; then
            if ! truncate_file_to_size \
                "${archive_aggregate_path}" \
                "${archive_aggregate_size_before}"; then
                log_warning \
                    "failed to remove output after status update failure " \
                    "from ${archive_aggregate_path}"
            fi
        fi
        log_warning "failed to finalize case status under ${case_dir}"
        return 1
    fi
    return 0
}

run_initial_collection_for_path()
{
    local path_type="$1"
    local root="${RUN_DIR}/initial/${path_type}"
    local aggregate_path
    local -a dtypes
    if [[ "${path_type}" == "hccl" ]]; then
        aggregate_path="${root}/prof_hccl.txt"
        dtypes=("${HCCL_DTYPES[@]}")
    else
        aggregate_path="${root}/prof_api.txt"
        dtypes=("${API_DTYPES[@]}")
    fi

    mkdir -p "${root}"
    : >"${aggregate_path}"

    local dtype
    local index
    for dtype in "${dtypes[@]}"; do
        for index in "${!OP_ALIASES[@]}"; do
            # reducescatter 与 allreduce 算子不支持 int8 类型，跳过该组合避免无效采集
            if [[ "${OP_ALIASES[index]}" == "reducescatter" || "${OP_ALIASES[index]}" == "allreduce" ]] && [[ "${dtype}" == "int8" ]]; then
                log_info "skipping ${path_type} ${OP_ALIASES[index]}/int8 per configuration"
                continue
            fi
            # alltoallv_write 无标准 hccl_test 基线二进制，hcomm 对照走 api 路径（不带 --alg）
            if [[ "${path_type}" == "hccl" && "${OP_ALIASES[index]}" == "alltoallv_write" ]]; then
                log_info "skipping hccl alltoallv_write per configuration (no hccl_test binary)"
                continue
            fi
            local case_dir="${root}/${dtype}/${OP_ALIASES[index]}"
            if ! run_test_case \
                "${path_type}" \
                "${dtype}" \
                "${OP_ALIASES[index]}" \
                "${OP_NAMES[index]}" \
                "${OP_BINARIES[index]}" \
                "${MIN_BYTES}" \
                "${MAX_BYTES}" \
                "${case_dir}" \
                "${aggregate_path}"; then
                mark_issue \
                    "initial ${path_type} collection failed for " \
                    "${OP_ALIASES[index]}/${dtype}"
            fi
        done
    done
}

run_analyzer()
{
    local path_type="$1"
    local input_root="$2"
    local output_root="$3"
    local min_bytes="$4"
    local max_bytes="$5"
    local op_alias="${6:-}"
    local partition_sizes="${7:-}"
    set_run_phase "${path_type}-analysis" "${input_root}"
    local -a command=(
        "${PYTHON_BIN}" "${ANALYZER_PATH}"
        "${input_root}"
        "-p" "${NPUS}"
        "-b" "${min_bytes}"
        "-e" "${max_bytes}"
        "-f" "${STEP_FACTOR}"
        "-w" "${WARMUP_ITERS}"
        "-n" "${MEASURED_ITERS}"
        "-j" "${PARSER_JOBS}"
        "--sync" "${SYNC_MODE}"
        "--output" "${output_root}"
    )
    if [[ "${path_type}" == "hccl" ]]; then
        if [[ -n "${op_alias}" ]]; then
            command+=("--ops" "${op_alias}")
        else
            command+=("--ops" "${SELECTED_OPS_CSV}")
        fi
    fi

    mkdir -p "${output_root}"
    local parser_log="${output_root}/parser_stdout.log"
    local -a statuses
    log_info "analyzing ${path_type} profiles under ${input_root}"
    set +e
    env HCCL_TEST_CCU_PARTITION_SIZES="${partition_sizes}" "${command[@]}" 2>&1 | tee -a "${parser_log}"
    statuses=("${PIPESTATUS[@]}")
    set -e
    if (( statuses[0] != 0 || statuses[1] != 0 )); then
        log_warning \
            "${path_type} analyzer failed: analyzer=${statuses[0]}, tee=${statuses[1]}"
        return 1
    fi
    return 0
}

generate_operator_sizes()
{
    local operator="$1"
    "${PYTHON_BIN}" \
        - \
        "${ANALYZER_PATH}" \
        "${MIN_BYTES}" \
        "${MAX_BYTES}" \
        "${STEP_FACTOR}" \
        "${operator}" \
        "${NPUS}" <<'PY'
import importlib.util
import sys
from pathlib import Path

(
    _,
    analyzer_path,
    min_text,
    max_text,
    factor_text,
    operator,
    npus_text,
) = sys.argv

path = Path(analyzer_path)
spec = importlib.util.spec_from_file_location(
    "hccl_api_prof_analyzer_sizes", path
)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot load profiling analyzer: {path}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

sizes = module.generate_data_sizes(
    module.parse_size(min_text),
    module.parse_size(max_text),
    module.float32_value(factor_text),
    operator,
    int(npus_text),
)
for data_size in sizes:
    print(data_size)
PY
}

run_api_isolated_collection_and_analysis()
{
    if [[ "${BATCH_MODE}" == "1" ]]; then
        run_api_entry_collection_and_analysis
        return $?
    fi
    local root="${RUN_DIR}/initial/api"
    local aggregate_path="${root}/prof_api.txt"
    local analysis_root="${RUN_DIR}/analysis/api"
    mkdir -p "${root}" "${analysis_root}"
    : >"${aggregate_path}"
    local dtype index sizes plan rows partition first last points case_dir case_aggregate_path
    for dtype in "${API_DTYPES[@]}"; do
        for index in "${!OP_ALIASES[@]}"; do
            if [[ "${OP_ALIASES[index]}" == "reducescatter" || "${OP_ALIASES[index]}" == "allreduce" ]] && [[ "${dtype}" == "int8" ]]; then
                log_info "skipping api ${OP_ALIASES[index]}/int8 per configuration"
                continue
            fi
            if ! sizes="$(generate_operator_sizes "${OP_NAMES[index]}")"; then
                mark_issue "failed to generate API data sizes for ${OP_ALIASES[index]}/${dtype}"
                continue
            fi
            plan="${root}/${dtype}/${OP_ALIASES[index]}/ccu_partitions.json"
            local -a plan_args=(--output "${plan}" --warmup "${WARMUP_ITERS}" --iterations "${MEASURED_ITERS}")
            [[ "${BATCH_MODE}" != "0" ]] || plan_args+=(--single)
            if ! rows="$(printf '%s\n' "${sizes}" | "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/ccu_collection_plan.py" "${plan_args[@]}")"; then
                mark_issue "failed to partition API collection for ${OP_ALIASES[index]}/${dtype}"
                continue
            fi
            while IFS=$'\t' read -r partition first last points <&4; do
                [[ -n "${partition}" ]] || continue
                case_dir="${root}/${dtype}/${OP_ALIASES[index]}/part_$(printf '%06d' "${partition}")"
                [[ "${BATCH_MODE}" != "0" ]] || case_dir="${root}/${dtype}/${OP_ALIASES[index]}/${first}"
                case_aggregate_path="${case_dir}/prof_api.txt"
                local exempt=0
                if (( COMM_ONLY == 1 )); then exempt=1; fi
                log_info "CCU record-budget partition ${partition}: sizes=${points}; build artifacts reused"
                if ! run_test_case "api" "${dtype}" "${OP_ALIASES[index]}" "${OP_NAMES[index]}" "${OP_BINARIES[index]}" \
                    "${first}" "${last}" "${case_dir}" "${case_aggregate_path}" "${aggregate_path}" 0 "${points}" "${exempt}" </dev/null; then
                    mark_issue "initial API collection failed for ${OP_ALIASES[index]}/${dtype}/${points}"
                    continue
                fi
                if ! run_analyzer "api" "${case_dir}" "${analysis_root}" "${first}" "${last}" "${OP_ALIASES[index]}" "${points}" </dev/null; then
                    mark_issue "initial API analysis failed for ${OP_ALIASES[index]}/${dtype}/${points}"
                fi
            done 4<<<"${rows}"
        done
    done
}

run_api_entry_collection_and_analysis()
{
    local root="${RUN_DIR}/initial/api"
    local analysis_root="${RUN_DIR}/analysis/api"
    local aggregate_path="${root}/prof_api.txt"
    mkdir -p "${root}" "${analysis_root}"
    : >"${aggregate_path}"
    local dtype index case_dir
    for dtype in "${API_DTYPES[@]}"; do
        for index in "${!OP_ALIASES[@]}"; do
            if [[ "${dtype}" == "int8" && ( "${OP_ALIASES[index]}" == "reducescatter" || "${OP_ALIASES[index]}" == "allreduce" ) ]]; then
                continue
            fi
            case_dir="${root}/${dtype}/${OP_ALIASES[index]}"
            log_info "CCU entry capture: one MPI job for ${OP_ALIASES[index]}/${dtype}; independent collector per size"
            if ! run_test_case "api" "${dtype}" "${OP_ALIASES[index]}" "${OP_NAMES[index]}" "${OP_BINARIES[index]}" \
                "${MIN_BYTES}" "${MAX_BYTES}" "${case_dir}" "${case_dir}/prof_api.txt" "${aggregate_path}" 0 "" 1 1 </dev/null; then
                mark_issue "initial API entry collection failed for ${OP_ALIASES[index]}/${dtype}"
                continue
            fi
            if ! run_analyzer "api" "${case_dir}" "${analysis_root}" "${MIN_BYTES}" "${MAX_BYTES}" "${OP_ALIASES[index]}" </dev/null; then
                mark_issue "initial API entry analysis failed for ${OP_ALIASES[index]}/${dtype}"
            fi
        done
    done
}

merge_path_summaries()
{
    local hccl_summary="-"
    local api_summary="-"
    if [[ -f "${RUN_DIR}/analysis/hccl/summary.csv" ]]; then
        hccl_summary="${RUN_DIR}/analysis/hccl/summary.csv"
    fi
    if [[ -f "${RUN_DIR}/analysis/api/summary.csv" ]]; then
        api_summary="${RUN_DIR}/analysis/api/summary.csv"
    fi

    "${PYTHON_BIN}" - \
        "${ANALYZER_PATH}" \
        "${MODE}" \
        "${NPUS}" \
        "${MIN_BYTES}" \
        "${MAX_BYTES}" \
        "${STEP_FACTOR}" \
        "${SELECTED_OP_NAMES_CSV}" \
        "${SELECTED_DTYPES_CSV}" \
        "${MULTI_NODE}" \
        "${hccl_summary}" \
        "${api_summary}" \
        "${RUN_DIR}/analysis/summary_initial.csv" \
        "${RUN_DIR}/analysis/summary.csv" <<'PY'
import csv
import importlib.util
import shutil
import sys
from pathlib import Path

(
    _,
    analyzer_path,
    mode,
    npus_text,
    min_text,
    max_text,
    factor_text,
    operators_text,
    dtypes_text,
    multi_node_text,
    hccl_summary_text,
    api_summary_text,
    initial_output_text,
    working_output_text,
) = sys.argv

spec = importlib.util.spec_from_file_location(
    "hccl_api_prof_analyzer_merge", analyzer_path
)
if spec is None or spec.loader is None:
    raise SystemExit(f"cannot load profiling analyzer: {analyzer_path}")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

headers = list(
    module.MULTI_NODE_SUMMARY_HEADERS
    if multi_node_text == "1"
    else module.SUMMARY_HEADERS
)
key_fields = ["算子类型", "数据类型", "数据量", "卡数"]
hccl_fields = [
    "hccl通信耗时(us)",
    "hccl通信带宽(GB/s)",
    "hccl首通信任务启动偏差p95(us)",
    "hccl首通信任务启动偏差max(us)",
    "hccl算法",
]
if multi_node_text == "1":
    hccl_fields.extend(
        [
            "hccl跨节点首通信任务启动残差p95(us)",
            "hccl跨节点首通信任务启动残差max(us)",
        ]
    )
hccl_fields.append("hccl loopgroup耗时(us)")
api_fields = [
    "api通信耗时(us)",
    "api框架耗时(us)",
    "api通信带宽(GB/s)",
    "api loopgroup耗时(us)",
    "api kernel启动偏差p95(us)",
    "api kernel启动偏差max(us)",
]
if multi_node_text == "1":
    api_fields.extend(
        [
            "api跨节点kernel启动残差p95(us)",
            "api跨节点kernel启动残差max(us)",
        ]
    )
api_fields.append("api算法")
api_fields.extend(header for _, header in module.API_PROBE_COLUMNS)
api_fields.extend(module.API_PROBE_COVERAGE_HEADERS)

def read_rows(path_text):
    if path_text == "-":
        return {}
    path = Path(path_text)
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != headers:
            raise SystemExit(
                f"summary header mismatch in {path}: "
                f"{reader.fieldnames} != {headers}"
            )
        result = {}
        for row in reader:
            key = tuple(row[field] for field in key_fields)
            if key in result:
                raise SystemExit(f"duplicate summary key in {path}: {key}")
            result[key] = row
        return result

hccl_rows = read_rows(hccl_summary_text)
api_rows = read_rows(api_summary_text)
npus = int(npus_text)
min_bytes = module.parse_size(min_text)
max_bytes = module.parse_size(max_text)
factor = module.float32_value(factor_text)

operators = operators_text.split(",")
dtypes = dtypes_text.split(",")

rows = []
for operator in operators:
    sizes = module.generate_data_sizes(
        min_bytes, max_bytes, factor, operator, npus
    )
    for dtype in dtypes:
        # reducescatter 与 allreduce 算子不支持 int8 类型，跳过该组合避免汇总出现空字段
        if operator in ("ReduceScatter", "AllReduce") and dtype == "int8":
            continue
        for data_size in sizes:
            key = (operator, dtype, str(data_size), str(npus))
            row = {field: "" for field in headers}
            row.update(
                {
                    "算子类型": operator,
                    "数据类型": dtype,
                    "数据量": str(data_size),
                    "卡数": str(npus),
                }
            )
            if mode in {"hccl", "all"} and dtype in {"int8", "fp16", "fp32"}:
                parsed = hccl_rows.get(key)
                if parsed is not None:
                    for field in hccl_fields:
                        row[field] = parsed[field]
            if mode in {"api", "all"}:
                parsed = api_rows.get(key)
                if parsed is not None:
                    for field in api_fields:
                        row[field] = parsed[field]
            rows.append(row)

initial_output = Path(initial_output_text)
working_output = Path(working_output_text)
initial_output.parent.mkdir(parents=True, exist_ok=True)
with initial_output.open(
    "w", encoding="utf-8-sig", newline=""
) as handle:
    writer = csv.DictWriter(handle, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)
shutil.copyfile(initial_output, working_output)
PY
}

check_required_summary_fields()
{
    if ! "${PYTHON_BIN}" - \
        "${RUN_DIR}/analysis/summary.csv" "${MODE}" "${COLLECT_ALG}" "${COMM_ONLY}" "${SCRIPT_DIR}/scripts" <<'PY'
import csv
import sys
from pathlib import Path

_, summary_text, mode, collect_alg, comm_only, scripts_dir = sys.argv
path = Path(summary_text)
hccl_fields = [
    "hccl通信耗时(us)",
    "hccl通信带宽(GB/s)",
    "hccl首通信任务启动偏差p95(us)",
    "hccl首通信任务启动偏差max(us)",
    "hccl loopgroup耗时(us)",
]
api_fields = [
    "api通信耗时(us)",
    "api通信带宽(GB/s)",
    "api loopgroup耗时(us)",
    "api kernel启动偏差p95(us)",
    "api kernel启动偏差max(us)",
]
if collect_alg == "1":
    api_fields.append("api算法")
if comm_only == "1":
    sys.path.insert(0, scripts_dir)
    from benchmark_ccu_probe_retry import quality
missing = []
with path.open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    headers = reader.fieldnames or []
    if "hccl跨节点首通信任务启动残差p95(us)" in headers:
        hccl_fields.extend(
            [
                "hccl跨节点首通信任务启动残差p95(us)",
                "hccl跨节点首通信任务启动残差max(us)",
            ]
        )
    if "api跨节点kernel启动残差p95(us)" in headers:
        api_fields.extend(
            [
                "api跨节点kernel启动残差p95(us)",
                "api跨节点kernel启动残差max(us)",
            ]
        )
    for row in reader:
        key = (
            row["算子类型"],
            row["数据类型"],
            row["数据量"],
            row["卡数"],
        )
        if mode in {"hccl", "all"} and row["数据类型"] != "bf16":
            absent = [field for field in hccl_fields if not row[field]]
            if absent:
                missing.append(("hccl", key, absent))
        if mode in {"api", "all"}:
            absent = [field for field in api_fields if not row[field]]
            if comm_only == "1":
                try:
                    assessment = quality(row)
                    if assessment["classification"] != "normal":
                        print(f"[WARNING] CCU probe {key}: {assessment['classification']}, "
                              f"complete={assessment['complete_samples']}/{assessment['expected_samples']}; "
                              "valid base performance is retained", file=sys.stderr)
                except ValueError as error:
                    absent.append(str(error))
            if absent:
                missing.append(("api", key, absent))
if missing:
    for path_type, key, fields in missing[:20]:
        print(
            f"[WARNING] incomplete {path_type} summary row "
            f"{key}: missing={','.join(fields)}",
            file=sys.stderr,
        )
    if len(missing) > 20:
        print(
            f"[WARNING] {len(missing) - 20} additional incomplete rows",
            file=sys.stderr,
        )
    raise SystemExit(1)
PY
    then
        mark_issue "the merged summary contains incomplete enabled-path fields"
    fi
}

write_anomaly_list()
{
    "${PYTHON_BIN}" - \
        "${RUN_DIR}/analysis/summary.csv" \
        "${MODE}" \
        "${HCCL_SKEW_THRESHOLD_US}" \
        "${API_SKEW_THRESHOLD_US}" \
        "${RUN_DIR}/anomalies.tsv" <<'PY'
import csv
import math
import sys
from pathlib import Path

_, summary_text, mode, hccl_threshold_text, api_threshold_text, output_text = (
    sys.argv
)
hccl_threshold = float(hccl_threshold_text)
api_threshold = float(api_threshold_text)
definitions = []
if mode in {"hccl", "all"}:
    definitions.append(
        (
            "hccl",
            "hccl首通信任务启动偏差p95(us)",
            "hccl首通信任务启动偏差max(us)",
            hccl_threshold,
        )
    )
if mode in {"api", "all"}:
    definitions.append(
        (
            "api",
            "api kernel启动偏差p95(us)",
            "api kernel启动偏差max(us)",
            api_threshold,
        )
    )

anomalies = []
with Path(summary_text).open(
    "r", encoding="utf-8-sig", newline=""
) as handle:
    for row in csv.DictReader(handle):
        for path_type, p95_field, max_field, threshold in definitions:
            if path_type == "hccl" and row["数据类型"] == "bf16":
                continue
            try:
                p95 = float(row[p95_field])
                maximum = float(row[max_field])
            except (TypeError, ValueError):
                continue
            if not (math.isfinite(p95) and math.isfinite(maximum)):
                continue
            if (
                maximum > threshold
                and (
                    maximum > 2.0 * p95
                    or p95 > threshold
                )
            ):
                anomalies.append(
                    (
                        path_type,
                        row["算子类型"],
                        row["数据类型"],
                        row["数据量"],
                        row["卡数"],
                        str(p95),
                        str(maximum),
                    )
                )

with Path(output_text).open("w", encoding="utf-8", newline="") as handle:
    for item in anomalies:
        handle.write("\t".join(item) + "\n")
PY
}

initialize_retry_history()
{
    "${PYTHON_BIN}" - "${RUN_DIR}/retry_history.csv" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
headers = [
    "路径",
    "算子类型",
    "数据类型",
    "数据量",
    "尝试次数",
    "状态",
    "旧p95(us)",
    "旧max(us)",
    "新p95(us)",
    "新max(us)",
    "是否仍异常",
    "目录",
    "重跑原因",
    "是否采用",
    "完整样本数",
    "预期样本数",
    "是否达标",
    "采用后完整样本数",
]
with path.open("w", encoding="utf-8-sig", newline="") as handle:
    csv.writer(handle).writerow(headers)
PY
}

append_retry_history()
{
    "${PYTHON_BIN}" - "${RUN_DIR}/retry_history.csv" "$@" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
with path.open("a", encoding="utf-8", newline="") as handle:
    csv.writer(handle).writerow(sys.argv[2:])
PY
}

record_probe_retry_shadow()
{
    "${PYTHON_BIN}" - "${SCRIPT_DIR}/scripts" "${RUN_DIR}" "$@" <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
from benchmark_ccu_probe_retry import record_attempt
record_attempt(Path(sys.argv[2]), *sys.argv[3:])
PY
}

operator_index()
{
    local requested="$1"
    local index
    for index in "${!OP_NAMES[@]}"; do
        if [[ "${OP_NAMES[index]}" == "${requested}" ]]; then
            echo "${index}"
            return 0
        fi
    done
    return 1
}

summary_side_values()
{
    local path_type="$1"
    local operator="$2"
    local dtype="$3"
    local data_size="$4"
    "${PYTHON_BIN}" - \
        "${RUN_DIR}/analysis/summary.csv" \
        "${path_type}" \
        "${operator}" \
        "${dtype}" \
        "${data_size}" \
        "${NPUS}" <<'PY'
import csv
import sys
from pathlib import Path

_, summary_text, path_type, operator, dtype, size, ranks = sys.argv
if path_type == "hccl":
    fields = (
        "hccl首通信任务启动偏差p95(us)",
        "hccl首通信任务启动偏差max(us)",
    )
else:
    fields = (
        "api kernel启动偏差p95(us)",
        "api kernel启动偏差max(us)",
    )
with Path(summary_text).open(
    "r", encoding="utf-8-sig", newline=""
) as handle:
    matches = [
        row
        for row in csv.DictReader(handle)
        if row["算子类型"] == operator
        and row["数据类型"] == dtype
        and row["数据量"] == size
        and row["卡数"] == ranks
    ]
if len(matches) != 1:
    raise SystemExit(
        f"expected one summary row for "
        f"{operator}/{dtype}/{size}/{ranks}, found {len(matches)}"
    )
print(matches[0][fields[0]] + "\t" + matches[0][fields[1]])
PY
}

update_summary_from_retry()
{
    local path_type="$1"
    local retry_summary="$2"
    local operator="$3"
    local dtype="$4"
    local data_size="$5"
    local reason="${6:-start_skew}"
    "${PYTHON_BIN}" - \
        "${RUN_DIR}/analysis/summary.csv" \
        "${retry_summary}" \
        "${path_type}" \
        "${operator}" \
        "${dtype}" \
        "${data_size}" \
        "${NPUS}" "${COMM_ONLY}" "${COLLECT_ALG}" "${FORCED_ALG}" "${SCRIPT_DIR}/scripts" "${reason}" <<'PY'
import csv
import os
import sys
from pathlib import Path

(
    _,
    working_text,
    retry_text,
    path_type,
    operator,
    dtype,
    data_size,
    ranks,
    comm_only,
    collect_alg,
    forced_alg,
    scripts_dir,
    reason,
) = sys.argv
working = Path(working_text)
retry = Path(retry_text)

with working.open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    headers = reader.fieldnames
    rows = list(reader)
if headers is None:
    raise SystemExit(f"working summary has no header: {working}")
with retry.open("r", encoding="utf-8-sig", newline="") as handle:
    retry_reader = csv.DictReader(handle)
    if retry_reader.fieldnames != headers:
        raise SystemExit(
            f"retry summary header mismatch: {retry_reader.fieldnames} != {headers}"
        )
    retry_rows = list(retry_reader)

def is_target(row):
    return (
        row["算子类型"] == operator
        and row["数据类型"] == dtype
        and row["数据量"] == data_size
        and row["卡数"] == ranks
    )

targets = [row for row in rows if is_target(row)]
replacements = [row for row in retry_rows if is_target(row)]
if len(targets) != 1 or len(replacements) != 1:
    raise SystemExit(
        f"retry row match failed: working={len(targets)}, "
        f"retry={len(replacements)}"
    )

if path_type == "hccl":
    fields = [
        "hccl通信耗时(us)",
        "hccl通信带宽(GB/s)",
        "hccl首通信任务启动偏差p95(us)",
        "hccl首通信任务启动偏差max(us)",
    ]
    if "hccl跨节点首通信任务启动残差p95(us)" in headers:
        fields.extend(
            [
                "hccl跨节点首通信任务启动残差p95(us)",
                "hccl跨节点首通信任务启动残差max(us)",
            ]
        )
    fields.append("hccl loopgroup耗时(us)")
    p95_field = "hccl首通信任务启动偏差p95(us)"
    max_field = "hccl首通信任务启动偏差max(us)"
else:
    fields = [
        "api通信耗时(us)",
        "api通信带宽(GB/s)",
        "api loopgroup耗时(us)",
        "api kernel启动偏差p95(us)",
        "api kernel启动偏差max(us)",
    ]
    if "api跨节点kernel启动残差p95(us)" in headers:
        fields.extend(
            [
                "api跨节点kernel启动残差p95(us)",
                "api跨节点kernel启动残差max(us)",
            ]
        )
    fields.append("api算法")
    p95_field = "api kernel启动偏差p95(us)"
    max_field = "api kernel启动偏差max(us)"

replacement = replacements[0]
adopted = True
complete = expected = selected_complete = "-"
enough = True
required_fields = list(fields)
if path_type == "api":
    # Select every API value from this attempt, including Wait/Event residual,
    # all five probe stages, coverage and actual algorithm. Never splice stages
    # from a new capture into the old attempt's communication measurements.
    fields = [field for field in headers if field.startswith("api")]
    if collect_alg != "1" and not forced_alg:
        required_fields.remove("api算法")
    sys.path.insert(0, scripts_dir)
    from benchmark_ccu_probe_retry import (
        BASE_FIELDS, COVERAGE_FIELDS, has_enough_probes, nonnegative, prefer_retry
    )
    if any(nonnegative(replacement.get(field)) is None for field in BASE_FIELDS):
        raise SystemExit("retry row has invalid API base timings")
    if comm_only == "1":
        try:
            adopted = prefer_retry(targets[0], replacement, coverage_retry=reason == "probe_missing")
        except ValueError as error:
            raise SystemExit(str(error)) from error
        complete, expected = (replacement[field] for field in COVERAGE_FIELDS[:2])
required = [field for field in required_fields if not replacement[field]]
if required:
    raise SystemExit(
        f"retry row has empty {path_type} fields: {','.join(required)}"
    )
if adopted:
    for field in fields:
        targets[0][field] = replacement[field]
    temporary = working.with_name(working.name + f".{os.getpid()}.tmp")
    with temporary.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, working)
selected = targets[0]
if path_type == "api" and comm_only == "1":
    enough = has_enough_probes(selected)
    selected_complete = selected[COVERAGE_FIELDS[0]]
print("\t".join((replacement[p95_field], replacement[max_field],
                  "yes" if adopted else "no", str(complete), str(expected),
                  "yes" if enough else "no", str(selected_complete))))
PY
}

is_skew_anomalous()
{
    local path_type="$1"
    local p95="$2"
    local maximum="$3"
    local threshold
    if [[ "${path_type}" == "hccl" ]]; then
        threshold="${HCCL_SKEW_THRESHOLD_US}"
    else
        threshold="${API_SKEW_THRESHOLD_US}"
    fi
    "${PYTHON_BIN}" - "${p95}" "${maximum}" "${threshold}" <<'PY'
import math
import sys

p95, maximum, threshold = map(float, sys.argv[1:])
raise SystemExit(
    0
    if (
        math.isfinite(p95)
        and math.isfinite(maximum)
        and maximum > threshold
        and (
            maximum > 2.0 * p95
            or p95 > threshold
        )
    )
    else 1
)
PY
}

retry_one_anomaly()
{
    local path_type="$1"
    local operator="$2"
    local summary_dtype="$3"
    local data_size="$4"
    local old_p95="$5"
    local old_max="$6"
    local reason="${7:-start_skew}"
    local limit="${MAX_RETRIES}"
    if [[ "${reason}" == "probe_missing" ]]; then
        limit="${MAX_PROBE_RETRIES}"
    fi
    local index
    index="$(operator_index "${operator}")" || {
        mark_issue "cannot map operator ${operator} for retry"
        return
    }

    local command_dtype="${summary_dtype}"
    if [[ "${path_type}" == "api" && "${summary_dtype}" == "bf16" ]]; then
        command_dtype="bfp16"
    fi

    local current_p95="${old_p95}"
    local current_max="${old_max}"
    local attempt
    local resolved=0
    for (( attempt = 1; attempt <= limit; ++attempt )); do
        local attempt_start_ns
        attempt_start_ns="$(monotonic_time_ns)"
        log_info "retry attempt ${attempt}/${limit}: ${path_type}/${operator}/${summary_dtype}/${data_size}, reason=${reason}"
        local previous_p95="${current_p95}"
        local previous_max="${current_max}"
        local retry_root="${RUN_DIR}/retries/${path_type}/${summary_dtype}/${OP_ALIASES[index]}/${data_size}"
        local attempt_number=1
        while [[ -e "${retry_root}/attempt_${attempt_number}" ]]; do
            attempt_number=$((attempt_number + 1))
        done
        local attempt_dir="${retry_root}/attempt_${attempt_number}"
        mkdir -p "${retry_root}"
        mkdir "${attempt_dir}"
        local aggregate_path
        if [[ "${path_type}" == "hccl" ]]; then
            aggregate_path="${attempt_dir}/prof_hccl.txt"
        else
            aggregate_path="${attempt_dir}/prof_api.txt"
        fi
        : >"${aggregate_path}"

        local status="PASS"
        local new_p95=""
        local new_max=""
        local still_anomalous="unknown"
        local adopted="no"
        local complete="-"
        local expected="-"
        local enough="no"
        local selected_complete="-"

        local retry_startup_exempt=0
        if [[ "${path_type}" == "api" && "${reason}" == "probe_missing" ]]; then retry_startup_exempt=1; fi
        if ! run_test_case \
            "${path_type}" \
            "${command_dtype}" \
            "${OP_ALIASES[index]}" \
            "${OP_NAMES[index]}" \
            "${OP_BINARIES[index]}" \
            "${data_size}" \
            "${data_size}" \
            "${attempt_dir}" \
            "${aggregate_path}" "" 0 "" "${retry_startup_exempt}"; then
            local case_status=""
            case_status="$(read_case_status "${attempt_dir}" || true)"
            if [[ "${case_status}" == "TIMEOUT" ]]; then
                status="TIMEOUT"
            else
                status="COLLECT_FAIL"
            fi
        elif ! run_analyzer \
            "${path_type}" \
            "${attempt_dir}" \
            "${attempt_dir}/analysis" \
            "${data_size}" \
            "${data_size}" \
            "${OP_ALIASES[index]}"; then
            status="PARSE_FAIL"
        else
            local update_output
            if ! update_output="$(update_summary_from_retry \
                "${path_type}" \
                "${attempt_dir}/analysis/summary.csv" \
                "${operator}" \
                "${summary_dtype}" \
                "${data_size}" "${reason}")"; then
                status="UPDATE_FAIL"
            else
                IFS=$'\t' read -r new_p95 new_max adopted complete expected enough selected_complete <<<"${update_output}"
                if [[ "${adopted}" == "yes" ]]; then
                    current_p95="${new_p95}"
                    current_max="${new_max}"
                fi
                if is_skew_anomalous \
                    "${path_type}" "${current_p95}" "${current_max}"; then
                    still_anomalous="yes"
                else
                    still_anomalous="no"
                    resolved=1
                fi
                if [[ "${reason}" == "probe_missing" ]]; then
                    # Keep the best whole capture until normal or accepted low coverage.
                    # A partial improvement remains selected even on exhaustion.
                    resolved=0
                    [[ "${enough}" == "yes" ]] && resolved=1
                    log_info "CCU probe coverage: candidate=${complete}/${expected}, selected=${selected_complete}/${expected}, adopted=${adopted}, enough=${enough}"
                fi
            fi
        fi

        if [[ "${status}" != "PASS" ]]; then
            if [[ "${reason}" == "probe_missing" ]]; then
                log_warning "CCU probe retry ${attempt} failed for ${operator}/${summary_dtype}/${data_size}: ${status}"
            else
                mark_issue \
                    "${path_type} retry ${attempt} failed for " \
                    "${operator}/${summary_dtype}/${data_size}: ${status}"
            fi
        fi
        append_retry_history \
            "${path_type}" \
            "${operator}" \
            "${summary_dtype}" \
            "${data_size}" \
            "${attempt_number}" \
            "${status}" \
            "${previous_p95}" \
            "${previous_max}" \
            "${new_p95}" \
            "${new_max}" \
            "${still_anomalous}" \
            "${attempt_dir}" \
            "${reason}" \
            "${adopted}" \
            "${complete}" \
            "${expected}" \
            "${enough}" \
            "${selected_complete}"

        set_run_phase "retry-selection" "${attempt_dir}"
        if [[ "${path_type}" == "api" && "${COMM_ONLY}" == "1" && "${reason}" == "probe_missing" ]]; then
            local elapsed_ns
            elapsed_ns=$(( $(monotonic_time_ns) - attempt_start_ns ))
            if ! record_probe_retry_shadow "${operator}" "${summary_dtype}" \
                "${data_size}" "${NPUS}" "${attempt}" "${status}" \
                "${attempt_dir}/analysis/summary.csv" "${elapsed_ns}"; then
                log_warning "could not write CCU probe retry shadow; inspect ${attempt_dir}"
            fi
        fi

        if (( resolved == 1 )); then
            log_info \
                "${path_type} ${reason} resolved for " \
                "${operator}/${summary_dtype}/${data_size} at attempt ${attempt}"
            break
        fi
    done

    if (( resolved == 0 )); then
        if [[ "${reason}" == "probe_missing" ]]; then
            log_warning "CCU probe coverage remains insufficient after ${limit} attempts for ${operator}/${summary_dtype}/${data_size}; valid base performance is retained and the final five stages are hidden"
        else
            mark_issue \
            "${path_type} ${reason} remains after ${limit} retries for " \
            "${operator}/${summary_dtype}/${data_size}; " \
            "last successful p95/max=${current_p95}/${current_max}"
        fi
    fi
}

process_probe_gaps()
{
    : >"${RUN_DIR}/probe_gaps.tsv"
    if (( COMM_ONLY == 0 || API_READY == 0 )); then
        return
    fi
    if ! "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/benchmark_ccu_probe_retry.py" \
        --run-dir "${RUN_DIR}" --summary "${RUN_DIR}/analysis/summary.csv" \
        --output "${RUN_DIR}/probe_gaps.tsv" --ranks "${NPUS}" --step-factor "${STEP_FACTOR}" \
        --retry-enabled "${PROBE_RETRY_ENABLED}"; then
        mark_issue "could not determine low-coverage CCU probe points"
        return
    fi
    local count
    count="$(wc -l <"${RUN_DIR}/probe_gaps.tsv" | tr -d '[:space:]')"
    RETRY_CASE_COUNT=$((RETRY_CASE_COUNT + count))
    (( count > 0 )) || return 0
    log_info "CCU probe retry queue contains ${count} points; each allows up to ${MAX_PROBE_RETRIES} fresh single-size jobs"
    while IFS=$'\t' read -r path_type operator dtype data_size _ranks p95 maximum <&4; do
        [[ -n "${path_type}" ]] || continue
        retry_one_anomaly "${path_type}" "${operator}" "${dtype}" \
            "${data_size}" "${p95}" "${maximum}" "probe_missing" </dev/null
    done 4<"${RUN_DIR}/probe_gaps.tsv"
}

process_anomalies()
{
    initialize_retry_history
    RETRY_CASE_COUNT=0
    process_probe_gaps
    if (( MULTI_NODE == 1 && ENABLE_MULTINODE_SKEW_RETRY == 0 )); then
        : >"${RUN_DIR}/anomalies.tsv"
        log_info \
            "multi-node start-skew metrics are retained, but anomaly retries " \
            "are disabled unless --enable-multinode-skew-retry is supplied"
        return
    fi
    write_anomaly_list

    local anomaly_count
    anomaly_count="$(wc -l <"${RUN_DIR}/anomalies.tsv" | tr -d '[:space:]')"
    if (( RETRY_ENABLED == 0 )); then
        log_info \
            "retry is disabled; skipped ${anomaly_count} anomalous case(s) " \
            "and retained the selected summary"
        return
    fi
    RETRY_CASE_COUNT=$((RETRY_CASE_COUNT + anomaly_count))
    if (( anomaly_count == 0 )); then
        log_info "retry queue is empty; no cases require retry"
        return
    fi
    log_info "retry queue contains ${anomaly_count} cases; each case allows up to ${MAX_RETRIES} attempts"

    local retry_index=0
    while IFS=$'\t' read -r \
        path_type operator dtype data_size _ranks p95 maximum <&3; do
        [[ -n "${path_type}" ]] || continue
        retry_index=$((retry_index + 1))
        log_info "retrying case ${retry_index}/${anomaly_count}: ${path_type}/${operator}/${dtype}/${data_size}, current p95/max=${p95}/${maximum} us"
        retry_one_anomaly \
            "${path_type}" \
            "${operator}" \
            "${dtype}" \
            "${data_size}" \
            "${p95}" \
            "${maximum}" </dev/null
    done 3<"${RUN_DIR}/anomalies.tsv"
}

verify_forced_algorithm()
{
    [[ -n "${FORCED_ALG}" ]] || return 0
    if ! "${PYTHON_BIN}" "${SCRIPT_DIR}/scripts/verify_algorithm_request.py" \
        --summary "${RUN_DIR}/analysis/summary.csv" \
        --operator "${OP_NAMES[0]}" --requested "${FORCED_ALG}" \
        --run-dir "${RUN_DIR}" \
        --output "${RUN_DIR}/analysis/algorithm_verification.json"; then
        mark_issue "algorithm request verification found a mismatch or incomplete result; see ${RUN_DIR}/analysis/algorithm_verification.json"
        return 1
    fi
    return 0
}

clear_algorithm_columns()
{
    local summary="${RUN_DIR}/analysis/summary.csv"
    [[ -f "${summary}" ]] || return 0
    "${PYTHON_BIN}" - "${summary}" "${FORCED_ALG}" <<'PY'
import csv
import sys
from pathlib import Path

summary = Path(sys.argv[1])
preserve_api_algorithm = bool(sys.argv[2])
with summary.open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    headers = reader.fieldnames
    rows = list(reader)
if headers is None:
    raise SystemExit(f"summary has no header: {summary}")
for field in ("api算法", "hccl算法"):
    if field == "api算法" and preserve_api_algorithm:
        continue
    if field not in headers:
        headers.append(field)
    for row in rows:
        row[field] = ""
with summary.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)
print("kept API algorithm evidence for --alg" if preserve_api_algorithm else
      "cleared algorithm columns (--collect-alg not enabled)", file=sys.stderr)
PY
}

run_algorithm_collection_for_path()
{
    local path_type="$1"
    local root="${RUN_DIR}/alg/${path_type}"
    local aggregate="${root}/prof_${path_type}.txt"
    local output="${RUN_DIR}/alg/${path_type}_algorithms.csv"
    mkdir -p "${root}"
    : >"${aggregate}"
    printf '算子类型,数据类型,数据量,卡数,算法\n' >"${output}"
    local -a dtypes
    if [[ "${path_type}" == "hccl" ]]; then
        dtypes=("${HCCL_DTYPES[@]}")
    else
        dtypes=("${API_DTYPES[@]}")
    fi
    local dtype index
    for dtype in "${dtypes[@]}"; do
        for index in "${!OP_ALIASES[@]}"; do
            # Match measured collection: this operator has no hccl_test binary.
            if [[ "${path_type}" == "hccl" && "${OP_ALIASES[index]}" == "alltoallv_write" ]]; then
                continue
            fi
            if [[ "${OP_ALIASES[index]}" == "reducescatter" || "${OP_ALIASES[index]}" == "allreduce" ]] && [[ "${dtype}" == "int8" ]]; then
                continue
            fi
            local case_dir="${root}/${dtype}/${OP_ALIASES[index]}"
            local sizes
            if ! sizes="$(generate_operator_sizes "${OP_NAMES[index]}")"; then
                log_warning "failed to generate data sizes for ${path_type} ${OP_ALIASES[index]}/${dtype}"
                continue
            fi
            if [[ -z "${sizes}" ]]; then
                log_warning "data-size list is empty for ${path_type} ${OP_ALIASES[index]}/${dtype}"
                continue
            fi
            log_info "collecting algorithms: ${path_type} ${OP_ALIASES[index]}/${dtype}"
            local part_csv="${case_dir}/algorithms.csv"
            mkdir -p "${case_dir}"
            printf '算子类型,数据类型,数据量,卡数,算法\n' >"${part_csv}"
            local data_size
            while IFS= read -r data_size <&4; do
                [[ -n "${data_size}" ]] || continue
                local size_case_dir="${case_dir}/${data_size}"
                if ! run_test_case \
                    "${path_type}" "${dtype}" "${OP_ALIASES[index]}" \
                    "${OP_NAMES[index]}" "${OP_BINARIES[index]}" \
                    "${data_size}" "${data_size}" "${size_case_dir}" \
                    "${aggregate}" "" 1 </dev/null; then
                    log_warning "algorithm collection run failed for ${path_type} ${OP_ALIASES[index]}/${dtype}/${data_size}"
                    continue
                fi
                local size_csv="${size_case_dir}/algorithms.csv"
                if ! "${PYTHON_BIN}" \
                    "${SCRIPT_DIR}/scripts/extract_case_algorithms.py" \
                    --case-dir "${size_case_dir}" \
                    --operator "${OP_NAMES[index]}" \
                    --dtype "${dtype}" \
                    --ranks "${NPUS}" \
                    --sizes "${data_size}" \
                    --output "${size_csv}" </dev/null; then
                    log_warning "algorithm extraction failed for ${path_type} ${OP_ALIASES[index]}/${dtype}/${data_size}"
                    continue
                fi
                tail -n +2 "${size_csv}" >>"${part_csv}"
            done 4<<<"${sizes}"
            if ! tail -n +2 "${part_csv}" | grep -q .; then
                log_warning "no algorithms resolved for ${path_type} ${OP_ALIASES[index]}/${dtype}"
                continue
            fi
            tail -n +2 "${part_csv}" >>"${output}"
        done
    done
}

patch_algorithm_columns()
{
    local summary="${RUN_DIR}/analysis/summary.csv"
    [[ -f "${summary}" ]] || return 0
    "${PYTHON_BIN}" - \
        "${summary}" \
        "${RUN_DIR}/alg/hccl_algorithms.csv" \
        "${RUN_DIR}/alg/api_algorithms.csv" <<'PY'
import csv
import sys
from pathlib import Path

summary = Path(sys.argv[1])
hccl_csv = Path(sys.argv[2])
api_csv = Path(sys.argv[3])

def load(path):
    result = {}
    if not path.is_file():
        return result
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (
                row["算子类型"],
                row["数据类型"],
                str(row["数据量"]),
                str(row["卡数"]),
            )
            result[key] = row["算法"]
    return result

hccl_map = load(hccl_csv)
api_map = load(api_csv)
with summary.open("r", encoding="utf-8-sig", newline="") as handle:
    reader = csv.DictReader(handle)
    headers = reader.fieldnames
    rows = list(reader)
if headers is None:
    raise SystemExit(f"summary has no header: {summary}")
for field in ("hccl算法", "api算法"):
    if field not in headers:
        headers.append(field)
        for row in rows:
            row.setdefault(field, "")
patched_hccl = 0
patched_api = 0
for row in rows:
    key = (
        row["算子类型"],
        row["数据类型"],
        str(row["数据量"]),
        str(row["卡数"]),
    )
    if key in hccl_map:
        row["hccl算法"] = hccl_map[key]
        patched_hccl += 1
    if key in api_map:
        row["api算法"] = api_map[key]
        patched_api += 1
with summary.open("w", encoding="utf-8-sig", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=headers)
    writer.writeheader()
    writer.writerows(rows)
print(
    f"patched algorithm columns: hccl={patched_hccl}, api={patched_api}",
    file=sys.stderr,
)
PY
}

publish_final_csv()
{
    local source="${RUN_DIR}/analysis/summary.csv"
    [[ -f "${source}" ]] || fatal "final working summary is missing: ${source}"
    local temporary="${FINAL_CSV}.tmp.$$"
    if [[ "${COMM_ONLY}" == "1" && "${MODE}" != "hccl" ]]; then
        "${PYTHON_BIN}" - "${SCRIPT_DIR}/scripts" "${source}" "${temporary}" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from benchmark_ccu_probe_retry import mask_summary
mask_summary(Path(sys.argv[2]), Path(sys.argv[3]))
PY
    else
        cp "${source}" "${temporary}"
    fi
    mv "${temporary}" "${FINAL_CSV}"
    local report_extension
    for report_extension in json csv; do
        if [[ -f "${RUN_DIR}/analysis/algorithm_verification.${report_extension}" ]]; then
            cp "${RUN_DIR}/analysis/algorithm_verification.${report_extension}" \
                "${FINAL_CSV%.csv}.algorithm_verification.${report_extension}"
        fi
    done
    log_info "final benchmark CSV: ${FINAL_CSV}"
}

main()
{
    local initial_phase_start_ns
    local initial_phase_elapsed_ns=0
    local retry_phase_start_ns
    local retry_phase_elapsed_ns=0

    parse_arguments "$@"
    configure_selections
    validate_scalar_arguments
    configure_collection_diagnosis
    if (( DRY_RUN == 1 || CHECK_ONLY == 1 )); then
        local action="preview"
        (( CHECK_ONLY == 0 )) || action="check"
        run_overview_command "${action}" "$@"
        return $?
    fi
    create_run_directory
    initialize_run_overview "$@"

    log_info "benchmark directory: ${RUN_DIR}"
    log_info \
        "configuration: mode=${MODE}, soc=${SOC_TARGET}, " \
        "compute_unit=${COMPUTE_UNIT}, ranks=${NPUS}, npus_per_node=${NPUS_PER_NODE}, " \
        "nodes=${NODE_COUNT}, hostfile=${HOSTFILE:-none}, " \
        "ssh_user=${SSH_USER}, multinode_skew_retry=${ENABLE_MULTINODE_SKEW_RETRY}, " \
        "ops=${SELECTED_OPS_CSV}, dtypes=${SELECTED_DTYPES_CSV}, " \
        "range=${MIN_BYTES}..${MAX_BYTES}, factor=${STEP_FACTOR}, " \
        "api_batch_mode=${BATCH_MODE}, retry_enabled=${RETRY_ENABLED}, " \
        "mpich=${MPICH_DIR}, topo=${TOPO_FILE}"
    local build_mode="rebuild"
    if (( SKIP_BUILD == 1 )); then
        build_mode="reuse"
    fi
    local algorithm="${FORCED_ALG:-auto}"
    local algorithm_operator="none"
    if [[ -n "${FORCED_ALG}" ]]; then
        algorithm_operator="${OP_ALIASES[0]}"
    fi
    log_info \
        "build configuration: build_mode=${build_mode}, " \
        "custom_op_mode=${CCU_MODE}, package=custom_op_ccu, " \
        "operator=${algorithm_operator}, algorithm=${algorithm}"
    if [[ "${MODE}" == "hccl" ]]; then
        log_info "--batch-mode affects only API collection; HCCL remains batched"
    elif [[ "${BATCH_MODE}" == "0" ]]; then
        log_info "API collection uses one fresh MPI job per data size"
    else
        if (( COMM_ONLY == 1 )); then
            log_info "API CCU probes use one MPI job per operator/dtype and one collector per size"
        else
            log_info "API collection uses one MPI job for each full data-size range"
        fi
    fi
    if [[ "${MODE}" == "all" ]] && (( ${#HCCL_DTYPES[@]} == 0 )); then
        log_info "HCCL collection skipped: selected dtypes are API-only"
    fi

    initial_phase_start_ns="$(monotonic_time_ns)"
    set_run_phase "environment"
    load_cann_environment
    validate_common_environment

    if mode_has_hccl; then
        set_run_phase "hccl-build"
        local hccl_prepare_ok=1
        if (( SKIP_BUILD == 1 )); then
            reuse_hccl_build || hccl_prepare_ok=0
        else
            build_hccl || hccl_prepare_ok=0
        fi
        if (( hccl_prepare_ok == 1 )); then
            HCCL_READY=1
        elif [[ "${MODE}" == "hccl" ]]; then
            fatal "hccl_test preparation failed in hccl-only mode"
        else
            mark_issue "hccl_test preparation failed; continuing the API pipeline"
        fi
    fi

    if mode_has_api; then
        set_run_phase "api-build"
        local api_prepare_ok=1
        if (( SKIP_BUILD == 1 )); then
            reuse_api_build || api_prepare_ok=0
        else
            if ! build_and_install_custom_op || ! build_api; then
                api_prepare_ok=0
            fi
        fi
        if (( api_prepare_ok == 1 )); then
            API_READY=1
        elif [[ "${MODE}" == "api" ]]; then
            fatal "hccl_api_test preparation failed in api-only mode"
        else
            mark_issue "hccl_api_test preparation failed; continuing the HCCL pipeline"
        fi
    fi

    set_run_phase "deployment"
    validate_multinode_remote_environment

    if (( HCCL_READY == 1 )); then
        run_initial_collection_for_path "hccl"
        if ! run_analyzer \
            "hccl" \
            "${RUN_DIR}/initial/hccl" \
            "${RUN_DIR}/analysis/hccl" \
            "${MIN_BYTES}" \
            "${MAX_BYTES}"; then
            mark_issue "initial HCCL analysis failed"
        fi
    fi

    if (( API_READY == 1 )); then
        if [[ "${BATCH_MODE}" == "0" ]] || (( COMM_ONLY == 1 )); then
            run_api_isolated_collection_and_analysis
        else
            run_initial_collection_for_path "api"
            if ! run_analyzer \
                "api" \
                "${RUN_DIR}/initial/api" \
                "${RUN_DIR}/analysis/api" \
                "${MIN_BYTES}" \
                "${MAX_BYTES}"; then
                mark_issue "initial API analysis failed"
            fi
        fi
    fi

    set_run_phase "summary"
    merge_path_summaries
    if (( COLLECT_ALG == 1 )); then
        set_run_phase "algorithm-collection"
        # HCCL algorithms are collected by a dedicated DEBUG pass. API
        # algorithms already come from the normal engine-ctx analysis, so no
        # extra API pass is needed (and the API CCU path does not emit the
        # selector-engine records this pass relies on).
        if (( HCCL_READY == 1 )); then
            run_algorithm_collection_for_path "hccl"
        fi
        patch_algorithm_columns
    else
        clear_algorithm_columns
    fi
    initial_phase_elapsed_ns=$((
        $(monotonic_time_ns) - initial_phase_start_ns
    ))
    retry_phase_start_ns="$(monotonic_time_ns)"
    set_run_phase "retry"
    process_anomalies
    check_required_summary_fields
    set_run_phase "algorithm-verification"
    verify_forced_algorithm || true
    retry_phase_elapsed_ns=$((
        $(monotonic_time_ns) - retry_phase_start_ns
    ))
    if (( RETRY_CASE_COUNT == 0 )); then
        retry_phase_elapsed_ns=0
    fi
    set_run_phase "publish"
    publish_final_csv

    log_info "execution duration summary:"
    log_info \
        "  initial execution: $(format_duration_ns "${initial_phase_elapsed_ns}")"
    log_info "  retry execution (${RETRY_CASE_COUNT} cases): $(format_duration_ns "${retry_phase_elapsed_ns}")"

    set_run_phase "completed"
    if (( HAD_ISSUES != 0 )); then
        log_warning "benchmark completed with issues; see ${BENCHMARK_LOG}"
        return 1
    fi
    log_info "benchmark completed successfully"
    return 0
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main "$@"
fi
