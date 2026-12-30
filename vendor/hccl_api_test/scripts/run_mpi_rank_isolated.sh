#!/usr/bin/env bash
# Isolate per-node Ascend logs/profiling and publish global-rank metadata.

set -Eeuo pipefail

usage()
{
    echo "Usage: run_mpi_rank_isolated.sh CASE_ROOT NPUS_PER_NODE PROFILING -- COMMAND [ARG...]" >&2
}

if (( $# < 5 )) || [[ "$4" != "--" ]]; then
    usage
    exit 2
fi

case_root="$1"
npus_per_node="$2"
profiling_enabled="$3"
shift 4

global_rank="${PMI_RANK:-${PMIX_RANK:-${OMPI_COMM_WORLD_RANK:-}}}"
local_rank="${MPI_LOCALRANKID:-${PMI_LOCAL_RANK:-${PMIX_LOCAL_RANK:-${OMPI_COMM_WORLD_LOCAL_RANK:-}}}}"
if [[ ! "${global_rank}" =~ ^[0-9]+$ ]]; then
    echo "cannot determine the MPI global rank from PMI/PMIx/Open MPI variables" >&2
    exit 2
fi
if [[ ! "${npus_per_node}" =~ ^[1-9][0-9]*$ ]]; then
    echo "invalid NPUS_PER_NODE: ${npus_per_node}" >&2
    exit 2
fi
if [[ -z "${local_rank}" ]]; then
    local_rank=$((global_rank % npus_per_node))
fi
if [[ ! "${local_rank}" =~ ^[0-9]+$ ]] || (( local_rank >= npus_per_node )); then
    echo "invalid MPI local rank ${local_rank} for ${npus_per_node} NPUs per node" >&2
    exit 2
fi
expected_local_rank=$((global_rank % npus_per_node))
if (( local_rank != expected_local_rank )); then
    echo "MPI rank placement is incompatible with hccl_test: global rank ${global_rank} has local rank ${local_rank}, expected ${expected_local_rank}" >&2
    exit 2
fi

hostname_text="$(hostname)"
hostname_key="$(printf '%s' "${hostname_text}" | tr -c 'A-Za-z0-9_.-' '_')"
node_index=$((global_rank / npus_per_node))
boot_id=""
if [[ -r /proc/sys/kernel/random/boot_id ]]; then
    read -r boot_id </proc/sys/kernel/random/boot_id
fi
if [[ -n "${HCCL_TEST_NODE_BOOT_IDS:-}" ]]; then
    IFS=',' read -r -a expected_boot_ids <<<"${HCCL_TEST_NODE_BOOT_IDS}"
    if [[ -z "${boot_id}" || "${expected_boot_ids[node_index]:-}" != "${boot_id}" ]]; then
        echo "MPI rank ${global_rank} was placed on an unexpected physical node" >&2
        exit 2
    fi
fi
node_key="node_${node_index}_${hostname_key}"
node_root="${case_root}/nodes/${node_key}"
manifest_root="${case_root}/rank_manifests"
mkdir -p "${node_root}/logs" "${manifest_root}"
if [[ -n "${HCCL_API_TEST_CAPTURE_MODE:-}" && "${local_rank}" == "0" ]]; then
    python3 "$(dirname "$0")/measurement_mode.py" archive \
        "${HCCL_API_TEST_PACKAGE_MARKER:?missing package marker path}" \
        "${HCCL_API_TEST_CAPTURE_MODE}" --output "${node_root}"
fi
if [[ "${profiling_enabled}" == "1" ]]; then
    mkdir -p "${node_root}/profiling"
    export HCCL_TEST_PROFILING_PATH="${node_root}/profiling"
fi
export ASCEND_PROCESS_LOG_PATH="${node_root}/logs"

manifest="${manifest_root}/rank_${global_rank}.env"
temporary="${manifest}.tmp.$$"
{
    printf 'global_rank=%s\n' "${global_rank}"
    printf 'local_rank=%s\n' "${local_rank}"
    printf 'local_device=%s\n' "${expected_local_rank}"
    # Legacy local_device is a logical slot, never a physical PROF device_N ID.
    printf 'ascend_visible_devices=%s\n' "${ASCEND_VISIBLE_DEVICES:-}"
    printf 'ascend_rt_visible_devices=%s\n' "${ASCEND_RT_VISIBLE_DEVICES:-}"
    printf 'hccl_test_use_devs=%s\n' "${HCCL_TEST_USE_DEVS:-}"
    printf 'npus_per_node=%s\n' "${npus_per_node}"
    printf 'hostname=%s\n' "${hostname_text}"
    printf 'node_key=%s\n' "${node_key}"
    printf 'boot_id=%s\n' "${boot_id}"
    printf 'pid=%s\n' "$$"
} >"${temporary}"
mv -f "${temporary}" "${manifest}"

exec "$@"
