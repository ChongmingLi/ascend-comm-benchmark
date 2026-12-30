#!/usr/bin/env python3
"""Parse HCCL/hccl_api_test CCU profiling data.

CCU custom operators are submitted as an AI Core + CCU fusion task.  This
front-end reuses the common CSV, benchmark-log, algorithm, aggregation, and
retry-facing interfaces from ``analyze_hccl_api_profiling.py``, but replaces
the AICPU-specific discovery and phase-boundary logic:

* raw ``PROF_*`` directories are exported with ``msprof --export=on``;
* custom/Fusion launch events define one collective invocation when exported;
* events in the exported CCU/ccu_mission layer define communication bounds.

For API samples, ``head`` is zero because there is no AICPU launcher phase,
``expand`` is Fusion launch to the first CCU instruction, ``communication`` is
the first-to-last CCU instruction span, and ``tail`` is the remaining Fusion
window.  When level-0 export omits the outer Fusion task, a fixed CCU task
batch is used as that invocation's envelope; its unavailable outer phases are
reported as zero.  No AICPU node or CONDITION boundary is reused for CCU
results.
"""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import time
from bisect import bisect_right
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Mapping, Sequence


SCRIPT_DIR = Path(__file__).resolve().parent
COMMON_ANALYZER_PATH = SCRIPT_DIR / "analyze_hccl_api_profiling.py"
COMMON_SPEC = importlib.util.spec_from_file_location(
    "hccl_api_profiling_common", COMMON_ANALYZER_PATH
)
if COMMON_SPEC is None or COMMON_SPEC.loader is None:
    raise RuntimeError(f"cannot load common analyzer: {COMMON_ANALYZER_PATH}")
common = importlib.util.module_from_spec(COMMON_SPEC)
sys.modules[COMMON_SPEC.name] = common
COMMON_SPEC.loader.exec_module(common)
_common_discover_algorithm_logs = common.discover_algorithm_logs
MARKER_PATH = SCRIPT_DIR / "ccu_probe_markers.py"
MARKER_SPEC = importlib.util.spec_from_file_location("ccu_probe_markers", MARKER_PATH)
assert MARKER_SPEC is not None and MARKER_SPEC.loader is not None
markers = importlib.util.module_from_spec(MARKER_SPEC)
MARKER_SPEC.loader.exec_module(markers)

API_PROBE_COLUMNS = markers.API_PROBE_COLUMNS
common.INLIER_SUMMARY_FIELDS = tuple(field for field, _ in API_PROBE_COLUMNS)
API_PROBE_COVERAGE_HEADERS = markers.API_PROBE_COVERAGE_HEADERS

DIAGNOSTIC_SPEC = importlib.util.spec_from_file_location(
    "ccu_probe_diagnostics", SCRIPT_DIR / "ccu_probe_diagnostics.py")
assert DIAGNOSTIC_SPEC is not None and DIAGNOSTIC_SPEC.loader is not None
probe_diagnostics = importlib.util.module_from_spec(DIAGNOSTIC_SPEC)
DIAGNOSTIC_SPEC.loader.exec_module(probe_diagnostics)

API_LAUNCH_MODE_MC2_CCU_DIRECT = "mc2_ccu_direct"
API_LAUNCH_MODES = (
    common.API_LAUNCH_MODE_ACLNN,
    API_LAUNCH_MODE_MC2_CCU_DIRECT,
)

# Exported traces use more than one spelling for a CCU task. In particular,

# `HcclLaunchCcuKernel` and `CcuTask` have no separator before `Ccu`.

# Restrict the suffix so an unrelated word such as `accumulate` is not

# treated as a communication instruction. The launcher filter below removes

# the outer HCCL event again.

CCU_TEXT_RE = re.compile(
    r"(?:CCU|Ccu|ccu)(?=[A-Z0-9_\-\s]|mission\b|task\b|kernel\b|$)"
)

# Device-side CCU launch task exported on the Ascend Hardware stream.
CCU_LAUNCH_RE = re.compile(r"^CCU_LAUNCH$", re.I)

# Device-side LoopGroup hardware communication instruction.
LOOPGROUP_RE = re.compile(r"^LoopGroup$", re.I)

FUSION_TEXT_RE = re.compile(r"fusion", re.I)

# Host-side AscendCL API wrapper events (`AscendCL@aclrt*`, `AscendCL@aclnn*`).

# These are recorded on the host clock and can span hundreds of milliseconds of

# host-side latency (API launch, workspace query, tiling).  They are not a

# device execution envelope, so they must never act as a collective launch

# window.  The device tasks themselves have no `AscendCL@` prefix.

HOST_API_EVENT_RE = re.compile(r"^AscendCL@")
CUSTOM_KERNEL_RE = re.compile(
    r"^(AllGather|AllReduce|ReduceScatter|AllToAllVWrite|AllToAllV|AllToAll)"
    r"CustomV\d+.*$",
    re.I,
)

# Some CANN releases export the outer fusion task with a generic event name

# and put the custom-op name in `args` instead.  Match both the canonical

# CamelCase spelling and the separator variants used by profiler metadata.

CUSTOM_KERNEL_TEXT_RE = re.compile(
    r"(?:all[_\s-]?gather|all[_\s-]?reduce|reduce[_\s-]?scatter|"
    r"all[_\s-]?to[_\s-]?all[_\s-]?v?[_\s-]*write|"
    r"all[_\s-]?to[_\s-]?all[_\s-]?v?)"
    r"[_\s-]*custom[_\s-]*v?\d+",
    re.I,
)
CUSTOM_KERNEL_SCAN_RE = re.compile(
    rb'"name"\s*:\s*"'
    rb"(AllGather|AllReduce|ReduceScatter|AllToAllVWrite|AllToAllV|AllToAll)"
    rb'CustomV\d+[^"]*"',
    re.I,
)
MC2_CCU_CLIENT_RE = re.compile(
    r"^mc2_(?:all_gather|all_reduce|reduce_scatter|all_to_all_v|all_to_all)_client$",
    re.I,
)
MC2_CCU_CLIENT_BYTES_RE = re.compile(
    rb"mc2_(?:all_gather|all_reduce|reduce_scatter|all_to_all_v|all_to_all)_client",
    re.I,
)

# CCU does not emit AICPU's `[MC2_ALG_INFO]` record. Its selected executor

# is instead available in the HCCL process log. The KFC record is preferred

# because it carries the byte count.  `AutoSelectorBase` is the CCU

# equivalent of AICPU's final `[MC2_ALG_INFO]` decision: it is emitted after

# the scheduler has selected the concrete executor, rather than merely saying

# that the CCU_SCHED execution mode was chosen.

CCU_KFC_ALGORITHM_LOG_RE = re.compile(
    r"\[KFC\]\[(?P<operator>"
    r"AllGather|AllReduce|ReduceScatter|AllToAllV|AllToAll"
    r")\]\[Select\]\s+algorithm\s*\[(?P<algorithm>"
    r"(?:Ccu|Ins|Aiv)[A-Za-z0-9_]+)\]"
    r"(?:,\s*dataSize\s*\[(?P<data_size>\d+)\])?",
    re.I,
)
# devkit records the selected executor after external-name resolution. The
# engine context tag contains the requested config and cannot replace this.
CCU_TILING_ALGORITHM_LOG_RE = re.compile(
    r"\[CcuSelectAlg\]\s+ccTiling\[\d+\]:\s*opType\[(?P<op_type>\d+)\],\s*"
    r"algName\[(?P<algorithm>[^\]]+)\],\s*algorithmType\[\d+\]",
    re.I,
)
CCU_BASE_SELECTOR_ALGORITHM_LOG_RE = re.compile(
    r"\[asc\]\[AlgoSelect\]\[AutoSelectorBase::Select\]\s+"
    r"CCU_(?:MS|SCHED)\s+matched,\s*opType\[(?P<op_type>\d+)\],\s*"
    r"algName\[(?P<algorithm>(?:Ccu|Ins|Aiv)[A-Za-z0-9_]+)\]",
    re.I,
)
CCU_SELECTOR_ALGORITHM_LOG_RE = re.compile(
    r"\[(?P<selector>[A-Za-z0-9_]+(?:Auto)?Selector)\]"
    # Skip optional bracketed segments such as the __func__ tag
    # (e.g. [SelectCcuScheduleAlgo]) so their own "select" text does
    # not trigger the match keyword prematurely; \s* before the keyword
    # keeps the \b boundary on the keyword itself.
    r"(?:\[[^\]]*\])*?"
    r"\s*(?:\bAlgo\s+match|\bselect(?:ed)?\b|\balgorithm)"
    r"\s*(?:is|=|:)?\s*\[?(?P<algorithm>"
    r"(?:Ccu|Ins|Aiv)[A-Za-z0-9_]+)\]?",
    re.I,
)
CCU_GRAPH_MODE_ALGORITHM_LOG_RE = re.compile(
    r"\[HcclSelectAlgGraphMode\]\s+Success\."
    r".*?\balgName\s*(?:=|\[)\s*(?P<algorithm>"
    r"(?:Ccu|Ins|Aiv)[A-Za-z0-9_]+)",
    re.I,
)
CCU_RESOURCE_LOG_RE = re.compile(
    r"\[HcclGetAlgRes\]\s+engine\[(?P<engine>[^\]]+)\],\s+"
    r"algTag\[(?P<tag>[^\]]+)\]",
    re.I,
)
CCU_ALGORITHM_TAG_RE = re.compile(
    r"^(?P<operator>"
    r"AllGather|AllReduce|ReduceScatter|AllToAllV|AllToAll"
    r")_(?P<context>.*)_(?P<algorithm>(?:Ccu|Ins|Aiv)[A-Za-z0-9_]+)_"
    r"(?:device|host)$",
    re.I,
)

# CCU embeds the selected executor in `HcclEngineCtxCreate` ctxTag lines
# instead of AICPU's `[MC2_ALG_INFO]`.  Each collective produces multiple
# such lines (workspace, scratch, comParam, …) sharing one algorithm name.
# Temporary workaround: once AllocComResourceByTilingCcu in hccl_mc2.cc
# adds the `[MC2_ALG_INFO]` log (matching the AICPU path), this regex and
# the engine-ctx inference branch should be retired in favour of the common
# `[MC2_ALG_INFO]` parser.  The ctxTag format is
# ``groupName_opType_algConfig_commEngine`` (see BuildTagsAndValidate in
# hccl_mc2.cc), so the algorithm name is the segment between the last two
# underscores of the base tag; the regex below anchors on the algorithm
# prefix (Ccu*/Ins*/Aiv*) plus the collective name to extract it reliably.

CCU_ENGINE_CTX_ALGORITHM_LOG_RE = re.compile(
    r"HcclEngineCtxCreate\s+success.*?"
    r"ctxTag\[[^\]]*?"
    # KFC/scheduler executors insert their execution-family name between
    # ``Ccu`` and the collective, for example
    # ``CcuKfcAllGatherMesh1DMem2Mem``.
    r"(?P<algorithm>(?:Ccu(?:Kfc|Sched|Half)?|Ins|Aiv)"
    r"(?:AllGather|AllReduce|ReduceScatter|AllToAllV|All2AllV|AllToAll)"
    r"[A-Za-z0-9]*)",
    re.I,
)
OPERATOR_TEXT_PATTERNS = (
    (re.compile(r"all[_ ]?to[_ ]?all[_ ]?v[_ ]?write", re.I), "AllToAllVWrite"),
    (re.compile(r"all[_ ]?to[_ ]?all[_ ]?v", re.I), "AllToAllV"),
    (re.compile(r"reduce[_ ]?scatter", re.I), "ReduceScatter"),
    (re.compile(r"all[_ ]?gather", re.I), "AllGather"),
    (re.compile(r"all[_ ]?reduce", re.I), "AllReduce"),
    (re.compile(r"all[_ ]?to[_ ]?all", re.I), "AllToAll"),
)

# `HcclCMDType` values printed by AutoSelectorBase.  Keeping this mapping

# local makes the final CCU selector record subject to the same operator

# filtering as AICPU's `opType[AllGather](6)` log field.  In particular it

# prevents a helper `CcuKfcServer` selection from being reported as the

# collective's algorithm.

CCU_OP_TYPE_TO_OPERATOR = {
    2: "AllReduce",
    6: "AllGather",
    7: "ReduceScatter",
    8: "AllToAllV",
    10: "AllToAll",
    20: "AllToAllVWrite",
}

# API benchmark print result parsing.  The test binary prints a table with

# seven pipe-separated columns; the benchmark runner writes these to

# `prof_api.txt`.  These regexes extract (operator, dtype, data_size) →

# (mean_time_us, alg_bandwidth_gbps) so that the printed, ACL-Event-based

# bandwidth can override the profiling-derived value in summary.csv.

API_PRINT_HEADER_RE = re.compile(
    r"=+\s*API\s+(?P<dtype>[A-Za-z0-9_]+)\s*=+",
    re.IGNORECASE,
)
API_PRINT_DIRECT_HEADER_RE = re.compile(
    r"=+\s*mc2_ccu_direct\s+\S+\s+(?P<dtype>[A-Za-z0-9_]+)\s+range=",
    re.IGNORECASE,
)
API_PRINT_OPERATOR_RE = re.compile(
    r"=+\s*(?P<operator>"
    r"AllGather|AllReduce|ReduceScatter|AllToAllVWrite|AllToAllV|AllToAll"
    r")\s*=+",
    re.IGNORECASE,
)
API_PRINT_DIRECT_OPERATOR_RE = re.compile(
    r"mc2_ccu_direct_bench\s+\((?P<operator>"
    r"AllGather|AllReduce|ReduceScatter|AllToAllV|AllToAll"
    r"),\s*direct launch\)",
    re.IGNORECASE,
)
API_PRINT_RESULT_RE = re.compile(
    r"^\s*(?P<size>\d+)\s*\|\s*"
    r"(?P<mean_time>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<p50>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<p95>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<spread>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<bandwidth>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<result>[A-Za-z]+)\s*$"
)

# Extended printed row for kernels that report the measured ``hccl.Wait``
# duration (new API communication time): the ``mean_time`` column carries the
# Wait-based value and ``api_framework_time`` is the original ACL-Event time
# minus that Wait-based time.
API_PRINT_FRAMEWORK_RESULT_RE = re.compile(
    r"^\s*(?P<size>\d+)\s*\|\s*"
    r"(?P<mean_time>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<p50>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<p95>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<spread>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<framework>[-+]?[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<bandwidth>[0-9]+(?:\.[0-9]+)?)\s*\|\s*"
    r"(?P<result>[A-Za-z]+)\s*$"
)


@dataclass(frozen=True)
class CcuAlgorithmLogRecord:
    """A selected CCU executor recovered from a single PLOG line."""
    process_id: int
    timestamp: Decimal | None
    line_number: int
    operator: str | None
    algorithm: str
    data_size: int | None
    source: str
    log_path: Path


def has_custom_kernel_text(text: str) -> bool:
    """Return whether profiler text identifies one of this suite's custom ops."""
    return CUSTOM_KERNEL_TEXT_RE.search(text) is not None


def has_mc2_ccu_client_text(text: str) -> bool:
    """Identify the direct benchmark's AIV client kernel."""
    return MC2_CCU_CLIENT_RE.search(text) is not None


def read_case_metadata(json_path: Path) -> dict[str, str]:
    """Return the closest benchmark case marker associated with a profile.
    The benchmark runner writes the operator and dtype before launching MPI.
    CCU exported timelines do not consistently retain the AICPU-only metadata
    that the common analyzer uses, so this marker is a reliable, local
    fallback for collections made by `run_benchmark_ccu.sh`.
    """
    try:
        profile_root = common.find_profile_root(json_path)
    except common.AnalysisError:
        return {}
    current = profile_root.parent
    while True:
        marker = current / common.BENCHMARK_CASE_STATUS_FILENAME
        if marker.is_file():
            try:
                values: dict[str, str] = {}
                for line in marker.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines():
                    key, separator, value = line.partition("=")
                    if separator:
                        values[key.strip()] = value.strip()
                return values
            except OSError:
                return {}
        if current == current.parent:
            return {}
        current = current.parent


def case_operator_and_path(
    json_path: Path,
) -> tuple[str, str] | None:
    metadata = read_case_metadata(json_path)
    path_type = metadata.get("path_type", "").lower()
    operator = common.canonical_operator(metadata.get("operator", ""))
    if path_type not in {"api", "hccl"} or operator is None:
        return None
    return path_type, operator


def case_dtype(json_path: Path) -> str | None:
    return common.normalize_dtype(read_case_metadata(json_path).get("dtype", ""))


def operator_from_text(text: str) -> str | None:
    for pattern, operator in OPERATOR_TEXT_PATTERNS:
        if pattern.search(text):
            return operator
    return None


def operator_from_mc2_ccu_client(text: str) -> str | None:
    match = MC2_CCU_CLIENT_RE.search(text)
    if match is None:
        return None
    return common.canonical_operator(
        match.group(0).removeprefix("mc2_").removesuffix("_client")
    )


def operator_from_selector(selector: str) -> str | None:
    """Translate an `*AutoSelector` name to the common operator spelling."""
    stem = re.sub(r"(?:Auto)?Selector$", "", selector, flags=re.I)
    return common.canonical_operator(stem)


def ccu_algorithm_record_from_log_line(
    process_id: int,
    line_number: int,
    line: str,
    log_path: Path,
) -> CcuAlgorithmLogRecord | None:
    """Extract one authoritative CCU executor record from a PLOG line."""
    timestamp = common.parse_run_log_timestamp(line)
    tiling_match = CCU_TILING_ALGORITHM_LOG_RE.search(line)
    if tiling_match is not None:
        operator = CCU_OP_TYPE_TO_OPERATOR.get(int(tiling_match.group("op_type")))
        if operator is not None:
            return CcuAlgorithmLogRecord(
                process_id=process_id, timestamp=timestamp, line_number=line_number,
                operator=operator, algorithm=tiling_match.group("algorithm"),
                data_size=None, source="mc2-tiling", log_path=log_path,
            )
    kfc_match = CCU_KFC_ALGORITHM_LOG_RE.search(line)
    if kfc_match is not None:
        operator = common.canonical_operator(kfc_match.group("operator"))
        if operator is not None:
            data_size_text = kfc_match.group("data_size")
            return CcuAlgorithmLogRecord(
                process_id=process_id,
                timestamp=timestamp,
                line_number=line_number,
                operator=operator,
                algorithm=kfc_match.group("algorithm"),
                data_size=int(data_size_text) if data_size_text else None,
                source="kfc",
                log_path=log_path,
            )
    base_selector_match = CCU_BASE_SELECTOR_ALGORITHM_LOG_RE.search(line)
    if base_selector_match is not None:
        operator = CCU_OP_TYPE_TO_OPERATOR.get(
            int(base_selector_match.group("op_type"))
        )
        if operator is not None:
            return CcuAlgorithmLogRecord(
                process_id=process_id,
                timestamp=timestamp,
                line_number=line_number,
                operator=operator,
                algorithm=base_selector_match.group("algorithm"),
                data_size=None,
                source="base-selector",
                log_path=log_path,
            )
    graph_mode_match = CCU_GRAPH_MODE_ALGORITHM_LOG_RE.search(line)
    if graph_mode_match is not None:
        return CcuAlgorithmLogRecord(
            process_id=process_id,
            timestamp=timestamp,
            line_number=line_number,
            operator=None,
            algorithm=graph_mode_match.group("algorithm"),
            data_size=None,
            source="graph-mode",
            log_path=log_path,
        )
    resource_match = CCU_RESOURCE_LOG_RE.search(line)
    if (
        resource_match is not None
        and "ccu" in resource_match.group("engine").lower()
    ):
        tag_match = CCU_ALGORITHM_TAG_RE.fullmatch(resource_match.group("tag"))
        if tag_match is not None:
            operator = common.canonical_operator(tag_match.group("operator"))
            if operator is not None:
                return CcuAlgorithmLogRecord(
                    process_id=process_id,
                    timestamp=timestamp,
                    line_number=line_number,
                    operator=operator,
                    algorithm=tag_match.group("algorithm"),
                    data_size=None,
                    source="resource",
                    log_path=log_path,
                )
    selector_match = CCU_SELECTOR_ALGORITHM_LOG_RE.search(line)
    if selector_match is not None:
        operator = operator_from_selector(selector_match.group("selector"))
        if operator is not None:
            return CcuAlgorithmLogRecord(
                process_id=process_id,
                timestamp=timestamp,
                line_number=line_number,
                operator=operator,
                algorithm=selector_match.group("algorithm"),
                data_size=None,
                source="selector",
                log_path=log_path,
            )
    engine_ctx_match = CCU_ENGINE_CTX_ALGORITHM_LOG_RE.search(line)
    if engine_ctx_match is not None:
        algorithm = engine_ctx_match.group("algorithm")
        operator = None
        for op in (
            "AllGather",
            "AllReduce",
            "ReduceScatter",
            "AllToAllVWrite",
            "AllToAllV",
            "AllToAll",
        ):
            if op in algorithm:
                operator = op
                break
        return CcuAlgorithmLogRecord(
            process_id=process_id,
            timestamp=timestamp,
            line_number=line_number,
            operator=operator,
            algorithm=algorithm,
            data_size=None,
            source="engine-ctx",
            log_path=log_path,
        )
    return None


def discover_ccu_algorithm_logs(root: Path) -> Any:
    """Extend the common PLOG catalog with CCU selected-executor records.

    Records are keyed by ``(execution_scope, node_key, process_id)`` exactly
    like the common AICPU catalog: multi-node collections can place ranks
    from different nodes in the same PID range, and a flat PID key would mix
    their selector logs. Single-node layouts resolve to ``("", "", pid)``
    on both the catalog and the profile side, so the same keying covers
    them.
    """
    catalog = _common_discover_algorithm_logs(root)
    ccu_by_pid: dict[Any, list[CcuAlgorithmLogRecord]] = {}
    for log_path in sorted(root.rglob("plog-*.log")):
        status = common.benchmark_case_status(log_path, root)
        if status is not None and status != "PASS":
            continue
        pid_match = common.PLOG_PID_RE.fullmatch(log_path.name)
        if pid_match is None:
            continue
        process_id = int(pid_match.group(1))
        node_key = common.node_scope_from_path(log_path, root)
        execution_scope = common.execution_scope_from_path(log_path, root)
        record_key = (execution_scope, node_key, process_id)
        try:
            with log_path.open(
                "r", encoding="utf-8", errors="replace"
            ) as handle:
                for line_number, line in enumerate(handle, 1):
                    record = ccu_algorithm_record_from_log_line(
                        process_id, line_number, line, log_path
                    )
                    if record is not None:
                        ccu_by_pid.setdefault(record_key, []).append(record)
        except OSError as exc:
            common.log_message(
                "WARNING",
                f"failed to read CCU algorithm log {log_path}: {exc}",
            )
    for records in ccu_by_pid.values():
        records.sort(
            key=lambda record: (
                record.timestamp is None,
                record.timestamp if record.timestamp is not None else Decimal(0),
                record.line_number,
                str(record.log_path),
            )
        )
    common.print_progress(
        "CCU selected-executor log scan: "
        f"records={sum(len(records) for records in ccu_by_pid.values())}, "
        f"processes={len(ccu_by_pid)}"
    )
    # `AlgorithmLogCatalog` deliberately remains the common type so the
    # shared profile classifier can still consume any AICPU-compatible data.
    catalog.ccu_by_pid = ccu_by_pid
    return catalog


def profile_roots(root: Path) -> list[Path]:
    roots = [root] if root.name.startswith("PROF_") else []
    roots.extend(path for path in root.rglob("PROF_*") if path.is_dir())
    return sorted(set(roots))


def has_exported_timeline(profile_root: Path) -> bool:
    return any(
        profile_root.glob("mindstudio_profiler_output/msprof_*.json")
    ) or any(
        profile_root.glob(
            "device_*/mindstudio_profiler_output/msprof_*.json"
        )
    )


def resolve_msprof() -> str | None:
    configured = os.environ.get("MSPROF_BIN", "").strip()
    if configured:
        path = Path(configured).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path.resolve())
        raise common.AnalysisError(
            f"MSPROF_BIN is not an executable file: {configured}"
        )
    discovered = shutil.which("msprof")
    if discovered:
        return discovered
    ascend_home = os.environ.get("ASCEND_HOME_PATH", "").strip()
    if ascend_home:
        candidate = Path(ascend_home) / "tools" / "profiler" / "bin" / "msprof"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def export_ccu_profiles(root: Path) -> None:
    # Keep the existing export contract and case-status checks. Each worker
    # owns one distinct physical PROF directory; merge receipts in source order.
    profiles = list({path.resolve(): path for path in profile_roots(root)}.values())
    receipt = dict(export_workers=8, profiles=[])
    started = time.monotonic()
    pending = [path for path in profiles if not has_exported_timeline(path)]
    msprof = resolve_msprof() if pending else None
    if pending and os.environ.get("HCCL_CCU_SKIP_MSPROF_EXPORT") == "1":
        raise common.AnalysisError(
            "CCU profiles require exported msprof_*.json data, but HCCL_CCU_SKIP_MSPROF_EXPORT=1 was set"
        )
    if pending and msprof is None:
        raise common.AnalysisError(
            "CCU profiling export requires msprof; add it to PATH or set MSPROF_BIN to the CANN profiler executable"
        )

    def export_one(profile_root):
        item = dict(profile=str(profile_root))
        tick = time.monotonic()
        try:
            status = common.benchmark_case_status(profile_root, root)
            if status is not None and status != "PASS":
                item.update(status="skipped", case_status=status)
                return item
            if has_exported_timeline(profile_root):
                item.update(status="reused", reused_export=True)
                return item
            completed = subprocess.run(
                [msprof, "--export=on", f"--output={profile_root}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
                timeout=300,
            )
            item.update(
                returncode=completed.returncode, output=completed.stdout[-16384:]
            )
            if completed.returncode != 0:
                raise common.AnalysisError(
                    f"msprof export failed for {profile_root} with status {completed.returncode}: {completed.stdout.strip()}"
                )
            if not has_exported_timeline(profile_root):
                raise common.AnalysisError(
                    f"msprof export produced no msprof_*.json under {profile_root}"
                )
            item.update(status="PASS")
            return item
        except Exception as exc:
            item.update(status="FAIL", error=str(exc))
            return item
        finally:
            item["export_seconds"] = time.monotonic() - tick

    with ThreadPoolExecutor(max_workers=min(8, len(profiles)) or 1) as workers:
        for path, item in zip(profiles, workers.map(export_one, profiles)):
            receipt["profiles"].append(item)
            common.print_progress(f"CCU export {item['status']}: {path}")
    receipt["elapsed_seconds"] = time.monotonic() - started
    (root / "ccu_export_timings.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    failures = [
        item["error"] for item in receipt["profiles"] if item["status"] == "FAIL"
    ]
    if failures:
        raise common.AnalysisError("; ".join(failures))


def raw_text(raw: Mapping[str, Any]) -> str:
    parts = [str(raw.get("name", "")), str(raw.get("cat", ""))]
    args = raw.get("args")
    if isinstance(args, Mapping):
        parts.extend(str(value) for value in args.values())
    return " ".join(parts)
_common_should_retain = common.should_retain_complete_event


def should_retain_ccu_event(raw: Mapping[str, Any]) -> bool:
    text = raw_text(raw)
    name = str(raw.get("name", ""))
    args = raw.get("args")
    return bool(
        _common_should_retain(raw)
        or CUSTOM_KERNEL_RE.fullmatch(name)
        or MC2_CCU_CLIENT_RE.fullmatch(name)
        or has_custom_kernel_text(text)
        or has_mc2_ccu_client_text(text)
        or CCU_TEXT_RE.search(text)
        or FUSION_TEXT_RE.search(text)
        or LOOPGROUP_RE.fullmatch(name)
        or (name == "Wait" and isinstance(args, Mapping) and "Notify Instruction ID" in args)
    )
_common_inspect_identity = common.inspect_profile_identity
_common_resolve_profile_dtype = common.resolve_profile_dtype


def validate_case_identity(
    json_path: Path,
    path_type: str,
    operator: str,
) -> None:
    """Reject a stale/misplaced profile instead of trusting its directory."""
    case_identity = case_operator_and_path(json_path)
    if case_identity is None:
        return
    case_path_type, case_operator = case_identity
    if (case_path_type, case_operator) != (path_type, operator):
        raise common.AnalysisError(
            "CCU profile identity conflicts with benchmark case metadata: "
            f"profile={path_type}/{operator}, "
            f"case={case_path_type}/{case_operator}, path={json_path}"
        )


def resolve_ccu_profile_dtype(
    requested_dtype: str | None,
    path_type: str,
    trace_dtypes: set[str],
    api_log_dtypes: set[str],
    json_path: Path,
) -> str:
    """Use runner metadata when a CCU trace omits AICPU dtype records."""
    marker_dtype = case_dtype(json_path)
    if marker_dtype is not None:
        if requested_dtype is not None and requested_dtype != marker_dtype:
            raise common.AnalysisError(
                f"-d {requested_dtype} conflicts with benchmark case dtype "
                f"{marker_dtype} for {json_path}"
            )
        if api_log_dtypes and api_log_dtypes != {marker_dtype}:
            raise common.AnalysisError(
                f"[MC2_ALG_INFO] source data types {sorted(api_log_dtypes)} "
                f"conflict with benchmark case dtype {marker_dtype} for "
                f"{json_path}"
            )
        if trace_dtypes and trace_dtypes != {marker_dtype}:
            raise common.AnalysisError(
                f"profiling data types {sorted(trace_dtypes)} conflict with "
                f"benchmark case dtype {marker_dtype} for {json_path}"
            )
        return marker_dtype
    return _common_resolve_profile_dtype(
        requested_dtype,
        path_type,
        trace_dtypes,
        api_log_dtypes,
        json_path,
    )


def inspect_ccu_profile_identity(
    json_path: Path,
) -> tuple[str, str, set[str]]:
    try:
        path_type, operator, trace_dtypes = _common_inspect_identity(json_path)
    except common.AnalysisError as original_error:
        api_operators: set[str | None] = set()
        has_ccu_text = False
        overlap_bytes = b""
        with json_path.open("rb") as handle:
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                searchable = overlap_bytes + chunk
                for match in CUSTOM_KERNEL_SCAN_RE.finditer(searchable):
                    api_operators.add(
                        common.canonical_operator(match.group(1).decode("ascii"))
                    )
                direct_names = {
                    match.decode("ascii")
                    for match in MC2_CCU_CLIENT_BYTES_RE.findall(searchable)
                }
                for name in direct_names:
                    api_operators.add(operator_from_mc2_ccu_client(name))
                has_ccu_text = has_ccu_text or b"ccu" in searchable.lower()
                overlap_bytes = searchable[-common.PROFILE_SCAN_OVERLAP_BYTES :]
        api_operators.discard(None)
        if len(api_operators) == 1:
            operator = next(iter(api_operators))
            validate_case_identity(json_path, "api", operator)
            return "api", operator, set()
        if len(api_operators) > 1:
            raise common.AnalysisError(
                f"multiple CCU API operators found in {json_path}: "
                f"{sorted(api_operators)}"
            ) from original_error
        case_identity = case_operator_and_path(json_path)
        if case_identity is not None and has_ccu_text:
            return case_identity[0], case_identity[1], set()
        profile_root = common.find_profile_root(json_path)
        _process_id, process_name = common.raw_profile_process_info(profile_root)
        operator = common.operator_from_process_name(process_name)
        if operator is None:
            raise original_error
        if not has_ccu_text:
            raise original_error
        validate_case_identity(json_path, "hccl", operator)
        return "hccl", operator, set()
    validate_case_identity(json_path, path_type, operator)
    return path_type, operator, trace_dtypes


def event_text(event: Any) -> str:
    parts = [event.name, common.event_task_type(event)]
    parts.extend(str(value) for value in event.args.values())
    return " ".join(parts)


def is_api_launcher(trace: Any, event: Any, operator: str) -> bool:
    """Identify the device-side custom or direct client kernel."""
    if HOST_API_EVENT_RE.match(event.name):
        return False
    return bool(
        CUSTOM_KERNEL_RE.fullmatch(event.name)
        or MC2_CCU_CLIENT_RE.fullmatch(event.name)
    )


def is_hccl_launcher(trace: Any, event: Any, operator: str) -> bool:
    """Identify the device-side CCU_LAUNCH task as the launch window."""
    if HOST_API_EVENT_RE.match(event.name):
        return False
    return bool(CCU_LAUNCH_RE.fullmatch(event.name))


def overlap(left: Any, right: Any) -> Decimal:
    return max(Decimal(0), min(left.end, right.end) - max(left.start, right.start))


def deduplicate_launchers(candidates: Sequence[Any]) -> list[Any]:
    """Keep the widest event when Fusion and its AI Core child overlap."""
    retained: list[Any] = []
    for candidate in sorted(
        candidates,
        key=lambda event: (-event.duration, event.start, event.end),
    ):
        if any(
            overlap(candidate, existing) >= min(candidate.duration, existing.duration)
            * Decimal("0.9")
            for existing in retained
        ):
            continue
        retained.append(candidate)
    return sorted(retained, key=lambda event: (event.start, event.end))


def loopgroup_events_in_launcher(
    trace: Any, launcher: Any
) -> list[Any]:
    """Return device-side LoopGroup hardware events inside a launcher window."""
    return sorted(
        (
            event
            for event in common.events_in_window(
                trace, launcher.start, launcher.end
            )
            if event.end <= launcher.end
            and LOOPGROUP_RE.fullmatch(event.name)
        ),
        key=lambda event: (event.start, event.end),
    )


class _ProbeWindowIndex:
    """Find one containing execution, retaining ambiguity for overlapping windows."""

    def __init__(self, windows: Sequence[Any]):
        self.windows = sorted(enumerate(windows), key=lambda item: (item[1].start, item[1].end))
        self.starts = [window.start for _, window in self.windows]
        self.max_ends: list[Decimal] = []
        for _, window in self.windows:
            self.max_ends.append(max(self.max_ends[-1], window.end) if self.max_ends else window.end)

    def containing(self, start: Decimal, end: Decimal) -> tuple[int, Any] | None:
        if end < start:
            return None
        index = bisect_right(self.starts, start) - 1
        match = None
        while index >= 0 and self.max_ends[index] >= end:
            candidate = self.windows[index]
            if candidate[1].end >= end:
                if match is not None:
                    return None
                match = candidate
            index -= 1
        return match


PROBE_AGGREGATION_RULE = "per_stage_interval_union_of_complete_missions"


def _merge_probe_intervals(intervals):
    """Count overlapping/adjacent intervals once; gaps contribute no time."""
    merged = []
    for start, end in sorted(intervals):
        if end < start:
            raise ValueError("probe interval ends before it starts")
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _probe_mission_audit(intervals, owner_lane, owners_by_identity):
    identity, owner_index, lane = owner_lane
    owner = owners_by_identity[identity][owner_index]
    return dict(
        zip(
            ("pid", "tid", "stream_id", "task_id", "die_id", "mission_id"),
            map(str, lane),
        ),
        owner_start_us=float(owner.start),
        owner_end_us=float(owner.end),
        stage_sum_us=float(sum(end - start for start, end in intervals.values())),
        stages={
            field: dict(
                start_us=float(start), end_us=float(end), duration_us=float(end - start)
            )
            for field, (start, end) in intervals.items()
        },
        missing_stages=[
            field for field, _ in API_PROBE_COLUMNS if field not in intervals
        ],
    )


def _probe_window_audit(options, complete, merged_by_stage, owners_by_identity):
    """Keep the old selection as a diagnostic comparison, never as the output."""
    legacy = max(
        complete,
        key=lambda candidate: sum(end - start for start, end in candidate[0].values()),
        default=None,
    )
    stages = {}
    warnings = []
    for field, merged in merged_by_stage.items():
        union = sum(end - start for start, end in merged)
        span = merged[-1][1] - merged[0][0]
        maximum = max(
            intervals[field][1] - intervals[field][0] for intervals, _ in complete
        )
        old_start, old_end = legacy[0][field]
        old_duration = old_end - old_start
        stages[field] = dict(
            merged_intervals_us=[[float(start), float(end)] for start, end in merged],
            union_us=float(union),
            span_us=float(span),
            gap_us=float(span - union),
            max_mission_us=float(maximum),
            legacy_selected_us=float(old_duration),
            union_to_max_ratio=float(union / maximum) if maximum > 0 else None,
            span_to_max_ratio=float(span / maximum) if maximum > 0 else None,
            union_to_legacy_selected_ratio=float(union / old_duration)
            if old_duration > 0
            else None,
        )
        if field == "api_algorithm_us":
            for kind, numerator, denominator in (
                ("algorithm_union_exceeds_single_mission", union, maximum),
                ("algorithm_span_exceeds_single_mission", span, maximum),
                (
                    "legacy_selection_underestimates_algorithm_union",
                    union,
                    old_duration,
                ),
            ):
                if numerator > denominator * Decimal("1.05"):
                    warnings.append(
                        dict(
                            kind=kind,
                            numerator_us=float(numerator),
                            denominator_us=float(denominator),
                        )
                    )
    missions = [
        _probe_mission_audit(intervals, lane, owners_by_identity)
        for intervals, lane in options
    ]
    missions.sort(
        key=lambda value: tuple(
            value[key]
            for key in (
                "pid",
                "tid",
                "stream_id",
                "task_id",
                "die_id",
                "mission_id",
                "owner_start_us",
            )
        )
    )
    incomplete = sum(bool(value["missing_stages"]) for value in missions)
    if incomplete:
        warnings.append(
            dict(kind="incomplete_probe_missions_excluded", mission_count=incomplete)
        )
    return dict(
        rule=PROBE_AGGREGATION_RULE,
        complete_mission_count=len(complete),
        excluded_incomplete_mission_count=incomplete,
        missions=missions,
        stages=stages,
        warnings=warnings,
        legacy_selected_mission=_probe_mission_audit(*legacy, owners_by_identity)
        if legacy
        else None,
    )


def probe_times_by_launcher(
    trace: Any,
    launchers: Sequence[Any],
    *,
    selected_missions: dict[int, dict[str, Any]] | None = None,
    window_aggregations: dict[int, dict[str, Any]] | None = None,
) -> dict[int, dict[str, Decimal]]:
    """Union each stage after pairing one complete set on each contributing lane.

    A complete mission is still required; complementary partial missions cannot
    make a complete sample. The legacy selected_missions output identifies a
    contributor only when exactly one complete mission supplies the window.
    """
    if selected_missions is not None:
        selected_missions.clear()
    if window_aggregations is not None:
        window_aggregations.clear()
    windows = _ProbeWindowIndex(launchers)
    owners_by_identity: dict[tuple[str, str], list[Any]] = {}
    for event in trace.events:
        if CCU_LAUNCH_RE.fullmatch(event.name):
            for identity in launch_task_ids([event]):
                owners_by_identity.setdefault(identity, []).append(event)
    owners = {
        identity: _ProbeWindowIndex(events)
        for identity, events in owners_by_identity.items()
    }
    waits_by_lane: dict[tuple[Any, ...], list[tuple[int, Decimal, Decimal]]] = {}
    for event in trace.events:
        if event.name != "Wait":
            continue
        args = event.args
        instruction = args.get("Notify Instruction ID")
        stream = args.get("Physic Stream Id", args.get("Stream Id"))
        task = args.get("Task Id")
        if (
            not str(instruction).isdecimal()
            or stream is None
            or task is None
            or str(args.get("Mask", 2)) != "2"
        ):
            continue
        identity = (str(stream), str(task))
        owner_index = owners.get(identity)
        owner = owner_index.containing(event.start, event.end) if owner_index else None
        if owner is None:
            continue
        lane = (
            event.pid,
            event.tid,
            stream,
            task,
            args.get("Die Id"),
            args.get("Mission Id"),
        )
        # First isolate physical CCU executions: a cached task can reuse all IDs.
        waits_by_lane.setdefault((identity, owner[0], lane), []).append(
            (int(instruction), event.start, event.end)
        )

    matches: dict[int, dict[str, Decimal]] = {}
    candidates: dict[
        int, list[tuple[dict[str, tuple[Decimal, Decimal]], tuple[Any, ...]]]
    ] = {}
    for owner_lane, waits in waits_by_lane.items():
        groups: dict[int, list[tuple[Decimal, Decimal]]] = {}
        scoped: dict[int, dict[int, list[tuple[Decimal, Decimal]]]] = {}
        for kind, start, end in markers.find_probes(waits):
            groups.setdefault(kind, []).append((start, end))
            execution = windows.containing(start, end)
            if execution is not None:
                scoped.setdefault(execution[0], {}).setdefault(kind, []).append(
                    (start, end)
                )
        if len(groups.get(0, [])) == len(groups.get(1, [])) == 1:
            begin, finish = groups[0][0], groups[1][0]
            execution = windows.containing(begin[0], finish[1])
            if execution is not None:
                # A physical task with one algorithm turn owns its head/tail even
                # if initialization/finalization extends beyond the client window.
                scoped = {execution[0]: groups}
        # A persistent CCU task may serve multiple API calls. Uniqueness then
        # applies within each client execution, never across the whole trace.
        for index, groups in scoped.items():
            intervals = {}
            if len(groups.get(0, [])) != 1 or len(groups.get(1, [])) != 1:
                candidates.setdefault(index, []).append((intervals, owner_lane))
                continue
            begin, finish = groups[0][0], groups[1][0]
            if not begin[0] <= begin[1] <= finish[0] <= finish[1]:
                candidates.setdefault(index, []).append((intervals, owner_lane))
                continue
            intervals["api_algorithm_us"] = (begin[1], finish[0])
            # Finalize also loads parameters. Use the preceding load from this turn.
            load = [mark for mark in groups.get(4, []) if mark[1] <= begin[0]]
            if load:
                intervals["api_kfc_load_us"] = (load[-1][1], begin[0])
            head_start, head_end = groups.get(2, []), groups.get(3, [])
            if (
                len(head_start) == len(head_end) == 1
                and head_start[0][1] <= head_end[0][0] <= begin[0]
            ):
                intervals["api_kfc_head_us"] = (head_start[0][1], head_end[0][0])
            signal, tail = groups.get(5, []), groups.get(6, [])
            if len(signal) == 1 and finish[1] <= signal[0][0]:
                intervals["api_kfc_signal_us"] = (finish[1], signal[0][0])
                if len(tail) == 1 and signal[0][1] <= tail[0][0]:
                    intervals["api_kfc_tail_us"] = (signal[0][1], tail[0][0])
            # Keep all stages on their original mission, including incomplete
            # candidates. Missing stages must never be supplied by another lane.
            candidates.setdefault(index, []).append((intervals, owner_lane))
    for index, options in candidates.items():
        complete = [
            candidate
            for candidate in options
            if all(field in candidate[0] for field, _ in API_PROBE_COLUMNS)
        ]
        merged = (
            {
                field: _merge_probe_intervals(
                    intervals[field] for intervals, _ in complete
                )
                for field, _ in API_PROBE_COLUMNS
            }
            if complete
            else {}
        )
        if window_aggregations is not None:
            window_aggregations[index] = _probe_window_audit(
                options, complete, merged, owners_by_identity
            )
        if complete:
            matches[index] = {
                field: sum(end - start for start, end in intervals)
                for field, intervals in merged.items()
            }
        if selected_missions is not None and len(complete) == 1:
            selected_missions[index] = _probe_mission_audit(
                *complete[0], owners_by_identity
            )
    return matches


@dataclass(frozen=True)
class CcuLaunchWindow:
    """A single measured collective's device launch window."""
    start: Decimal
    end: Decimal
    source: str
    task_ids: frozenset[tuple[str, str]] = frozenset()
    @property
    def duration(self) -> Decimal:
        return self.end - self.start


def launch_task_ids(events: Sequence[Any]) -> frozenset[tuple[str, str]]:
    identities = set()
    for event in events:
        args = event.args
        stream = args.get("Physic Stream Id", args.get("Stream Id"))
        task = args.get("Task Id")
        if stream is not None and task is not None:
            identities.add((str(stream), str(task)))
    return frozenset(identities)


def merge_ccu_launches_by_connection(
    candidates: Sequence[Any],
) -> list[CcuLaunchWindow]:
    """Merge CCU_LAUNCH events that share the same ``connection_id``.

    HCCL may split one collective call into multiple CCU_LAUNCH tasks when
    the kernel's task args exceed the hardware SQE capacity
    (``CCU_SQE_ARGS_LEN = 13`` args per SQE).  For example, the
    ``CcuSchedAllToAllSoleMeshMultiJetty`` algorithm produces
    ``argSize = 11 + 2 * rankSize``, so an 8-rank AllToAll yields 27 args
    and 3 CCU_LAUNCH tasks per call.  All tasks from the same collective
    share the same ``connection_id`` in the profiling args; grouping by
    ``connection_id`` recovers the original call boundary.  The merged
    window spans from the first task's start to the last task's end,
    matching ``op_summary``'s Task Duration.
    """
    groups: dict[Any, list[Any]] = {}
    no_connection: list[Any] = []
    for event in candidates:
        args = getattr(event, "args", None)
        conn_id = args.get("connection_id") if isinstance(args, Mapping) else None
        if conn_id is not None:
            groups.setdefault(conn_id, []).append(event)
        else:
            no_connection.append(event)
    windows: list[CcuLaunchWindow] = []
    for events in groups.values():
        sorted_events = sorted(events, key=lambda e: (e.start, e.end))
        windows.append(
            CcuLaunchWindow(
                start=sorted_events[0].start,
                end=sorted_events[-1].end,
                source="merged-ccu-launch",
                task_ids=launch_task_ids(sorted_events),
            )
        )
    for launcher in deduplicate_launchers(no_connection):
        windows.append(
            CcuLaunchWindow(
                start=launcher.start,
                end=launcher.end,
                source="outer-launcher",
                task_ids=launch_task_ids([launcher]),
            )
        )
    if len(windows) < len(candidates):
        common.print_progress(
            f"merged {len(candidates)} CCU_LAUNCH events into "
            f"{len(windows)} call windows by connection_id "
            f"({len(groups)} grouped, {len(no_connection)} ungrouped)"
        )
    return sorted(windows, key=lambda w: (w.start, w.end))


def explicit_ccu_launch_windows(
    trace: Any,
    path_type: str,
    operator: str,
) -> list[CcuLaunchWindow]:
    """Return windows from the exported device-side launch events.

    For the HCCL path, CCU_LAUNCH events for one collective may be split
    into multiple tasks when kernel args exceed ``CCU_SQE_ARGS_LEN`` (13).
    They are grouped by ``connection_id`` to recover the original call
    boundary.
    """
    if path_type == "api":
        candidates = [
            event
            for event in trace.events
            if is_api_launcher(trace, event, operator)
        ]
        windows: list[CcuLaunchWindow] = []
        for launcher in deduplicate_launchers(candidates):
            windows.append(
                CcuLaunchWindow(
                    start=launcher.start,
                    end=launcher.end,
                    source="outer-launcher",
                    task_ids=launch_task_ids([launcher]),
                )
            )
        return windows
    candidates = [
        event
        for event in trace.events
        if is_hccl_launcher(trace, event, operator)
    ]
    return merge_ccu_launches_by_connection(candidates)


def wall_clock_start(_profile: Any, start: Decimal) -> Decimal:
    """Return the start on msprof's already normalized trace timebase.
    ``raw_device_time_to_epoch_offset_us`` is for raw AICPU/STARS device
    counters.  Applying it to an exported ``msprof_*.json`` timestamp shifts
    each rank by its collection-time offset and creates multi-second false
    start skew.  CCU parses exported timelines only, so use ``ts`` directly.
    """
    return start
_common_infer_profile_algorithms = common.infer_profile_algorithms


# Measured-loop sync mode of the collected run: "device"（双流 gate + 同算子
# tiny 对齐轮）或 "mpi"（host allreduce 同步）。影响两处解析行为：
# 1. api 路径 launcher 配对：device 模式每迭代多一个对齐 launcher，按
#    [对齐,被测] 交替剔除（仅 device 模式启用，非对齐场景的异常数量保持
#    原有的计数失配失败路径，不静默减半）；
# 2. 算法日志 ordered 推断的恢复路径：对齐轮会产生一条额外构建期 selector
#    记录，按已知位置剔除（全一致护栏，见 infer_ordered_ccu_algorithms）。
# 显式 --sync 值由公共 analyzer 预置在 profile.sync_mode 上随 task 下发
# （forkserver worker 不继承父进程模块状态）；auto 时 api 路径按
# case_status.txt 标记逐 case 解析，hccl 基线恒为 mpi。
def resolved_sync_mode(profile: Any) -> str:
    """Return the effective sync mode for one profile (explicit > marker).

    非 api（含 hccl 基线）恒为 mpi——显式 ``--sync device`` 不越过。显式值由
    公共 analyzer 预置在 profile.sync_mode 上随 task 下发（forkserver worker
    不继承父进程模块状态）；auto 时 api 路径按 case_status.txt 标记解析。
    """
    if getattr(profile, "path_type", "") != "api":
        return "mpi"
    explicit = getattr(profile, "sync_mode", "auto")
    if explicit in ("device", "mpi"):
        return explicit
    try:
        marker = read_case_metadata(profile.json_path).get("sync", "")
    except Exception:
        return "mpi"
    return marker if marker in ("device", "mpi") else "mpi"


def ccu_algorithm_records_for_profile(
    profile: Any,
    algorithm_logs: Any,
) -> list[CcuAlgorithmLogRecord]:
    """Return CCU selector records belonging to one profiler process."""
    try:
        process_id = common.profile_process_id(profile.json_path)
    except common.AnalysisError:
        return []
    if process_id is None:
        return []
    by_pid = getattr(algorithm_logs, "ccu_by_pid", {})
    # Single-node layouts resolve to ("", "", pid) on both the catalog and
    # the profile side, so the node-scoped lookup also covers them.
    records = by_pid.get(
        (profile.execution_scope, profile.node_key, process_id), ()
    )
    return [
        record
        for record in records
        if record.operator is None or record.operator == profile.operator
    ]


def infer_ordered_ccu_algorithms(
    records: Sequence[CcuAlgorithmLogRecord],
    sizes: Sequence[int],
    calls_per_size: int,
    align_candidates: Sequence[tuple[int, int]] = (),
) -> dict[int, str | None]:
    """Map one ordered selector-log source to benchmark data-size groups.
    A selector may log once per size, once per collective, or more than once
    per collective through nested selector calls.  In every supported form,
    records for a size are contiguous and must agree on the selected executor.

    ``align_candidates`` lists ``(records_per_size, align_index)`` recovery
    shapes for the benchmark's device-sync align op (``-s device``): the align
    op is the same operator at a tiny data size behind a repeatable executor,
    so it contributes exactly one extra build-time selector record per run.
    With one build per case (R=1) that record lands right after case 1
    (index 1); with per-iteration builds (R=calls_per_size) it lands after
    case 1's warmup records (index warmup_iters).  When the strict partition
    fails and the record count is exactly ``len(sizes) * R + 1``, the align
    record is dropped and the partition retried.  The recovery is accepted
    only when every size then agrees on one executor, so it can never turn a
    disagreement into a wrong attribution.
    """

    def strict_partition(
        source: Sequence[CcuAlgorithmLogRecord],
    ) -> dict[int, str | None] | None:
        if not source or not sizes or len(source) % len(sizes) != 0:
            return None
        source_per_size = len(source) // len(sizes)
        if source_per_size != 1 and (
            source_per_size < calls_per_size
            or source_per_size % calls_per_size != 0
        ):
            return None
        inferred: dict[int, str | None] = {}
        for index, data_size in enumerate(sizes):
            begin = index * source_per_size
            algorithms = {
                record.algorithm
                for record in source[begin : begin + source_per_size]
            }
            inferred[data_size] = (
                next(iter(algorithms)) if len(algorithms) == 1 else None
            )
        return inferred

    strict = strict_partition(records)
    if strict is not None:
        return strict
    for records_per_size, align_index in align_candidates:
        expected = len(sizes) * records_per_size + 1
        if len(records) != expected:
            continue
        if not 0 <= align_index < len(records):
            continue
        trimmed = list(records[:align_index]) + list(records[align_index + 1 :])
        recovered = strict_partition(trimmed)
        if recovered is not None and all(recovered.values()):
            common.log_message(
                "INFO",
                "dropped one align-op selector record at index "
                f"{align_index} (records_per_size={records_per_size}); "
                "recovered ordered CCU algorithm inference",
            )
            return recovered
    return {}


def infer_ccu_log_algorithms(
    profile: Any,
    sizes: Sequence[int],
    algorithm_logs: Any,
    calls_per_size: int,
    align_candidates: Sequence[tuple[int, int]] = (),
) -> dict[int, str | None]:
    """Infer real CCU executors from final KFC/selector PLOG records."""
    inferred = {data_size: None for data_size in sizes}
    records = ccu_algorithm_records_for_profile(profile, algorithm_logs)
    entry = common.entry_capture.metadata(profile.json_path)
    if entry is not None:
        begin, end = Decimal(entry["begin_wall_us"]), Decimal(entry["end_wall_us"])
        current = [record for record in records if record.timestamp is not None
                   and begin <= record.timestamp <= end]
        # Engine-context creation is a persistent state change. Reused contexts
        # need not print again in this collector; retain the latest earlier state.
        previous = [record for record in records if record.source == "engine-ctx"
                    and record.timestamp is not None and record.timestamp < begin]
        if previous and not any(record.source == "engine-ctx" for record in current):
            last = max(previous, key=lambda record: (record.timestamp, record.line_number))
            current.append(last)
        records = current
    if not records:
        return inferred
    wanted_sizes = set(sizes)
    explicit_records: dict[int, list[CcuAlgorithmLogRecord]] = {}
    for record in records:
        if record.data_size in wanted_sizes:
            explicit_records.setdefault(record.data_size, []).append(record)
    blocked_sizes: set[int] = set()
    for data_size, size_records in explicit_records.items():
        algorithms = {record.algorithm for record in size_records}
        if len(algorithms) == 1:
            inferred[data_size] = next(iter(algorithms))
            continue
        blocked_sizes.add(data_size)
        common.log_message(
            "WARNING",
            f"{profile.path_type} device {profile.device_id}: CCU selector "
            f"records disagree for data size {data_size}: "
            f"{sorted(algorithms)}; algorithm is left blank",
        )
    # Some operators log their internal input-byte count instead of the
    # benchmark's reported byte count. If none of the direct values match,
    # retain the KFC order as a conservative compatibility fallback.
    use_all_source_records = not explicit_records
    for source in (
        "mc2-tiling",
        "kfc",
        "base-selector",
        "graph-mode",
        "resource",
        "selector",
        "engine-ctx",
    ):
        source_records = [
            record
            for record in records
            if record.source == source
            and (use_all_source_records or record.data_size is None)
        ]
        if source == "engine-ctx":
            # Each collective produces multiple HcclEngineCtxCreate lines
            # (workspace, scratch, comParam, …) sharing one algorithm.
            # Collapse consecutive identical algorithms into one record per
            # collective so the ordered inference can partition by data size.
            deduped: list[CcuAlgorithmLogRecord] = []
            last_algorithm: str | None = None
            for record in source_records:
                if record.algorithm != last_algorithm:
                    deduped.append(record)
                    last_algorithm = record.algorithm
            source_records = deduped
        # Direct acquisition produces one algorithm-selection record per data
        # size, while aclnn/HCCL select once per collective call.
        ordered = infer_ordered_ccu_algorithms(
            source_records, sizes, calls_per_size, align_candidates
        )
        # When different data sizes select the same algorithm, the collapsed
        # record count may be less than the number of sizes.  In that case,
        # if all records agree on one algorithm, assign it to every size.
        if not ordered and source == "engine-ctx" and source_records:
            unique_algorithms = {
                record.algorithm for record in source_records
            }
            if len(unique_algorithms) == 1:
                algorithm = next(iter(unique_algorithms))
                ordered = {data_size: algorithm for data_size in sizes}
        for data_size, algorithm in ordered.items():
            if data_size not in blocked_sizes and inferred[data_size] is None:
                inferred[data_size] = algorithm
    return inferred


def infer_ccu_profile_algorithms(
    profile: Any,
    kernel_windows: Mapping[int, tuple[Decimal, Decimal]],
    sizes: Sequence[int],
    warmup_iters: int,
    iters: int,
    algorithm_logs: Any,
    launch_mode: str = common.API_LAUNCH_MODE_ACLNN,
) -> dict[int, str | None]:
    """Use a real selected executor, blank when it is unknown like AICPU."""
    calls_per_size = (
        1
        if profile.path_type == "api"
        and launch_mode == API_LAUNCH_MODE_MC2_CCU_DIRECT
        else warmup_iters + iters
    )
    # -s device 对齐轮的构建期记录恢复形状（见 infer_ordered_ccu_algorithms）：
    # repeatable（每 case 一次构建）时对齐记录在下标 1；逐迭代构建时在 case 1
    # 的 warmup 记录之后（下标 warmup_iters）。仅确认 device 模式（显式 --sync
    # 或 case 标记）时启用，避免把非对齐场景的偶发多余记录误剔除；
    # mc2_ccu_direct 直调路径无对齐轮（calls_per_size=1）不启用。
    align_candidates: Sequence[tuple[int, int]] = ()
    if resolved_sync_mode(profile) == "device" and calls_per_size > 1:
        align_candidates = (
            (1, 1),
            (calls_per_size, warmup_iters),
        )
    inferred = infer_ccu_log_algorithms(
        profile, sizes, algorithm_logs, calls_per_size, align_candidates
    )
    missing = [data_size for data_size in sizes if not inferred.get(data_size)]
    if missing:
        common_inferred = _common_infer_profile_algorithms(
            profile,
            kernel_windows,
            sizes,
            warmup_iters,
            iters,
            algorithm_logs,
            launch_mode,
        )
        for data_size in missing:
            inferred[data_size] = common_inferred.get(data_size)
    missing = [data_size for data_size in sizes if not inferred.get(data_size)]
    if missing:
        common.log_message(
            "WARNING",
            f"{profile.path_type} device {profile.device_id}: no selected "
            f"CCU executor record for {len(missing)} size(s); algorithm "
            "cells are left blank",
        )
    return inferred


def _drop_align_entries(
    entries: list[Any],
    sizes: Sequence[int],
    warmup_iters: int,
    iters: int,
    calls_per_size: int,
) -> list[Any]:
    """对齐轮结构（每档 [warmup…][对齐,被测]×iters）：

    api 路径 -s device 模式下，每个计时迭代先在控制流提交一次同算子 tiny
    对齐轮（gate 放行信号）再执行被测轮。trace 中两者同名、不可按名字区分，
    按位置配对（对齐轮在前）：剔除对齐条目，恢复为无对齐轮时的
    expected_kernel_count 排布。
    """
    per_size = calls_per_size + iters
    kept: list[Any] = []
    for size_index in range(len(sizes)):
        block = entries[size_index * per_size:(size_index + 1) * per_size]
        kept.extend(block[:warmup_iters])
        kept.extend(block[warmup_iters + 1:warmup_iters + 1 + 2 * iters:2])
    return kept


def parse_ccu_profile(
    profile: Any,
    trace: Any,
    operator: str,
    dtype: str,
    sizes: Sequence[int],
    warmup_iters: int,
    iters: int,
    ranks: int,
    hccl_has_check_call: bool = True,
) -> tuple[list[Any], dict[int, tuple[Decimal, Decimal]], Any]:
    probe_analysis = {} if profile.path_type == "api" else None
    if profile.path_type == "api":
        calls_per_size = warmup_iters + iters
    else:
        calls_per_size = warmup_iters + iters + (1 if hccl_has_check_call else 0)
    measured_calls_per_size = iters
    measured_call_offset = warmup_iters
    expected_kernel_count = len(sizes) * calls_per_size
    expected_samples = len(sizes) * iters
    launchers = explicit_ccu_launch_windows(trace, profile.path_type, operator)
    samples: list[Any] = []
    kernel_windows: dict[int, tuple[Decimal, Decimal]] = {}
    anomaly_count = 0
    kernel_compute_events = sorted(
        (
            event
            for event in trace.events
            if CUSTOM_KERNEL_RE.fullmatch(event.name)
            or MC2_CCU_CLIENT_RE.fullmatch(event.name)
        ),
        key=lambda event: (event.start, event.end),
    )
    align_extra = len(sizes) * iters
    if (profile.path_type == "api"
            and resolved_sync_mode(profile) == "device"
            and len(launchers) == expected_kernel_count + align_extra):
        # 对齐轮模式（仅 api 路径 -s device）：每档 warmup 前缀之后为
        # [对齐,被测] 交替，剔除对齐条目后恢复常规配对。非 device 模式的
        # 异常数量保持原有计数失配失败路径，不静默减半。
        launchers = _drop_align_entries(
            launchers, sizes, warmup_iters, iters, calls_per_size
        )
        if len(kernel_compute_events) == expected_kernel_count + align_extra:
            kernel_compute_events = _drop_align_entries(
                kernel_compute_events, sizes, warmup_iters, iters, calls_per_size
            )
        common.log_message(
            "INFO",
            f"api device {profile.device_id}: align-op pairing detected, "
            f"dropped {align_extra} align entries",
        )
    # A mixed-engine run (e.g. ReduceScatter using CCU for small sizes and
    # AICPU for large sizes) produces CCU launch windows for only part of the
    # size list. Map the prefix and mark the remaining CCU-specific columns NA
    # instead of failing the whole case.
    expected_total_kernel_count = expected_kernel_count
    mapped_size_count = len(sizes)
    if (
        profile.path_type == "hccl"
        and len(launchers) > 0
        and len(launchers) % calls_per_size == 0
    ):
        candidate = len(launchers) // calls_per_size
        if 0 < candidate < len(sizes):
            mapped_size_count = candidate
            expected_kernel_count = candidate * calls_per_size
            expected_samples = candidate * iters
            common.log_message(
                "WARNING",
                f"{profile.path_type} device {profile.device_id}: mixed engine "
                f"selection detected; CCU covers {candidate}/{len(sizes)} "
                f"size(s) ({len(launchers)}/{expected_total_kernel_count} "
                "CCU windows). Non-CCU sizes keep printed HCCL time/bandwidth; "
                "CCU-specific columns are marked NA.",
            )
    use_kernel_compute_clock = (
        profile.path_type == "api"
        and len(kernel_compute_events) == expected_kernel_count
    )
    if (
        use_kernel_compute_clock
        and len(launchers) != expected_kernel_count
    ):
        common.log_message(
            "WARNING",
            f"{profile.path_type} device {profile.device_id}: launcher "
            f"count {len(launchers)} != expected "
            f"{expected_kernel_count}; API kernel-start skew will use the "
            f"{len(kernel_compute_events)} kernel-compute events so that all "
            "ranks are compared on the same device clock",
        )
    if len(launchers) == expected_kernel_count:
        selected_missions = {} if probe_analysis is not None else None
        window_aggregations = {} if probe_analysis is not None else None
        probe_times = (
            probe_times_by_launcher(
                trace,
                launchers,
                selected_missions=selected_missions,
                window_aggregations=window_aggregations,
            )
            if profile.path_type == "api"
            else {}
        )
        if profile.path_type == "api" and probe_analysis is not None:
            # Keep raw completeness evidence before filtering metric samples.
            probe_analysis.update(
                trace=trace,
                windows=tuple(launchers),
                probe_times=probe_times,
                selected_missions=selected_missions,
                window_aggregations=window_aggregations,
            )
        if profile.path_type == "api" and probe_times:
            complete = sum(len(values) == len(API_PROBE_COLUMNS) for values in probe_times.values())
            if complete != len(launchers):
                common.log_message(
                    "WARNING", f"api device {profile.device_id}: incomplete KFC probes: "
                    f"{complete}/{len(launchers)} launch windows have all stages; "
                    "missing stages remain blank, not zero")
        # All five means use exactly the same complete rank/iteration samples.
        probe_times = {index: values for index, values in probe_times.items()
                       if all(field in values for field, _ in API_PROBE_COLUMNS)}
        for size_index, data_size in enumerate(sizes[:mapped_size_count]):
            base = size_index * calls_per_size
            kernel_windows[data_size] = (
                launchers[base].start,
                launchers[base + calls_per_size - 1].end,
            )
            for measured_index in range(measured_calls_per_size):
                launcher_index = base + measured_call_offset + measured_index
                launcher = launchers[launcher_index]
                loopgroup_events = loopgroup_events_in_launcher(
                    trace, launcher
                )
                loopgroup_us = sum(
                    (event.end - event.start for event in loopgroup_events),
                    Decimal(0),
                )
                if use_kernel_compute_clock:
                    start_wall = wall_clock_start(
                        profile,
                        kernel_compute_events[
                            base + measured_call_offset + measured_index
                        ].start,
                    )
                else:
                    start_wall = wall_clock_start(profile, launcher.start)
                common_fields = dict(
                    path_type=profile.path_type,
                    profile_path=common.relative_display_path(profile.json_path),
                    operator=operator,
                    dtype=dtype,
                    data_size=data_size,
                    ranks=ranks,
                    device_id=profile.device_id,
                    size_index=size_index,
                    call_index=measured_call_offset + measured_index,
                    measured_iteration=measured_index + 1,
                    kernel_start=launcher.start,
                    first_boundary_start=launcher.start,
                    first_condition_end=None,
                    first_communication_start=launcher.start,
                    last_boundary_end=launcher.end,
                    kernel_or_next_start=launcher.end,
                    communication_task_count=len(loopgroup_events),
                    condition_count=0,
                    kernel_start_wall_us=start_wall,
                )
                if profile.path_type == "hccl":
                    samples.append(
                        common.Sample(
                            **common_fields,
                            hccl_communication_us=launcher.duration,
                            hccl_loopgroup_us=loopgroup_us,
                        )
                    )
                else:
                    samples.append(
                        common.Sample(
                            **common_fields,
                            api_loopgroup_us=loopgroup_us,
                            **probe_times.get(launcher_index, {}),
                        )
                    )
    else:
        anomaly_count = expected_samples
        common.log_message(
            "WARNING",
            f"{profile.path_type} device {profile.device_id}: CCU launch-window "
            f"count {len(launchers)} != expected "
            f"{expected_kernel_count}",
        )
    status = (
        "PASS"
        if len(launchers) == expected_kernel_count
        and len(samples) == expected_samples
        and anomaly_count == 0
        else "FAIL"
    )
    audit = common.Audit(
        path_type=profile.path_type,
        operator=operator,
        dtype=dtype,
        device_id=profile.device_id,
        profile_path=common.relative_display_path(profile.json_path),
        kernel_count=len(launchers),
        expected_kernel_count=expected_kernel_count,
        valid_samples=len(samples),
        expected_samples=expected_samples,
        anomaly_count=anomaly_count,
        status=status,
    )
    if profile.path_type == "api":
        entries = [dict(entry_id=index, batch=1, requested_bytes=size,
                        warmup=warmup_iters, iterations=iters)
                   for index, size in enumerate(sizes)]
        # Use the same windows as sample parsing (device-sync alignment calls
        # have already been removed). Carry diagnostics through worker pickle.
        audit.ccu_probe_diagnostics = probe_diagnostics.startup_audit(
            trace, entries, ccu=sys.modules[__name__], windows=launchers,
            probe_analysis=probe_analysis)
    return samples, kernel_windows, audit
_common_run_analysis = common.run_analysis


def printed_result_rows(text):
    """Read named bench columns; never mistake an inlier column for p50/framework."""
    columns = None
    for number, line in enumerate(text.splitlines()):
        cells = [cell.strip() for cell in line.split("|")]
        if cells[0] == "data_size(Bytes)":
            required = (
                "data_size(Bytes)",
                "mean_time(us)",
                "alg_bandwidth(GB/s)",
                "check_result",
            )
            missing = [field for field in required if field not in cells]
            if missing:
                raise ValueError(
                    f"bench result header at line {number + 1} is missing required columns: "
                    + ", ".join(missing)
                )
            if len(set(cells)) != len(cells):
                raise ValueError(
                    f"bench result header at line {number + 1} contains duplicate columns"
                )
            columns = cells
            continue
        if columns is not None and cells[0].isdigit():
            if len(cells) != len(columns):
                raise ValueError(
                    f"bench result column count differs from header at line {number + 1}"
                )
            values = dict(zip(columns, cells))
            row = dict(
                size=cells[0],
                mean_time=values["mean_time(us)"],
                bandwidth=values["alg_bandwidth(GB/s)"],
                result=values["check_result"],
            )
            if "api_framework_time(us)" in values:
                row["framework"] = values["api_framework_time(us)"]
            inlier = next(
                (
                    field
                    for field in ("内点均值(us)", "inlier_mean_time(us)")
                    if field in values
                ),
                None,
            )
            if inlier is not None:
                if not values[inlier]:
                    raise ValueError("bench inlier mean is missing")
                row["inlier_mean"] = values[inlier]
            for field, value in row.items():
                if field == "result":
                    continue
                try:
                    finite = Decimal(value).is_finite()
                except InvalidOperation as exc:
                    raise ValueError(
                        "bench result contains a nonnumeric value"
                    ) from exc
                if not finite:
                    raise ValueError("bench result contains a non-finite value")
            yield number, row
        elif columns is None:
            match = API_PRINT_FRAMEWORK_RESULT_RE.search(
                line
            ) or API_PRINT_RESULT_RE.search(line)
            if match is not None:
                yield number, match.groupdict()


def parse_api_print_results(
    root: Path,
) -> dict[tuple[str, str, int], tuple[float, float, float | None]]:
    """Parse printed API benchmark results from ``prof_api.txt``.
    Returns a dict mapping ``(operator, dtype, data_size)`` to
    ``(mean_time_us, alg_bandwidth_gbps, api_framework_time_us)``.
    ``内点均值(us)`` takes precedence over the raw ``mean_time(us)``. When the
    printed row carries the ``api_framework_time(us)`` column, ``mean_time_us``
    is the kernel-measured ``hccl.Wait`` duration (the new API communication
    time) and ``api_framework_time_us`` is the original ACL-Event time minus
    that Wait-based time.  Legacy seven-column rows keep ACL-Event timing and
    report ``api_framework_time_us`` as ``None``.
    """
    prof_api_path = root / "prof_api.txt"
    if not prof_api_path.is_file():
        return {}
    results: dict[tuple[str, str, int], tuple[float, float, float | None]] = {}
    current_dtype: str | None = None
    current_operator: str | None = None
    try:
        text = prof_api_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {}
    rows = dict(printed_result_rows(text))
    for number, line in enumerate(text.splitlines()):
        header_match = API_PRINT_HEADER_RE.search(line)
        if header_match is None:
            header_match = API_PRINT_DIRECT_HEADER_RE.search(line)
        if header_match is not None:
            dtype = common.normalize_dtype(header_match.group("dtype"))
            current_dtype = dtype if dtype is not None else current_dtype
            current_operator = None
            continue
        op_match = API_PRINT_OPERATOR_RE.search(line)
        direct_op_match = API_PRINT_DIRECT_OPERATOR_RE.search(line)
        if direct_op_match is not None:
            op_match = direct_op_match
        if op_match is not None:
            op = common.canonical_operator(op_match.group("operator"))
            current_operator = op if op is not None else current_operator
            continue
        row = rows.get(number)
        if row is not None and current_dtype and current_operator:
            size = int(row["size"])
            mean_time = float(row.get("inlier_mean", row["mean_time"]))
            bandwidth = float(row["bandwidth"])
            framework = (
                float(row["framework"]) if row.get("framework") is not None else None
            )
            results[(current_operator, current_dtype, size)] = (
                mean_time,
                bandwidth,
                framework,
            )
    return results


def patch_summary_with_printed_results(
    summary_path: Path,
    root: Path,
) -> None:
    """Override API communication time and bandwidth with printed values.
    CCU profiling only captures CCU hardware instruction spans, not the full
    collective duration (PreSync/PostSync waits, GroupCopy local copy).  The
    printed ``alg_bandwidth`` from ``prof_api.txt`` uses ACL Event timing that
    covers the complete Device execution, so it is the authoritative
    bandwidth value.  This function patches ``summary.csv`` in-place so that
    ``api通信耗时(us)`` and ``api通信带宽(GB/s)`` reflect the printed
    benchmark values instead of the incomplete profiling-derived values.
    When the printed row carries the kernel-measured ``hccl.Wait`` duration
    (the new API communication time), ``api通信耗时(us)`` takes that
    Wait-based value and ``api框架耗时(us)`` is filled with the printed
    original-minus-new framework overhead.
    """
    printed = parse_api_print_results(root)
    if not printed:
        return
    import csv as _csv
    try:
        with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = _csv.DictReader(handle)
            headers = reader.fieldnames
            if headers is None:
                return
            rows = list(reader)
    except OSError as exc:
        common.log_message("WARNING", f"failed to read summary for patching: {exc}")
        return
    framework_supported = "api框架耗时(us)" in headers
    patched = 0
    for row in rows:
        operator = row.get("算子类型", "")
        dtype = row.get("数据类型", "")
        size_text = row.get("数据量", "")
        if not (operator and dtype and size_text):
            continue
        try:
            size = int(size_text)
        except ValueError:
            continue
        key = (operator, dtype, size)
        if key not in printed:
            continue
        mean_time, bandwidth, framework = printed[key]
        row["api通信耗时(us)"] = f"{mean_time:.3f}"
        row["api通信带宽(GB/s)"] = f"{bandwidth:.5f}"
        if framework_supported and framework is not None:
            row["api框架耗时(us)"] = f"{framework:.3f}"
        patched += 1
    if patched == 0:
        return
    try:
        with summary_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = _csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        common.log_message("WARNING", f"failed to write patched summary: {exc}")
        return
    common.print_progress(
        f"patched {patched}/{len(rows)} API summary rows with printed "
        "alg_bandwidth from prof_api.txt"
    )


def mark_partial_ccu_summary(
    summary_path: Path,
    args: Any,
    audits: Sequence[Any],
) -> None:
    """Mark CCU-only summary fields as NA for non-CCU size rows."""
    if not summary_path.is_file():
        return
    calls_per_size = args.warmup_iters + args.iters + 1
    counts_by_operator: dict[tuple[str, str], set[int]] = {}
    for audit in audits:
        if audit.path_type != "hccl" or audit.status != "PASS":
            continue
        if audit.kernel_count <= 0 or audit.kernel_count % calls_per_size != 0:
            continue
        ccu_size_count = audit.kernel_count // calls_per_size
        counts_by_operator.setdefault(
            (audit.operator, audit.dtype), set()
        ).add(ccu_size_count)
    non_ccu_sizes: dict[tuple[str, str], set[int]] = {}
    for (operator_name, dtype_name), counts in counts_by_operator.items():
        if len(counts) != 1:
            continue
        ccu_size_count = next(iter(counts))
        sizes = common.generate_data_sizes(
            args.minbytes,
            args.maxbytes,
            args.stepfactor,
            operator_name,
            args.npus,
        )
        if 0 < ccu_size_count < len(sizes):
            non_ccu_sizes[(operator_name, dtype_name)] = set(
                sizes[ccu_size_count:]
            )
    if not non_ccu_sizes:
        return
    import csv
    try:
        with summary_path.open(
            "r", encoding="utf-8-sig", newline=""
        ) as handle:
            reader = csv.DictReader(handle)
            headers = reader.fieldnames
            if headers is None:
                return
            rows = list(reader)
    except OSError as exc:
        common.log_message(
            "WARNING", f"failed to read summary for partial marking: {exc}"
        )
        return
    ccu_fields = [
        "hccl首通信任务启动偏差p95(us)",
        "hccl首通信任务启动偏差max(us)",
        "hccl跨节点首通信任务启动残差p95(us)",
        "hccl跨节点首通信任务启动残差max(us)",
        "hccl loopgroup耗时(us)",
    ]
    patched = 0
    for row in rows:
        key = (row.get("算子类型", ""), row.get("数据类型", ""))
        sizes = non_ccu_sizes.get(key)
        if not sizes:
            continue
        try:
            data_size = int(row.get("数据量", ""))
        except (TypeError, ValueError):
            continue
        if data_size not in sizes:
            continue
        for field in ccu_fields:
            if field in row:
                row[field] = "NA"
        patched += 1
    if patched == 0:
        return
    try:
        with summary_path.open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=headers)
            writer.writeheader()
            writer.writerows(rows)
    except OSError as exc:
        common.log_message(
            "WARNING", f"failed to write partial summary: {exc}"
        )
        return
    common.print_progress(
        f"marked CCU-only fields as NA for {patched} non-CCU summary row(s)"
    )


def run_ccu_analysis(args: Any) -> tuple[Path, list[Any]]:
    analysis_started = time.monotonic()
    root = args.profiling_dir.resolve()
    if not root.is_dir():
        raise common.AnalysisError(f"profiling directory does not exist: {root}")
    for plan in root.rglob(common.entry_capture.PLAN):
        if getattr(args, "additional_root", []):
            # Partial archives are validated after the existing merged view is built.
            continue
        manifests = common.entry_capture.rank_records(plan.parent)
        if common.entry_capture.read(plan)["ranks"] != args.npus:
            raise common.AnalysisError("CCU entry plan rank count differs from analyzer arguments")
        if not manifests:
            raise common.AnalysisError("CCU entry capture has no rank manifests")
        per_node = int(next(iter(manifests.values()))["npus_per_node"])
        common.entry_capture.validate(plan.parent, plan, 0, args.npus, per_node)
    common.print_progress(
        "CCU parser fallback enabled: task-batch windows, trace-clock skew, "
        "and CCU selected-executor metadata"
    )
    # Export every input root, not only the primary one. The common analysis
    # merges --additional-root archives into a symlinked view after this
    # step, and msprof export must have produced msprof_*.json timelines in
    # the source PROF_* directories before the view is scanned.
    export_ccu_profiles(root)
    for additional_root in getattr(args, "additional_root", []):
        export_ccu_profiles(Path(additional_root).resolve())
    export_finished = time.monotonic()
    result = _common_run_analysis(args)
    # Override API communication time and bandwidth with the printed values
    # from prof_api.txt.  Rows that report the kernel-measured hccl.Wait
    # duration replace api通信耗时 with that Wait-based time and fill
    # api框架耗时 with the printed original-minus-new framework overhead;
    # legacy rows keep the printed ACL-Event timing.
    output_dir = result[0]
    diagnostics = dict(
        profiles=[
            dict(
                profile_path=audit.profile_path,
                device_id=audit.device_id,
                operator=audit.operator,
                dtype=audit.dtype,
                **audit.ccu_probe_diagnostics,
            )
            for audit in result[1]
            if hasattr(audit, "ccu_probe_diagnostics")
        ],
        profiler_phase_timings=probe_diagnostics.profiler_phase_records(
            [
                root,
                *[
                    Path(value).resolve()
                    for value in getattr(args, "additional_root", [])
                ],
            ]
        ),
        host_phase_timings=probe_diagnostics.host_phase_records(
            [
                root,
                *[
                    Path(value).resolve()
                    for value in getattr(args, "additional_root", [])
                ],
            ]
        ),
        startup_guards=probe_diagnostics.startup_guard_records(
            [
                root,
                *[
                    Path(value).resolve()
                    for value in getattr(args, "additional_root", [])
                ],
            ]
        ),
    )
    (output_dir / "ccu_probe_audit.json").write_text(
        json.dumps(diagnostics, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    summary_path = output_dir / "summary.csv"
    if summary_path.is_file():
        patch_summary_with_printed_results(summary_path, root)
        mark_partial_ccu_summary(summary_path, args, result[1])
    (root / "ccu_analysis_timings.json").write_text(
        json.dumps(
            dict(
                export_seconds=export_finished - analysis_started,
                analysis_and_report_seconds=time.monotonic() - export_finished,
                elapsed_seconds=time.monotonic() - analysis_started,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return result


def parse_ccu_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Keep the shared CSV CLI while presenting CCU-specific guidance."""
    parser = argparse.ArgumentParser(
        description=(
            "Parse single-node or multi-node HCCL/hccl_api_test CCU "
            "profiling. Raw PROF_* directories are exported with msprof when "
            "needed, then CCU Fusion task boundaries are used to generate "
            "phase-timing CSVs. Multi-node layouts (nodes/<node>/profiling "
            "plus rank_manifests) are detected automatically."
        )
    )
    parser.add_argument(
        "profiling_dir",
        type=Path,
        help=(
            "root recursively containing CCU PROF_* directories, optional "
            "logs/run/plog/plog-*.log and optional prof_hccl.txt"
        ),
    )
    parser.add_argument(
        "--additional-root",
        type=Path,
        action="append",
        default=[],
        help=(
            "additional local root containing other nodes from the same "
            "multi-node run; repeat for multiple roots. Relative case paths "
            "must match the primary profiling_dir"
        ),
    )
    parser.add_argument(
        "--sync",
        choices=("device", "mpi", "auto"),
        default="auto",
        help=(
            "measured-loop rank sync mode of the collected API run: device "
            "adds one align-op launcher per iteration and one build-time "
            "selector record per run. Explicit device/mpi applies globally; "
            "auto (default) reads the benchmark case_status.txt marker per "
            "case. HCCL baseline profiles are unaffected either way"
        ),
    )
    parser.add_argument(
        "-p",
        "--npus",
        type=int,
        required=True,
        help=(
            "number of NPUs/ranks; each operator/dtype/HCCL-or-API group "
            "must contain this many profiles"
        ),
    )
    parser.add_argument(
        "-b",
        "--minbytes",
        type=common.parse_size,
        required=True,
        help="minimum data size in bytes; K/M/G suffixes are accepted",
    )
    parser.add_argument(
        "-e",
        "--maxbytes",
        type=common.parse_size,
        required=True,
        help="maximum data size in bytes; K/M/G suffixes are accepted",
    )
    parser.add_argument(
        "-f",
        "--stepfactor",
        type=common.float32_value,
        required=True,
        help="multiplicative data-size factor, must be greater than 1",
    )
    parser.add_argument(
        "-d",
        "--datatype",
        choices=sorted(common.SUPPORTED_DTYPES),
        help=(
            "data type for legacy/unmarked input; run_benchmark_ccu.sh "
            "records the dtype in each case_status.txt automatically"
        ),
    )
    parser.add_argument(
        "-w",
        "--warmup-iters",
        type=int,
        default=common.DEFAULT_WARMUP_ITERS,
        help=(
            "warmup iterations per size "
            f"(default: {common.DEFAULT_WARMUP_ITERS})"
        ),
    )
    parser.add_argument(
        "-n",
        "--iters",
        type=int,
        default=common.DEFAULT_ITERS,
        help=(
            "measured iterations per size "
            f"(default: {common.DEFAULT_ITERS})"
        ),
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        default=common.DEFAULT_JOBS,
        help=(
            "number of profiling directories parsed in parallel "
            f"(default: {common.DEFAULT_JOBS})"
        ),
    )
    parser.add_argument(
        "--ops",
        type=common.parse_operator_order,
        help=(
            "comma-separated HCCL operators in prof_hccl.txt order; "
            "explicit headings take precedence"
        ),
    )
    parser.add_argument(
        "--api-launch-mode",
        choices=API_LAUNCH_MODES,
        default=common.API_LAUNCH_MODE_ACLNN,
        help=(
            "how API profiles were produced: 'aclnn' for custom operator "
            "calls, or 'mc2_ccu_direct' for the MC2 direct benchmark, where "
            "each data size acquires one resource context"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "output directory for summary.csv, raw_samples.csv, "
            "device_summary.csv, parse_audit.csv and analysis.log"
        ),
    )
    args = parser.parse_args(argv)
    if args.npus <= 0:
        parser.error("-p/--npus must be greater than zero")
    if args.warmup_iters < 0:
        parser.error("-w/--warmup-iters must be non-negative")
    if args.iters <= 0:
        parser.error("-n/--iters must be greater than zero")
    if args.jobs <= 0:
        parser.error("-j/--jobs must be greater than zero")
    # The shared result writer reads this attribute. This CCU front-end
    # deliberately does not accept the AICPU-only direct mode.
    return args


_legacy_generate_data_sizes = common.generate_data_sizes


def partition_data_sizes(min_bytes, max_bytes, factor, operator, ranks):
    text = os.environ.get("HCCL_TEST_CCU_PARTITION_SIZES", "")
    if not text:
        return _legacy_generate_data_sizes(
            min_bytes, max_bytes, factor, operator, ranks
        )
    try:
        values = [int(value) for value in text.split(",")]
    except ValueError as exc:
        raise common.AnalysisError("invalid internal CCU partition sizes") from exc
    if (
        len(values) not in (1, 2)
        or values != sorted(set(values))
        or values[0] <= 0
        or (values[0], values[-1]) != (min_bytes, max_bytes)
    ):
        raise common.AnalysisError(
            "internal CCU partition sizes differ from analyzer range"
        )
    return values


common.generate_data_sizes = partition_data_sizes

# Install CCU-specific hooks while retaining the common command line and CSV ABI.
common.API_KERNEL_RE = CUSTOM_KERNEL_RE
common.API_KERNEL_SCAN_RE = CUSTOM_KERNEL_SCAN_RE
common.should_retain_complete_event = should_retain_ccu_event
common.inspect_profile_identity = inspect_ccu_profile_identity
common.resolve_profile_dtype = resolve_ccu_profile_dtype
common.discover_algorithm_logs = discover_ccu_algorithm_logs
common.discover_raw_profiles = lambda *_args, **_kwargs: ([], set())
common.parse_profile = parse_ccu_profile
common.infer_profile_algorithms = infer_ccu_profile_algorithms
common.parse_args = parse_ccu_args
common.run_analysis = run_ccu_analysis

# CCU-specific summary headers: remove 6 AICPU-only API fields
# (api头开销/展开耗时/尾耗时/kernel耗时/kernel启动偏差p95/max) and add
# hccl loopgroup耗时 + api loopgroup耗时 + api框架耗时.
CCU_SUMMARY_HEADERS = [
    "算子类型",
    "数据类型",
    "数据量",
    "卡数",
    "hccl通信耗时(us)",
    "hccl通信带宽(GB/s)",
    "hccl首通信任务启动偏差p95(us)",
    "hccl首通信任务启动偏差max(us)",
    "hccl loopgroup耗时(us)",
    "api通信耗时(us)",
    "api框架耗时(us)",
    "api通信带宽(GB/s)",
    "api loopgroup耗时(us)",
    *(header for _, header in API_PROBE_COLUMNS),
    *API_PROBE_COVERAGE_HEADERS,
    "api kernel启动偏差p95(us)",
    "api kernel启动偏差max(us)",
    "api算法",
    "hccl算法",
]

CCU_MULTI_NODE_SUMMARY_HEADERS = [
    "算子类型",
    "数据类型",
    "数据量",
    "卡数",
    "hccl通信耗时(us)",
    "hccl通信带宽(GB/s)",
    "hccl首通信任务启动偏差p95(us)",
    "hccl首通信任务启动偏差max(us)",
    "hccl跨节点首通信任务启动残差p95(us)",
    "hccl跨节点首通信任务启动残差max(us)",
    "hccl loopgroup耗时(us)",
    "api通信耗时(us)",
    "api框架耗时(us)",
    "api通信带宽(GB/s)",
    "api loopgroup耗时(us)",
    *(header for _, header in API_PROBE_COLUMNS),
    *API_PROBE_COVERAGE_HEADERS,
    "api kernel启动偏差p95(us)",
    "api kernel启动偏差max(us)",
    "api跨节点kernel启动残差p95(us)",
    "api跨节点kernel启动残差max(us)",
    "api算法",
    "hccl算法",
]

common.SUMMARY_HEADERS = CCU_SUMMARY_HEADERS
common.MULTI_NODE_SUMMARY_HEADERS = CCU_MULTI_NODE_SUMMARY_HEADERS


def ccu_build_summary_rows(
    aggregates: Mapping[tuple[Any, ...], Any],
    algorithms: Mapping[tuple[Any, ...], str],
    hccl_print_results: Mapping[
        tuple[str, str, int], tuple[float, float]
    ],
    start_skews: Mapping[
        tuple[str, str, str, int, int], Any
    ],
    sizes: Sequence[int],
    operator: str,
    dtype: str,
    ranks: int,
    iters: int,
    multi_node: bool,
) -> list[list[Any]]:
    expected = ranks * iters
    rows: list[list[Any]] = []
    for data_size in sizes:
        hccl_group = aggregates.get(
            (operator, dtype, "hccl", data_size, ranks)
        )
        api_group = aggregates.get(
            (operator, dtype, "api", data_size, ranks)
        )
        hccl_valid = (
            hccl_group is not None
            and hccl_group.sample_count == expected
        )
        api_valid = (
            api_group is not None
            and api_group.sample_count == expected
        )
        hccl_print = hccl_print_results.get((operator, dtype, data_size))
        hccl_communication = hccl_print[0] if hccl_print is not None else None
        hccl_bandwidth = hccl_print[1] if hccl_print is not None else None
        hccl_start_skew = start_skews.get(
            (operator, dtype, "hccl", data_size, ranks)
        )
        api_start_skew = start_skews.get(
            (operator, dtype, "api", data_size, ranks)
        )
        hccl_loopgroup = (
            hccl_group.mean("hccl_loopgroup_us") if hccl_valid else None
        )
        api_communication = (
            api_group.mean("api_communication_us") if api_valid else None
        )
        api_loopgroup = (
            api_group.mean("api_loopgroup_us") if api_valid else None
        )
        probe_means = [
            api_group.inlier_mean(field) if api_valid else None
            for field, _ in API_PROBE_COLUMNS
        ]
        probe_count = api_group.counts.get("api_algorithm_us", 0) if api_valid else 0
        row = [
            operator,
            dtype,
            data_size,
            ranks,
            hccl_communication,
            hccl_bandwidth,
            hccl_start_skew.node_local_p95_us
            if hccl_start_skew is not None
            else None,
            hccl_start_skew.node_local_max_us
            if hccl_start_skew is not None
            else None,
        ]
        if multi_node:
            row.extend(
                [
                    hccl_start_skew.cross_node_residual_p95_us
                    if hccl_start_skew is not None
                    else None,
                    hccl_start_skew.cross_node_residual_max_us
                    if hccl_start_skew is not None
                    else None,
                ]
            )
        row.extend(
            [
                hccl_loopgroup,
                api_communication,
                # api框架耗时(us): patched from the printed api_framework_time
                # column (original ACL-Event time minus hccl.Wait time).
                None,
                data_size / api_communication * 1e-3
                if api_communication
                else None,
                api_loopgroup,
                *probe_means,
                probe_count if api_group is not None else None,
                expected if api_group is not None else None,
                100.0 * probe_count / expected if api_group is not None and expected else None,
                api_start_skew.node_local_p95_us
                if api_start_skew is not None
                else None,
                api_start_skew.node_local_max_us
                if api_start_skew is not None
                else None,
            ]
        )
        if multi_node:
            row.extend(
                [
                    api_start_skew.cross_node_residual_p95_us
                    if api_start_skew is not None
                    else None,
                    api_start_skew.cross_node_residual_max_us
                    if api_start_skew is not None
                    else None,
                ]
            )
        row.append(
            algorithms.get((operator, dtype, "api", data_size, ranks))
        )
        row.append(
            algorithms.get((operator, dtype, "hccl", data_size, ranks))
        )
        rows.append(row)
    return rows


common.build_summary_rows = ccu_build_summary_rows

# The benchmark runner imports these helpers from its configured analyzer when
# validating ranges before any profile exists, and reads both header sets when
# merging single-node and multi-node per-path summaries.
SUMMARY_HEADERS = CCU_SUMMARY_HEADERS
MULTI_NODE_SUMMARY_HEADERS = CCU_MULTI_NODE_SUMMARY_HEADERS
parse_size = common.parse_size
float32_value = common.float32_value
generate_data_sizes = common.generate_data_sizes


def main(argv: Sequence[str] | None = None) -> int:
    return common.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
