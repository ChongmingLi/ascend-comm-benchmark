"""Export an offline overview and its diagnostic evidence as one download.

The bundle deliberately contains only explicitly referenced text diagnostics and
the small run metadata files listed below. Raw profiling directories are never
traversed. Paths in the portable JSON are relative to ``report/``; configuration
and rerun commands retain their original remote-environment provenance.
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable, Tuple
import zipfile


MARKER = ".hccl_benchmark_report_bundle.json"
IDENTITY = {"kind": "hccl_benchmark_report_bundle", "schema_version": 1}
DIAGNOSTIC_SUFFIXES = {".log", ".txt", ".csv", ".json", ".jsonl", ".out", ".err", ".yaml", ".yml"}
EXTRA_ARTIFACTS = (
    ("运行配置", "run_metadata.json"),
    ("性能总表", "analysis/summary.csv"),
    ("算法验收", "analysis/algorithm_verification.json"),
    ("算法验收明细", "analysis/algorithm_verification.csv"),
    ("重跑记录", "retry_history.csv"),
    ("测量模式", "analysis/measurement_mode.json"),
)
RESERVED_NAMES = {"index.html", "run_overview.json", MARKER}


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _managed_directory(path: Path) -> bool:
    """Only replace a directory previously created by this exporter."""
    marker = path / MARKER
    if path.is_symlink() or not path.is_dir() or marker.is_symlink():
        return False
    try:
        return json.loads(marker.read_text(encoding="utf-8")) == IDENTITY
    except (OSError, ValueError):
        return False


def _check_outputs(directory: Path, archive: Path) -> None:
    if directory.is_symlink() or (directory.exists() and not _managed_directory(directory)):
        raise ValueError(f"Refusing to replace an unrecognized report directory: {directory}")
    if archive.is_symlink() or (archive.exists() and not archive.is_file()):
        raise ValueError(f"Refusing to replace a non-file report archive: {archive}")
    if archive.exists():
        try:
            with zipfile.ZipFile(archive) as stream:
                managed = json.loads(stream.read("report/" + MARKER).decode("utf-8")) == IDENTITY
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            managed = False
        if not managed:
            raise ValueError(f"Refusing to replace an unrecognized report archive: {archive}")


def _source_file(root: Path, value: str) -> Tuple[Path, Path]:
    """Return a contained diagnostic and its normalized bundle-relative name."""
    original = Path(value)
    candidate = Path(os.path.abspath(str(original if original.is_absolute() else root / original)))
    try:
        relative = candidate.relative_to(root)
        resolved = candidate.resolve(strict=True)
        resolved_relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("路径或软链接位于本次运行目录之外") from exc
    except (OSError, RuntimeError) as exc:
        raise ValueError("文件不存在、无法访问或软链接无效") from exc
    for name in (relative, resolved_relative):
        if not name.parts or name.parts[0] in {"report", "report.zip"}:
            raise ValueError("不包含已有报告包")
        if any(part.upper().startswith("PROF_") or part.lower() in {
                "profiling", "raw_profiling", "profiler_output", "mindstudio_profiler_output",
        } for part in name.parts[:-1]):
            raise ValueError("原始 profiling 数据不属于离线诊断包")
    if relative.as_posix() in RESERVED_NAMES:
        raise ValueError("文件名与报告生成文件冲突")
    if not resolved.is_file():
        raise ValueError("仅打包诊断文件，不打包目录")
    if relative.suffix.lower() not in DIAGNOSTIC_SUFFIXES or resolved.suffix.lower() not in DIAGNOSTIC_SUFFIXES:
        raise ValueError("仅打包日志、表格及文本元数据，不打包二进制文件")
    return resolved, relative


def export_bundle(report: dict, run_dir: Path, *, renderer: Callable) -> Tuple[Path, Path]:
    """Return ``(index.html, report.zip)`` after exporting a portable snapshot.

    ``renderer(report_copy, output_path)`` must write a standalone HTML file and
    express the provided artifact/log paths relative to that output file. The
    caller's report and source files are never changed. An existing ``report/``
    is replaced only when its marker identifies it as this tool's own output.
    """
    root = Path(run_dir).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f"Run directory is not a directory: {root}")
    destination, archive = root / "report", root / "report.zip"
    _check_outputs(destination, archive)
    snapshot = copy.deepcopy(report)
    snapshot.setdefault("issues", [])
    snapshot.setdefault("artifacts", [])
    snapshot["bundle"] = dict(schema_version=1, entrypoint="index.html", paths="relative_to_bundle",
                              contains_raw_profiling=False, rerun_command_context="original_remote_environment")
    with tempfile.TemporaryDirectory(prefix=".report-bundle-", dir=str(root)) as temporary:
        workspace = Path(temporary)
        staging = workspace / "report"
        staging.mkdir()
        _write_json(staging / MARKER, IDENTITY)
        copied = {}

        def copy_item(item: dict):
            value = item.get("path", "")
            if not isinstance(value, str) or not value:
                reason = "文件路径为空或格式无效"
            else:
                try:
                    source, relative = _source_file(root, value)
                    target = staging / relative
                    if relative not in copied:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, target)
                        copied[relative] = target
                    result = copy.deepcopy(item)
                    result["path"] = str(target)
                    return result
                except (OSError, ValueError) as exc:
                    reason = str(exc)
            issue = f"离线报告未打包证据「{item.get('label', '未知')}」（{value}）：{reason}；原始运行归档可继续排查。"
            if issue not in snapshot["issues"]:
                snapshot["issues"].append(issue)
            return None

        def copy_items(items):
            return [result for item in items if (result := copy_item(item)) is not None]

        snapshot["artifacts"] = copy_items(snapshot["artifacts"])
        for row in snapshot.get("rows", []):
            row["logs"] = copy_items(row.get("logs", []))
        for label, name in EXTRA_ARTIFACTS:
            source = root / name
            # lexists includes broken or external links, which should produce
            # a visible diagnostic rather than silently disappear.
            if os.path.lexists(source):
                item = copy_item(dict(label=label, path=str(source)))
                if item and not any(existing["path"] == item["path"] for existing in snapshot["artifacts"]):
                    snapshot["artifacts"].append(item)
        snapshot["artifacts"].append(dict(label="报告数据（JSON）", path=str(staging / "run_overview.json")))
        portable = copy.deepcopy(snapshot)
        for items in [portable["artifacts"], *(row["logs"] for row in portable.get("rows", []))]:
            for item in items:
                item["path"] = Path(item["path"]).relative_to(staging).as_posix()
        _write_json(staging / "run_overview.json", portable)
        renderer(snapshot, staging / "index.html")
        if not (staging / "index.html").is_file():
            raise ValueError("The report renderer did not create index.html")
        staged_archive = workspace / "report.zip"
        with zipfile.ZipFile(staged_archive, "w", compression=zipfile.ZIP_DEFLATED) as stream:
            for path in sorted(staging.rglob("*")):
                if path.is_symlink():
                    raise ValueError(f"Unexpected symlink in generated report bundle: {path}")
                if path.is_file():
                    stream.write(path, (Path("report") / path.relative_to(staging)).as_posix())
        # Keep the previous output intact until both new outputs have been
        # constructed. Only the positively identified managed directory moves.
        _check_outputs(destination, archive)
        previous = workspace / "previous-report"
        previous_archive = workspace / "previous-report.zip"
        if destination.exists():
            destination.rename(previous)
        try:
            if archive.exists():
                archive.rename(previous_archive)
            staging.rename(destination)
            staged_archive.replace(archive)
        except OSError:
            if destination.exists() and _managed_directory(destination):
                shutil.rmtree(destination)
            if previous.exists():
                previous.rename(destination)
            if previous_archive.exists():
                previous_archive.replace(archive)
            raise
    return destination / "index.html", archive
