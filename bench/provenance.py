"""环境与基线层（L0）：provenance 采集。"""

from __future__ import annotations

import platform
import socket
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def git_commit(repo: str | Path) -> str | None:
    """读取仓库 HEAD commit；不可用时返回 None（不伪造）。"""
    try:
        out = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() or None


def collect_provenance(repos: dict[str, str] | None = None) -> dict:
    """采集主机/解释器/时间与相关仓库 commit。"""
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "repos": {
            name: {"path": str(path), "head": git_commit(path)}
            for name, path in (repos or {}).items()
        },
    }