"""计时口径（L3）。

三层口径见 Distribution/cross-repo/02-measurement-standard.md §2：
- submit   ：只含提交动作，不含完成等待
- complete ：提交 + 完成确认（quiet/drain）
- e2e      ：host 侧墙钟
本模块把 complete 细分为三种实现形态，便于区分 quiet 的位置。
"""

from __future__ import annotations

SCOPE_SUBMIT = "submit"
SCOPE_COMPLETE_ASYNC = "complete_async"      # 全异步提交，仅窗口末尾一次 quiet
SCOPE_COMPLETE_SYNC = "complete_sync"        # 每次提交后立即 quiet
SCOPE_COMPLETE_BATCHED = "complete_batched"  # 按批 defer/submit + 每批 quiet
SCOPE_COMPLETE_COLLECTIVE = "complete_collective"  # 集合通信单次调用耗时（含框架内部同步）
SCOPE_STARTUP_SEGMENT = "startup_segment"    # 启动/框架开销分段（头开销、展开、尾开销、kernel 等）
SCOPE_E2E_PROCESS = "e2e_process"            # 整个进程墙钟（含 init/建链/warmup/全部数据点）

SCOPE_DESCRIPTIONS = {
    SCOPE_SUBMIT: "只含接口下发（提交），quiet 在窗口外",
    SCOPE_COMPLETE_ASYNC: "loop_count 次提交 + 窗口末尾一次 quiet",
    SCOPE_COMPLETE_SYNC: "每次提交后立即 quiet（等价同步提交）",
    SCOPE_COMPLETE_BATCHED: "按批 defer/submit，每批后 quiet",
    SCOPE_COMPLETE_COLLECTIVE: "集合通信单次调用耗时（含框架内部同步），来自上游 profiling 分段",
    SCOPE_STARTUP_SEGMENT: "启动/框架开销分段（api 头开销、展开、尾开销、kernel 等），非端到端时延",
    SCOPE_E2E_PROCESS: "host 侧整进程墙钟，含初始化/建链/warmup/全部数据点；不可与 per-op 口径横比",
}

VALID_SCOPES = frozenset(SCOPE_DESCRIPTIONS)

# 口径族：用于判断两条记录是否可横比
SCOPE_FAMILY = {
    SCOPE_SUBMIT: "submit",
    SCOPE_COMPLETE_ASYNC: "complete",
    SCOPE_COMPLETE_SYNC: "complete",
    SCOPE_COMPLETE_BATCHED: "complete",
    SCOPE_COMPLETE_COLLECTIVE: "complete",
    SCOPE_STARTUP_SEGMENT: "startup",
    SCOPE_E2E_PROCESS: "e2e",
}


def validate_scope(scope: str) -> str:
    if scope not in VALID_SCOPES:
        raise ValueError(f"unknown timing scope {scope!r}; valid={sorted(VALID_SCOPES)}")
    return scope


def comparable(scope_a: str, scope_b: str) -> bool:
    """同族且同单位才可横比；e2e_process 与 per-op 永不可比。"""
    validate_scope(scope_a)
    validate_scope(scope_b)
    if scope_a == scope_b:
        return True
    return (
        SCOPE_FAMILY[scope_a] == SCOPE_FAMILY[scope_b]
        and SCOPE_FAMILY[scope_a] != "e2e"
    )