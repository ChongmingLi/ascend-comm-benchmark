"""启动开销一阶估计（E2a 辅助，【设计建议（推理）】）。

方法：同一 size 下跑两个不同 loop_count 的整进程墙钟，
假设 wall(L) = init + L * t（线性），两点解出 init 与单次 t：

    t    = (w2 - w1) / (L2 - L1)
    init = w1 - L1 * t

适用前提：两次运行的 size、ranks、qp、模式完全一致；初始化与建链开销与 loop_count 无关。
若解出 init < 0，说明线性假设不成立，结果必须丢弃。
"""

from __future__ import annotations


def extrapolate_startup(loop_counts: list[int], wall_us: list[float]) -> dict:
    if len(loop_counts) != len(wall_us) or len(loop_counts) < 2:
        raise ValueError("need at least two (loop_count, wall_us) pairs")
    l1, l2 = int(loop_counts[0]), int(loop_counts[1])
    w1, w2 = float(wall_us[0]), float(wall_us[1])
    if l1 == l2:
        raise ValueError("loop counts must differ")
    per_op = (w2 - w1) / (l2 - l1)
    init = w1 - l1 * per_op
    return {
        "startup_us": init,
        "per_op_us": per_op,
        "valid": init >= 0 and per_op > 0,
        "assumption": "wall(L) = init + L * per_op（同一 size/ranks/qp/模式）",
        "note": "一阶估计；init<0 时线性假设不成立，必须丢弃",
    }