"""统计规则（L5）。

内点规则 median_5x_min5_v1（【事实】）：
- hccl_api_test/scripts/inlier_statistics.py:16-80
- hccl_api_test/common/inlier_statistics.h:33-62
分位规则 nearest-rank（【事实】）：
- hccl_api_test/perf_acceptance/aicpu/scripts/analyze.py:20-22
  ordered[max(0, ceil(n*p/100) - 1)]
"""

from __future__ import annotations

import math
from dataclasses import dataclass

POLICY = "median_5x_min5_v1"
SOURCE = (
    "hccl_api_test/scripts/inlier_statistics.py:16-80; "
    "hccl_api_test/common/inlier_statistics.h:33-62; "
    "hccl_api_test/perf_acceptance/aicpu/scripts/analyze.py:20-22"
)


@dataclass(frozen=True)
class InlierSummary:
    policy: str
    sample_count: int
    retained_count: int
    excluded_count: int
    raw_mean: float | None
    mean: float | None
    median: float | None
    threshold: float | None
    retained_indices: tuple[int, ...]
    reason: str

    def as_dict(self) -> dict:
        return {
            "policy": self.policy,
            "sample_count": self.sample_count,
            "retained_count": self.retained_count,
            "excluded_count": self.excluded_count,
            "raw_mean": self.raw_mean,
            "mean": self.mean,
            "median": self.median,
            "threshold": self.threshold,
            "retained_indices": list(self.retained_indices),
            "reason": self.reason,
        }


def summarize_inliers(values) -> InlierSummary:
    """median_5x_min5_v1：样本 >=5 且中位数 >0 时，剔除 > 5x 中位数的样本。"""
    numbers = [float(v) for v in values]
    if any(not math.isfinite(v) for v in numbers):
        raise ValueError("timing samples must be finite")
    count = len(numbers)
    if count == 0:
        return InlierSummary(POLICY, 0, 0, 0, None, None, None, None, (), "no_samples")

    ordered = sorted(numbers)
    middle = count // 2
    median = (
        ordered[middle]
        if count % 2
        else (ordered[middle - 1] + ordered[middle]) / 2
    )
    enabled = count >= 5 and median > 0
    indices = tuple(
        index
        for index, value in enumerate(numbers)
        if not enabled or value <= median * 5
    )
    raw_mean = sum(numbers) / count
    mean = (
        raw_mean
        if len(indices) == count
        else sum(numbers[i] for i in indices) / len(indices)
    )
    if not math.isfinite(mean) or not math.isfinite(raw_mean):
        raise ValueError("timing mean is not finite")
    threshold = median * 5 if enabled else None
    if count < 5:
        reason = "fewer_than_five"
    elif median <= 0:
        reason = "nonpositive_median"
    else:
        reason = "median_5x"
    return InlierSummary(
        POLICY,
        count,
        len(indices),
        count - len(indices),
        raw_mean,
        mean,
        median,
        threshold,
        indices,
        reason,
    )


def percentile_nearest_rank(values, percent: float) -> float:
    """nearest-rank 分位：ordered[max(0, ceil(n*p/100) - 1)]。"""
    ordered = sorted(float(v) for v in values)
    if not ordered:
        raise ValueError("no samples")
    index = max(0, math.ceil(len(ordered) * percent / 100) - 1)
    return ordered[index]


def summarize_latency(values) -> dict:
    """时延汇总：min / median / p95 / p99 + 内点统计。"""
    numbers = [float(v) for v in values]
    if not numbers:
        raise ValueError("no samples")
    inlier = summarize_inliers(numbers)
    return {
        "min": min(numbers),
        "max": max(numbers),
        "median": inlier.median,
        "p95": percentile_nearest_rank(numbers, 95),
        "p99": percentile_nearest_rank(numbers, 99),
        "inlier": inlier.as_dict(),
    }