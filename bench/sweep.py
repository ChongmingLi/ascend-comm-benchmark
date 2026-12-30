"""规模档位生成（L1）。

规则来源（【事实】，本模块按同规则重新实现，不复制源仓代码）：
- hccl_api_test/scripts/analyze_hccl_api_profiling.py:932-935  align_endpoint
- hccl_api_test/scripts/analyze_hccl_api_profiling.py:938-963  generate_data_sizes
- 同文件 :143-144  BUF_ALIGN_SIZE = 512 / BUF_ALIGN_LINE = 16 MiB
- 同文件 :205      ALIGN_OPERATORS

本项目补充（【规范】，见 Distribution/cross-repo/05-experiment-matrix.md §2）：
- 主档位 2^k（k=3..28）
- 必测对齐点：16 B / 512 B / 4 KiB / 16 MiB / 256 MB
"""

from __future__ import annotations

BUF_ALIGN_SIZE = 512
BUF_ALIGN_LINE = 16 * 1024 * 1024
ALIGN_OPERATORS = frozenset(
    {"AllGather", "ReduceScatter", "AllToAll", "AllToAllV", "AllToAllVWrite"}
)

# 必测对齐点（单位：字节）
DEFAULT_EXTRA_POINTS = (16, 512, 4096, 16 * 1024 * 1024, 256 * 1024 * 1024)

SOURCE = (
    "hccl_api_test/scripts/analyze_hccl_api_profiling.py:143-144,205,932-963"
)


def align_endpoint(value: int, ranks: int) -> int:
    """端点对齐：value 先不小于 ranks；> 16 MiB 时按 ranks*512 对齐，否则按 ranks 对齐。"""
    if ranks <= 0:
        raise ValueError("ranks must be positive")
    value = max(value, ranks)
    alignment = ranks * BUF_ALIGN_SIZE if value > BUF_ALIGN_LINE else ranks
    return (value // alignment) * alignment


def generate_data_sizes(
    min_bytes: int, max_bytes: int, factor: float, operator: str, ranks: int
) -> list[int]:
    """按 factor 倍增生成档位；集合通信算子先做端点对齐。"""
    if max_bytes < min_bytes:
        raise ValueError("max_bytes must be >= min_bytes")
    if operator in ALIGN_OPERATORS:
        min_bytes = align_endpoint(min_bytes, ranks)
        max_bytes = align_endpoint(max_bytes, ranks)
    if min_bytes <= 0 or max_bytes <= 0:
        raise ValueError("aligned min/max must remain positive")
    sizes: list[int] = []
    current = min_bytes
    while current <= max_bytes:
        sizes.append(current)
        next_value = int(current * factor)
        if next_value <= current:
            raise ValueError(f"factor does not advance at {current} bytes")
        current = next_value
    return sizes


def exponent_ladder(kmin: int, kmax: int) -> list[int]:
    """2^k 档位（kmin..kmax 闭区间）。"""
    if kmin < 0 or kmax < kmin:
        raise ValueError("invalid exponent range")
    return [1 << k for k in range(kmin, kmax + 1)]


def is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def size_to_exponent(size: int) -> int:
    """把字节数转成 2 的幂指数；非 2 的幂时抛错（UDMA perftest 只接受 -e 幂数）。"""
    if not is_power_of_two(size):
        raise ValueError(f"size {size} is not a power of two")
    return size.bit_length() - 1


def build_size_ladder(
    min_bytes: int,
    max_bytes: int,
    factor: float,
    operator: str,
    ranks: int,
    extra_points: tuple[int, ...] = DEFAULT_EXTRA_POINTS,
    include_extra: bool = True,
) -> list[int]:
    """主档位 + 必测对齐点，去重并升序。"""
    sizes = set(generate_data_sizes(min_bytes, max_bytes, factor, operator, ranks))
    if include_extra:
        for point in extra_points:
            if min_bytes <= point <= max_bytes:
                sizes.add(point)
    return sorted(sizes)