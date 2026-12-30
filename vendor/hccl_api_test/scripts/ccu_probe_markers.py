"""Seven KFC probe signatures emitted by the instrumented MC2 server."""

PROBE_GAPS = (
    (4, 3, 1, 1, 2, 3, 3),  # Algorithm start.
    (4, 3, 1, 1, 3, 3, 2),  # Algorithm end.
    (4, 3, 1, 2, 1, 3, 3),  # Queue head start.
    (4, 3, 1, 2, 3, 3, 1),  # Queue head end.
    (4, 3, 1, 3, 3, 1, 2),  # Parameter load start.
    (4, 3, 1, 3, 3, 2, 1),  # Turn-end signal complete.
    (4, 3, 2, 1, 1, 3, 3),  # Queue end.
)
PROBE_KINDS = {gaps: kind for kind, gaps in enumerate(PROBE_GAPS)}

# Shared CSV contract; retry decisions must use the analyzer's exact fields.
API_PROBE_COLUMNS = (
    ("api_algorithm_us", "api纯算法耗时(us)"),
    ("api_kfc_head_us", "api KFC head耗时(us)"),
    ("api_kfc_load_us", "api KFC 参数加载及判定耗时(us)"),
    ("api_kfc_signal_us", "api KFC 完成信号段耗时(us)"),
    ("api_kfc_tail_us", "api KFC 队列收尾耗时(us)"),
)
API_PROBE_COVERAGE_HEADERS = (
    "api探针完整样本数(卡×轮)", "api探针预期样本数(卡×轮)", "api探针完整率(%)",
)


def find_probes(waits):
    """Return (kind, first Record start, last Wait end) on one mission lane."""
    waits = sorted(waits, key=lambda wait: (wait[1], wait[0]))
    marks = []
    for index in range(len(waits) - 7):
        block = waits[index:index + 8]
        deltas = tuple(b[0] - a[0] for a, b in zip(block, block[1:]))
        kind = PROBE_KINDS.get(deltas)
        if kind is not None:
            marks.append((kind, block[0][1], block[-1][2]))
    return marks
