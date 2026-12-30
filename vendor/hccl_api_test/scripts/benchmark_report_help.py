"""Offline Chinese reading guide for benchmark summaries, without metric inference."""

from __future__ import annotations

import html
from benchmark_report_status import describe_row


def _entries(config: dict) -> list[tuple[tuple[str, ...], str, str, str]]:
    """Return applicable metric names, display label, definition and guidance."""
    engine = config.get("engine")
    aicpu = engine not in ("ccu_ms", "ccu_sched")
    ccu = engine != "aicpu_ts"
    entries = [
        (("hccl通信耗时(us)",), "HCCL 通信耗时（μs）",
         "来自 hccl_test 的 Rank 0 打屏统计，不是 Profiling Kernel 时长。",
         "同条件下越低表示该测量口径越快。与 API 比较前先确认下方的来源差异。"),
        (("hccl通信带宽(GB/s)", "api通信带宽(GB/s)"), "通信带宽（GB/s）",
         "HCCL 与 CCU API 取打屏带宽；AICPU API 按 CSV 数据量 ÷ 分段通信耗时 × 1e-3 计算。",
         "同一数据量下与耗时一起看。它是算法带宽，不是物理链路带宽；不同算子不能直接横比。"),
    ]
    if aicpu:
        entries.extend([
            (("api通信耗时(us)",), "AICPU API 通信耗时（μs）",
             "Profiling 中首个通信任务开始，到末个 CONDITION 结束；按 Rank × 正式轮求平均。",
             "定位通信阶段。HCCL 是 Rank 0 打屏，两者来源和边界不同，不能直接据此宣称端到端加速。"),
            (("api头开销(us)",), "AICPU API 头开销（μs）",
             "API Kernel 开始，到首个 CONDITION 开始。",
             "通信耗时稳定但总体慢时，查看这段准备开销是否变化。"),
            (("api展开耗时(us)",), "AICPU API 展开耗时（μs）",
             "首个 CONDITION 结束，到其后首个通信任务开始。",
             "用于定位运行时展开等待；不与 HCCL 提前展开阶段直接横比。comm_only 模式为 NA。"),
            (("api尾开销(us)",), "AICPU API 尾开销（μs）",
             "末个 CONDITION 结束，到 API Kernel 结束。",
             "用于观察通信完成后的收尾开销。"),
            (("api kernel耗时(us)",), "AICPU API Kernel 耗时（μs）",
             "每个样本的 Kernel 结束减开始，再按 Rank × 正式轮求平均。",
             "观察整个 Kernel 窗口；头、展开、通信、尾不含首个 CONDITION 自身，不应直接相加替代它。comm_only 模式为 NA。"),
        ])
    if ccu:
        entries.extend([
            (("api通信耗时(us)",), "CCU API 通信耗时（μs）",
             "有新版 prof_api.txt 打屏时取 Rank 0 内核 hccl.Wait 平均值；旧七列打屏取 ACL Event 平均值。",
             "先查 prof_api.txt 表头确认版本。CCU 硬件指令窗口不包含所有等待与拷贝，不能当完整通信耗时。"),
            (("api框架耗时(us)",), "CCU API 框架耗时（μs）",
             "打屏原 ACL Event 耗时减去新的 hccl.Wait 耗时；旧打屏可能无此项。",
             "作为两种计时边界的差值观察，不是独立阶段；负值不一定是故障，需核对打屏与计时边界。"),
            (("hccl loopgroup耗时(us)", "api loopgroup耗时(us)"), "CCU LoopGroup 耗时（μs）",
             "每个发起窗口内 LoopGroup 硬件事件的 duration 之和，再对正式样本求平均。",
             "观察 CCU 硬件任务变化；有并行事件时总和可能超过窗口长度，不与通信、框架耗时相加。"),
        ])
    entries.extend([
        (("hccl首通信任务启动偏差p95(us)", "api kernel启动偏差p95(us)"),
         "启动偏差 p95（μs）", "先逐轮计算 Rank 开始时间的最大差，再取这些差值的第 95 百分位。多机时取每轮最差节点内偏差。",
         "观察是否多轮都启动不齐；它不是调用耗时的 p95，也不是通信耗时。"),
        (("hccl首通信任务启动偏差max(us)", "api kernel启动偏差max(us)"),
         "启动偏差 max（μs）", "上述逐轮启动差的最大值。AICPU 的 HCCL 起点为首通信任务，API 起点为 Kernel 开始；CCU 按发起窗口或 API Kernel 开始。",
         "max 高而 p95 较低时，先查偶发启动不齐；两者都高时查持续启动不齐。结合重跑记录，不用固定通用阈值判断性能优劣。"),
    ])
    try:
        multi_node = int(config["ranks"]) > int(config["npus_per_node"])
    except (KeyError, TypeError, ValueError):
        multi_node = True
    if multi_node:
        entries.append((
            ("hccl跨节点首通信任务启动残差p95(us)", "hccl跨节点首通信任务启动残差max(us)",
             "api跨节点kernel启动残差p95(us)", "api跨节点kernel启动残差max(us)"),
            "跨节点启动残差 p95 / max（μs）", "用节点内 Rank 起点中位数代表节点，减去同次完整 MPI 批跑的有符号 Host 中位基线，再比较节点。",
            "用于观察节点间相对波动；固定时钟差已扣除，但时钟漂移仍会影响结果，不能恢复真实跨 Host 绝对启动差。"))
    entries.extend([
        (("NA", "空缺"), "NA / 空缺 / —", "NA 表示该模式不适用；空缺或 — 表示未测、缺失或无法解析，不是零。",
         "comm_only 的展开与 Kernel 耗时、HCCL 回退为 AICPU 时的 CCU 专属字段可为 NA；其他缺失先查 analysis.log 与解析审计。"),
        (("requested_algorithm", "actual_algorithm", "api算法", "hccl算法"), "请求算法 / 实际算法",
         "请求是配置意图；实际来自可归属到该数据点的算法日志。自动选择也应看实际算法。",
         "比较指定算法前确认实际命中，并保留日志证据；名称相似不足以证明命中。"),
        (("UNCONFIRMED", "FALLBACK", "MISMATCH", "performance_valid"), "算法确认 / 性能可用",
         "UNCONFIRMED 按具体原因区分算法未确认、执行记录待确认或性能完整性待确认；FALLBACK / MISMATCH 表示实际与请求不符。性能可用另按执行、完整指标和解析审计判断。",
         "性能可用不等于请求命中；回退结果属于实际算法。先补算法证据，不能把待确认当已命中。"),
    ])
    return entries


def metric_help(name: str, config: dict) -> str:
    """Plain text suitable for a tooltip; an unknown metric has no explanation."""
    matches = [(label, definition + " " + guidance)
               for names, label, definition, guidance in _entries(config) if name in names]
    return " / ".join(label + "：" + text if len(matches) > 1 else text
                      for label, text in matches)


def render_report_help(config: dict) -> str:
    """Return static self-contained HTML; escape all text, including metadata."""
    esc = lambda value: html.escape(str(value), quote=True)
    engine = config.get("engine", "未知")
    output = ['<details class="help"><summary>这份报告怎么读 / 指标说明</summary><div class="help-body"><ol>',
              '<li>先看“性能可用”，再看请求与实际算法是否确认一致；通过执行不等于算法命中。</li>',
              '<li>执行、性能、算法确认分别查看：批量模式无法逐点确认算法时，已有性能仍可能可用；完整性待确认则先补齐运行记录或解析审计。</li>',
              '<li>比较相同算子、dtype、数据量、Rank 数、引擎、同步方式和测量模式的通信耗时与带宽；记录软件版本与硬件拓扑，跨版本比较时只改变待比较版本。</li>',
              '<li>有差异再展开“全部指标”：分段帮助定位开销，启动偏差帮助判断是否启动不齐；点日志查看原因。</li></ol>',
              '<p>同一数据量下先看耗时，越低越快；带宽由同一数据量与耗时换算，越高越好，二者不是独立评分。</p>']
    if engine not in ("ccu_ms", "ccu_sched"):
        output.append('<p>分段是诊断窗口，不随意相加当端到端。AICPU API Profiling 跨 Rank 统计与 HCCL Rank 0 打屏口径不同。</p>')
    if engine not in ("aicpu_ts", "ccu_ms", "ccu_sched"):
        output.append('<p class="notice">引擎 ' + esc(engine) +
                      ' 的口径信息不完整；以下列出两类引擎，请先核对原始配置和打屏再使用指标。</p>')
    if config.get("measurement_mode") == "comm_only":
        output.append('<p class="notice">本轮为 comm_only：人为延迟 Commit，展开与 Kernel 耗时为 NA。打屏含人为延迟；本模式不证明与 HCCL 完全等价。</p>')
    output.append('<details class="metric-guide"><summary>指标字典：是什么、怎么用</summary><table><thead><tr><th>指标</th><th>是什么</th><th>如何使用 / 注意</th></tr></thead><tbody>')
    for _, label, definition, guidance in _entries(config):
        output.append('<tr><td>' + esc(label) + '</td><td>' + esc(definition) +
                      '</td><td>' + esc(guidance) + '</td></tr>')
    output.append('</tbody></table></details><p class="muted help-footnote">重跑命令需在原远程测试环境执行；下载电脑用于看报告。下载时保留整个 report 目录，日志链接才能继续使用。</p></div></details>')
    return "".join(output)


def row_guidance(row: dict, config: dict) -> str:
    """One conservative next step, based on evidence state rather than speed."""
    if row.get("status") == "NOT_RUN":
        return "此点尚未执行；先在原测试环境运行，现有空白不能用作性能比较。"
    if not row.get("performance_valid"):
        return describe_row(row)["next_step"] or "先查看证据中的运行日志、analysis.log 和解析审计，补齐执行或样本问题后再比较性能。"
    if row.get("algorithm_status") in ("FALLBACK", "MISMATCH"):
        return "当前性能属于实际算法；先查算法验收说明及日志，再判断是否需要按请求配置重跑。"
    if row.get("algorithm_status") == "UNCONFIRMED":
        return describe_row(row)["next_step"]
    if row.get("status") in ("ANOMALY", "RETRY_FAIL"):
        return "先看 p95 / max 启动偏差和重跑记录，确认启动不齐是否持续；偏差不是调用耗时。"
    if config.get("measurement_mode") == "comm_only":
        return "只与同为 comm_only 的有效点比较通信阶段；不要使用含人为延迟的打屏作端到端比较。"
    return "先与相同配置的有效点比较通信耗时与带宽；有差异再展开分段指标和启动偏差定位。"
