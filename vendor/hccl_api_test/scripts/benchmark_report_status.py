"""Explain execution, performance completeness and algorithm evidence separately."""


def describe_row(row):
    valid = bool(row.get("performance_valid"))
    status = row.get("status", "UNCONFIRMED")
    case = row.get("case_status", "")
    if case == "PASS" or valid:
        execution = "完成"
    elif status == "TIMEOUT":
        execution = "批次超时" if row.get("observation_scope") == "case_range" else "超时"
    elif status == "NOT_RUN":
        execution = "未执行"
    elif case and case != "PASS":
        execution = "执行/采集失败"
    else:
        execution = "记录待核对"

    algorithm_status = row.get("algorithm_status", "NOT_COLLECTED")
    requested = bool(row.get("requested_algorithm"))
    reason = row.get("algorithm_reason", "")
    algorithm = {"CONFIRMED": "指定配置已确认", "MATCHED": "内部名称一致（仅名称核对）",
                 "FALLBACK": "已回退", "MISMATCH": "与请求不符",
                 "OBSERVED": "已采集实际执行器", "NOT_COLLECTED": "未采集"}.get(algorithm_status, "算法待确认")
    explanation, next_step = reason, ""
    if algorithm_status == "UNCONFIRMED":
        algorithm = "指定算法待确认" if requested else "实际算法未确认"
        next_step = ("性能可用，" if valid else "") + (
            "指定算法尚未确认；查看该点算法验收说明和对应 Rank 日志。" if requested else
            "实际算法尚未确认；检查该点的算法日志及解析结果后，再进行算法性能比较。")
        if "Multi-size case logs cannot prove per-size" in reason:
            algorithm = "批量模式下未逐点确认"
            explanation = "本次一个 MPI 批次覆盖多个数据量，现有日志无法证明每个数据点都命中指定配置。"
            next_step = "需要逐点确认时，在原测试环境使用 --batch-mode 0；仍需该点全部 Rank 的配置映射和最终执行日志。补充批量日志不一定能解决逐点归属问题。"
        elif reason.startswith("Run contains retries;"):
            algorithm = "重跑批次尚未关联"
            explanation = "本轮包含重跑，当前算法验收尚未证明日志属于最终采用的性能批次。"
            next_step = "先核对重跑记录及最终采用的批次；需要独立验证时使用报告中的单点重跑命令。"
        elif "Only explicit mpi sync" in reason:
            algorithm = "当前同步方式下未确认"
            explanation = "当前验收仅能对 MPI 同步下的独立单点日志进行明确归属。"
            next_step = "需要独立验证时使用 --sync mpi --batch-mode 0，并保留完整日志；不同同步方式的验证结果需单独记录。"
        elif "Single-rank bypass" in reason:
            algorithm = "单 Rank 旁路，无法确认集合算法"
            explanation = "单 Rank 调用可能走旁路，现有记录无法证明执行了集合通信算法。"
            next_step = "需要验证集合算法时，使用至少两个 Rank，在支持的拓扑下保留完整 SDK 日志。"
        elif "lacks a unique SDK external-to-executor mapping" in reason or "External config needs SDK mapping evidence" in reason:
            algorithm = "缺少配置到执行器的映射证据"
            explanation = "已有实际执行器名称，但缺少将请求配置唯一对应到该执行器的 SDK 日志证据。"
            next_step = "查看对应数据点全部 Rank 的配置解析和最终执行日志；仅名称相似或候选列表一致不足以确认命中。"
        elif not row.get("actual_algorithm"):
            algorithm = "实际算法未采集到"
            explanation = "性能表未解析到该点的实际算法。" + ("指定配置是否命中尚不能确认。" if requested else "本轮使用自动选算。")
        elif reason.startswith("Incomplete rank evidence:"):
            algorithm = "Rank 日志不完整"
            explanation = "算法验收缺少部分 Rank 的证据：" + reason.split(":", 1)[1].strip()
            next_step = "检查该用例所有 Rank 的 plog 和 rank_manifests 是否完整，再重新核对算法。"
        elif reason.startswith("No SDK process logs"):
            algorithm = "缺少 SDK 算法日志"
            explanation = "未找到可归属到本次用例的 SDK 进程日志。"
            next_step = "检查用例归档中的 plog 和 Rank 对应记录；保留正式性能与额外日志验证批次各自的结果。"

    label = ""
    if status == "UNCONFIRMED":
        label = algorithm if valid else ("执行记录待确认" if execution == "记录待核对" else "性能完整性待确认")
    if not valid:
        next_step = {
            "NOT_RUN": "此点尚未执行；在原测试环境执行单点重跑命令后再比较性能。",
            "TIMEOUT": "先查看该批次用例输出和设备日志，定位最后完成的数据量；必要时缩小为单点复测，批次超时不能证明每一档均已执行。",
            "FAILED": "先查看用例输出和用例状态，按执行或采集失败的具体原因处理，再重跑受影响用例。",
            "PARSE_FAIL": "先查看 analysis.log、缺失字段和解析审计，确认原始采集是否完整，再决定重新解析或重跑。",
            "UNCONFIRMED": "先核对运行记录和解析审计，补齐最终采用批次的完整性证据后再比较性能。",
        }.get(status, next_step)
    performance = "可用" if valid else ("无结果" if status == "NOT_RUN" else "待核对" if status == "UNCONFIRMED" else "不可用")
    return dict(label=label, execution=execution, performance=performance,
                algorithm=algorithm, explanation=explanation, next_step=next_step)
