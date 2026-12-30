"""命令行入口。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .audit import audit_records, audit_summary
from .cases import load_config
from .report import write_report
from .runner import load_run, plan, run


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bench", description="通算融合通信性能 benchmark（P0）")
    sub = parser.add_subparsers(dest="command", required=True)

    p_native = sub.add_parser("p0", help="多卡原生采样的计划、运行、校验与回放")
    p_native.add_argument("args", nargs=argparse.REMAINDER)

    p_plan = sub.add_parser("plan", help="展开并打印 case 列表")
    p_plan.add_argument("--config", required=True)

    p_run = sub.add_parser("run", help="执行一次 run")
    p_run.add_argument("--config", required=True)
    p_run.add_argument("--adapter", default=None)
    p_run.add_argument("--runs-root", default="runs")
    p_run.add_argument("--dry-run", action="store_true")

    p_report = sub.add_parser("report", help="对已有 run 重新生成报告")
    p_report.add_argument("--run-dir", required=True)

    p_ingest = sub.add_parser("ingest", help="摄取 hccl_api_test 上板结果")
    p_ingest.add_argument("--run-dir", required=True)
    p_ingest.add_argument("--out-dir", required=True)
    p_ingest.add_argument("--run-id", default=None)
    p_ingest.add_argument("--engine", default=None)
    p_ingest.add_argument("--path-label", default=None)

    p_ingest_udma = sub.add_parser("ingest-udma", help="摄取 UDMA perftest 远程扫描结果")
    p_ingest_udma.add_argument("--run-dir", required=True)
    p_ingest_udma.add_argument("--out-dir", required=True)
    p_ingest_udma.add_argument("--run-id", default=None)

    p_table = sub.add_parser("table", help="打印报告表格（集合通信曲线 / 启动分段）")
    p_table.add_argument("--run-dir", required=True)
    p_table.add_argument("--kind", choices=["collective", "startup", "startup-summary", "compact", "compare"],
                         default="collective")
    p_table.add_argument("--sizes", default=None,
                         help="逗号分隔的字节数过滤（仅 compare 生效）")

    p_audit = sub.add_parser("audit", help="对已有 run 重新审计")
    p_audit.add_argument("--run-dir", required=True)

    args = parser.parse_args(argv)

    if args.command == "p0":
        from .p0_runner import main as p0_main
        return p0_main(args.args)

    if args.command == "plan":
        config = load_config(args.config)
        cases = plan(config)
        print(json.dumps({
            "cases": len(cases),
            "first": [c.case_id for c in cases[:5]],
            "last": [c.case_id for c in cases[-5:]],
        }, ensure_ascii=False, indent=2))
        return 0

    if args.command == "run":
        config = load_config(args.config)
        result = run(
            config,
            runs_root=Path(args.runs_root),
            adapter_name=args.adapter,
            dry_run=args.dry_run,
        )
        manifest, records = load_run(result.run_dir) if not args.dry_run else (result.manifest, [])
        summary = write_report(result.run_dir, manifest, records) if not args.dry_run else {}
        print(json.dumps({
            "run_dir": str(result.run_dir),
            "records": len(result.records),
            "skipped": len(result.skipped),
            "violations": result.violations,
            "mock_data": summary.get("mock_data"),
        }, ensure_ascii=False, indent=2))
        return 0 if result.ok else 1

    if args.command == "report":
        manifest, records = load_run(Path(args.run_dir))
        summary = write_report(Path(args.run_dir), manifest, records)
        print(json.dumps({"rows": summary["rows"], "curves": len(summary["curves"]),
                          "mock_data": summary["mock_data"]}, ensure_ascii=False, indent=2))
        return 0

    if args.command == "ingest":
        from .ingest_hccl import ingest

        summary = ingest(
            Path(args.run_dir), Path(args.out_dir),
            run_id=args.run_id, engine=args.engine, path_label=args.path_label,
        )
        print(json.dumps({
            "records": summary["records"], "rows": summary["rows"],
            "curves": len(summary["curves"]), "violations": summary["violations"],
        }, ensure_ascii=False, indent=2))
        return 0 if not summary["violations"] else 1

    if args.command == "ingest-udma":
        from .ingest_udma import ingest as ingest_udma

        summary = ingest_udma(Path(args.run_dir), Path(args.out_dir), run_id=args.run_id)
        print(json.dumps({
            "records": summary["records"], "rows": summary["rows"],
            "curves": len(summary["curves"]), "violations": summary["violations"],
        }, ensure_ascii=False, indent=2))
        return 0 if not summary["violations"] else 1

    if args.command == "table":
        from .tables import (
            collective_table, compact_summary, compare_paths, startup_summary, startup_table,
        )

        sizes = {int(s) for s in args.sizes.split(",")} if args.sizes else None
        if args.kind == "compare":
            print(compare_paths(Path(args.run_dir), sizes=sizes))
            return 0
        printer = {
            "collective": collective_table,
            "startup": startup_table,
            "startup-summary": startup_summary,
            "compact": compact_summary,
        }[args.kind]
        print(printer(Path(args.run_dir)))
        return 0

    if args.command == "audit":
        manifest, records = load_run(Path(args.run_dir))
        skipped = {k: v.split("skipped:", 1)[1] for k, v in manifest.case_status.items()
                   if str(v).startswith("skipped:")}
        violations = audit_records(records, manifest.planned_cases, skipped)
        print(json.dumps({"violations": violations, "summary": audit_summary(records)},
                         ensure_ascii=False, indent=2))
        return 0 if not violations else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
