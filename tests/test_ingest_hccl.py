import json
import tempfile
import unittest
from pathlib import Path

from bench.ingest_hccl import (
    UPSTREAM_STATS_POLICY,
    find_summary_csv,
    ingest,
    read_csv_rows,
    to_measurements,
)
from bench.timing import SCOPE_COMPLETE_COLLECTIVE, SCOPE_STARTUP_SEGMENT

HEADER = (
    "算子类型,数据类型,数据量,卡数,"
    "hccl通信耗时(us),hccl通信带宽(GB/s),hccl首通信任务启动偏差p95(us),hccl首通信任务启动偏差max(us),"
    "api头开销(us),api展开耗时(us),api通信耗时(us),api通信带宽(GB/s),api尾开销(us),"
    "api kernel耗时(us),api kernel启动偏差p95(us),api kernel启动偏差max(us),api算法"
)

ROW_FULL = (
    "AllGather,fp16,4096,4,"
    "12.5,0.32,10.0,20.0,"
    "9.94,22.90,13.96,0.293,3.17,1774.15,10126.0,23319.5,InsAllGatherMesh1D"
)

ROW_API_ONLY = (
    "AllReduce,fp16,8192,4,"
    ",,,,"
    "9.70,22.69,15.12,0.541,3.01,60.59,81.29,453.36,InsAllReduceMesh1D"
)


class ParseTest(unittest.TestCase):
    def test_read_bom_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "s.csv"
            path.write_text("\ufeff" + HEADER + "\n" + ROW_FULL + "\n", encoding="utf-8")
            rows = read_csv_rows(path)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["算子类型"], "AllGather")
        self.assertEqual(rows[0]["数据量"], "4096")

    def test_measurements_for_full_row(self):
        rows = [dict(zip(HEADER.split(","), ROW_FULL.split(",")))]
        out = to_measurements(rows, engine="aicpu_ts", path_label="MC2-aicpu_ts",
                              evidence_uri="mem")
        variants = {(m.timing_scope, m.variant) for m in out}
        self.assertIn((SCOPE_COMPLETE_COLLECTIVE, "api_comm"), variants)
        self.assertIn((SCOPE_COMPLETE_COLLECTIVE, "hccl_comm"), variants)
        for seg in ("api_head", "api_expand", "api_tail", "api_kernel"):
            self.assertIn((SCOPE_STARTUP_SEGMENT, seg), variants)

        api_comm = next(m for m in out if m.variant == "api_comm")
        self.assertAlmostEqual(api_comm.latency_us, 13.96)
        self.assertEqual(api_comm.payload_bytes, 4096)
        self.assertEqual(api_comm.ranks, 4)
        self.assertAlmostEqual(api_comm.extra["upstream_bandwidth_GBps"], 0.293)
        self.assertAlmostEqual(api_comm.extra["api_kernel_skew_max_us"], 23319.5)
        self.assertEqual(api_comm.extra["upstream_algorithm"], "InsAllGatherMesh1D")

        hccl = next(m for m in out if m.variant == "hccl_comm")
        self.assertEqual(hccl.path, "HCCL")
        self.assertEqual(hccl.engine, "HCCL")
        self.assertAlmostEqual(hccl.latency_us, 12.5)

        seg = next(m for m in out if m.variant == "api_head")
        self.assertEqual(seg.payload_bytes, 0)
        self.assertEqual(seg.latency_unit, "per_op")

    def test_api_only_row_has_no_hccl(self):
        rows = [dict(zip(HEADER.split(","), ROW_API_ONLY.split(",")))]
        out = to_measurements(rows, engine="ccu_sched", path_label="MC2-ccu_sched",
                              evidence_uri="mem")
        self.assertFalse(any(m.variant == "hccl_comm" for m in out))
        self.assertTrue(any(m.variant == "api_comm" for m in out))

    def test_incomplete_row_skipped(self):
        rows = [{"算子类型": "AllGather", "数据类型": "fp16", "数据量": "", "卡数": "4"}]
        out = to_measurements(rows, engine="x", path_label="y", evidence_uri="mem")
        self.assertEqual(out, [])


class IngestTest(unittest.TestCase):
    def _run_dir(self, tmp: str) -> Path:
        run_dir = Path(tmp) / "benchmark_20261224_203609"
        (run_dir / "analysis").mkdir(parents=True)
        (run_dir / "analysis" / "summary.csv").write_text(
            "\ufeff" + HEADER + "\n" + ROW_FULL + "\n" + ROW_API_ONLY + "\n", encoding="utf-8"
        )
        (run_dir / "run_metadata.json").write_text(
            json.dumps({"engine": "aicpu_ts", "mode": "api", "ranks": 4,
                        "min_bytes": 4096, "max_bytes": 1048576}),
            encoding="utf-8",
        )
        return run_dir

    def test_find_summary_csv_prefers_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._run_dir(tmp)
            self.assertEqual(find_summary_csv(run_dir).name, "summary.csv")

    def test_ingest_writes_records_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self._run_dir(tmp)
            out_dir = Path(tmp) / "ingested"
            summary = ingest(run_dir, out_dir)
            self.assertEqual(summary["violations"], [])
            self.assertGreater(summary["records"], 0)
            self.assertFalse(summary["mock_data"])
            self.assertTrue((out_dir / "records.jsonl").exists())
            self.assertTrue((out_dir / "report.md").exists())
            self.assertTrue((out_dir / "summary.json").exists())

            records = [json.loads(l) for l in
                       (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if l]
            self.assertTrue(all(r["stats_policy"] == UPSTREAM_STATS_POLICY for r in records))
            self.assertTrue(any(r["timing_scope"] == SCOPE_STARTUP_SEGMENT for r in records))
            report_md = (out_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("启动/框架开销分段", report_md)


if __name__ == "__main__":
    unittest.main()