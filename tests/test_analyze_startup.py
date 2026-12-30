import unittest

from bench.analyze import aggregate, detect_knee, op_family, peak_mode
from bench.collect import Measurement
from bench.startup import extrapolate_startup
from bench.timing import SCOPE_COMPLETE_ASYNC, SCOPE_E2E_PROCESS, SCOPE_SUBMIT


def _record(size, latency, scope=SCOPE_COMPLETE_ASYNC, variant="bw_batch0", round_index=0):
    m = Measurement(
        case_id=f"UDMA-put-float-r2-qp1-s{size}",
        path="UDMA", engine="UDMA", op="put", dtype="float",
        size_bytes=size, ranks=2, topology="p2p", qp_count=1,
        timing_scope=scope, latency_unit="per_op" if scope != SCOPE_E2E_PROCESS else "process",
        latency_us=latency, payload_bytes=size if scope != SCOPE_E2E_PROCESS else 0,
        variant=variant, correctness="pass", clock_source="unit_test",
        evidence_uri="mem", round_index=round_index,
    )
    return m.to_record("run-1")


class OpFamilyTest(unittest.TestCase):
    def test_p2p_family(self):
        self.assertEqual(op_family("put"), "P2P")
        self.assertEqual(peak_mode("put"), "p2p")

    def test_collective_family(self):
        self.assertEqual(op_family("AllReduce"), "AllReduce")
        self.assertEqual(peak_mode("AllReduce"), "collective_8pe")


class AggregateTest(unittest.TestCase):
    def test_groups_and_metrics(self):
        records = []
        for round_index in range(3):
            records.append(_record(1024, 10.0 + round_index, round_index=round_index))
            records.append(_record(1048576, 100.0 + round_index, round_index=round_index))
        rows = aggregate(records, outer_warmup_rounds=0)
        self.assertEqual(len(rows), 2)
        small = next(r for r in rows if r["size_bytes"] == 1024)
        self.assertEqual(small["rounds"], 3)
        self.assertAlmostEqual(small["latency_min_us"], 10.0)
        self.assertAlmostEqual(small["bus_factor"], 1.0)
        self.assertAlmostEqual(small["peak_bandwidth_GBps"], 28.0)
        self.assertIsNotNone(small["algo_bandwidth_GBps"])
        self.assertIsNotNone(small["bandwidth_utilization_pct"])

    def test_outer_warmup_excluded(self):
        records = [_record(1024, 999.0, round_index=0), _record(1024, 10.0, round_index=1)]
        rows = aggregate(records, outer_warmup_rounds=1)
        self.assertEqual(rows[0]["rounds"], 1)
        self.assertAlmostEqual(rows[0]["latency_min_us"], 10.0)

    def test_e2e_process_has_no_bandwidth(self):
        rows = aggregate([_record(1024, 50000.0, scope=SCOPE_E2E_PROCESS, variant="process")])
        self.assertIsNone(rows[0]["algo_bandwidth_GBps"])
        self.assertEqual(rows[0]["latency_unit"], "process")

    def test_submit_scope_kept_separate(self):
        records = [
            _record(1024, 10.0, scope=SCOPE_COMPLETE_ASYNC),
            _record(1024, 1.0, scope=SCOPE_SUBMIT, variant="plain"),
        ]
        rows = aggregate(records)
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["timing_scope"] for r in rows},
                         {SCOPE_COMPLETE_ASYNC, SCOPE_SUBMIT})


class CollectiveClassificationTest(unittest.TestCase):
    def test_alltoallv_is_collective(self):
        self.assertEqual(op_family("AllToAllV"), "AllToAllV")
        self.assertEqual(peak_mode("AllToAllV"), "collective_8pe")

    def test_alltoallv_peak_scales(self):
        from bench.analyze import peak_gbps

        value, source = peak_gbps("AllToAllV", 4)
        self.assertAlmostEqual(value, 84.0)
        self.assertIn("n=4", source)


class PeakScalingTest(unittest.TestCase):
    def test_collective_peak_scales_with_ranks(self):
        from bench.metrics import collective_peak_gbps

        self.assertAlmostEqual(collective_peak_gbps(8), 196.0)
        self.assertAlmostEqual(collective_peak_gbps(4), 84.0)
        self.assertAlmostEqual(collective_peak_gbps(2), 28.0)
        with self.assertRaises(ValueError):
            collective_peak_gbps(1)

    def test_peak_gbps_source(self):
        from bench.analyze import peak_gbps

        value, source = peak_gbps("put", 4)
        self.assertAlmostEqual(value, 28.0)
        self.assertIn("p2p", source)
        value, source = peak_gbps("AllReduce", 4)
        self.assertAlmostEqual(value, 84.0)
        self.assertIn("n=4", source)

    def test_aggregate_uses_scaled_peak(self):
        rows = aggregate([_record(1024, 10.0)])
        self.assertAlmostEqual(rows[0]["peak_bandwidth_GBps"], 28.0)
        self.assertIn("p2p", rows[0]["peak_source"])


class KneeTest(unittest.TestCase):
    def test_detects_knee_and_saturation(self):
        points = []
        for size, latency in [(8, 3.0), (1024, 3.1), (65536, 6.5), (1048576, 60.0)]:
            row = {
                "size_bytes": size, "latency_unit": "per_op",
                "timing_scope": "complete_collective",
                "latency_inlier_mean_us": latency,
                "algo_bandwidth_GBps": size / (latency * 1e-6) / 1e9,
            }
            points.append(row)
        knee = detect_knee(points)
        self.assertEqual(knee["latency_knee_bytes"], 65536)   # 首次 >= 2x 最小值
        self.assertIsNotNone(knee["saturation_bytes"])
        self.assertIn("启发式", knee["definitions"]["status"])

    def test_startup_segments_excluded(self):
        points = [{
            "size_bytes": 1024, "latency_unit": "per_op",
            "timing_scope": "startup_segment", "variant": "api_head",
            "latency_inlier_mean_us": 10.0, "algo_bandwidth_GBps": None,
        }, {
            "size_bytes": 2048, "latency_unit": "per_op",
            "timing_scope": "startup_segment", "variant": "api_head",
            "latency_inlier_mean_us": 30.0, "algo_bandwidth_GBps": None,
        }]
        knee = detect_knee(points)
        self.assertIsNone(knee["latency_knee_bytes"])
        self.assertIsNone(knee["saturation_bytes"])

    def test_too_few_points(self):
        knee = detect_knee([{"size_bytes": 8, "latency_unit": "per_op",
                             "latency_inlier_mean_us": 1.0, "algo_bandwidth_GBps": 1.0}])
        self.assertIsNone(knee["latency_knee_bytes"])


class StartupTest(unittest.TestCase):
    def test_recovers_init_and_per_op(self):
        # wall(L) = 5000 + 2*L
        result = extrapolate_startup([10, 110], [5020.0, 5220.0])
        self.assertAlmostEqual(result["per_op_us"], 2.0)
        self.assertAlmostEqual(result["startup_us"], 5000.0)
        self.assertTrue(result["valid"])

    def test_invalid_when_negative_init(self):
        result = extrapolate_startup([10, 20], [100.0, 100.0])
        self.assertFalse(result["valid"])

    def test_requires_two_distinct_points(self):
        with self.assertRaises(ValueError):
            extrapolate_startup([10], [1.0])
        with self.assertRaises(ValueError):
            extrapolate_startup([10, 10], [1.0, 2.0])


if __name__ == "__main__":
    unittest.main()