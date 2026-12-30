import tempfile
import unittest
from pathlib import Path

from bench.adapters.udma_perftest import (
    BW_HEADER,
    LAT_HEADER,
    UdmaPerftestAdapter,
    build_argv,
    detect_correctness,
    expected_csv_name,
    parse_udma_csv,
)
from bench.cases import Case
from bench.timing import (
    SCOPE_COMPLETE_ASYNC,
    SCOPE_COMPLETE_BATCHED,
    SCOPE_COMPLETE_SYNC,
    SCOPE_SUBMIT,
)


def _case(size=1024, qp=1, mode=None) -> Case:
    return Case(
        case_id=f"UDMA-put-float-r2-qp{qp}-s{size}",
        path="UDMA", op="put", dtype="float", size_bytes=size,
        ranks=2, topology="p2p", qp_count=qp, mode=mode or {"metric": "bw", "batch": 0},
    )


class ArgvTest(unittest.TestCase):
    def test_matches_upstream_flag_shape(self):
        argv = build_argv(
            "/bin/udma_perftest", _case(size=1024),
            pe_id=1, ipport="tcp://127.0.0.1:8768", gnpus=2,
            first_pe=0, first_npu=0, loop_count=40, ub_size_kib=16,
            metric="bw", batch=0, shared_jetty=0,
        )
        self.assertEqual(argv[0], "/bin/udma_perftest")
        self.assertIn("--pes", argv)
        self.assertEqual(argv[argv.index("--pes") + 1], "2")
        self.assertEqual(argv[argv.index("--pe-id") + 1], "1")
        self.assertEqual(argv[argv.index("--exponent-range") + 1], "10")   # 1024 = 2^10
        self.assertEqual(argv[argv.index("--exponent-range") + 2], "10")
        self.assertEqual(argv[argv.index("--loop-count") + 1], "40")
        self.assertEqual(argv[argv.index("--metric") + 1], "bw")
        self.assertEqual(argv[argv.index("--batch") + 1], "0")
        self.assertEqual(argv[argv.index("--block-size") + 1], "1")
        self.assertEqual(argv[argv.index("--shared-jetty") + 1], "0")
        self.assertEqual(argv[argv.index("-t") + 1], "put")
        self.assertEqual(argv[argv.index("-d") + 1], "float")

    def test_non_power_of_two_rejected(self):
        with self.assertRaises(ValueError):
            build_argv(
                "/bin/x", _case(size=1000), pe_id=0, ipport="x", gnpus=1,
                first_pe=0, first_npu=0, loop_count=1, ub_size_kib=16,
                metric="bw", batch=0, shared_jetty=0,
            )

    def test_expected_csv_name(self):
        self.assertEqual(expected_csv_name("bw", "put", "float", 1, 0), "udma_bw_put_float_0.csv")
        self.assertEqual(expected_csv_name("lat", "put", "float", 4, 0), "udma_lat_put_float_qp4_0.csv")


class ParseCsvTest(unittest.TestCase):
    def _write(self, header, rows):
        tmp = tempfile.TemporaryDirectory()
        path = Path(tmp.name) / "out.csv"
        path.write_text(",".join(header) + "\n" + "\n".join(",".join(r) for r in rows) + "\n",
                        encoding="utf-8")
        return tmp, path

    def test_bw_row(self):
        tmp, path = self._write(BW_HEADER, [[
            "1024", "2", "1", "16", "20.000000", "18.626451", "0.051200", "0.051200",
        ]])
        with tmp:
            out = parse_udma_csv(path, _case(), metric="bw", batch=0, loop_count=40,
                                 correctness="pass", evidence_uri=str(path), round_index=0)
        self.assertEqual(len(out), 1)
        m = out[0]
        self.assertEqual(m.timing_scope, SCOPE_COMPLETE_ASYNC)
        self.assertEqual(m.latency_unit, "per_op")
        self.assertAlmostEqual(m.latency_us, 0.0512)
        self.assertEqual(m.payload_bytes, 1024)
        self.assertEqual(m.variant, "bw_batch0")
        self.assertEqual(m.inner_warmup_iters, 100)
        self.assertEqual(m.inner_loop_count, 40)
        self.assertAlmostEqual(m.extra["upstream_bandwidth_GBps"], 20.0)
        self.assertFalse(m.extra["clock_frequency_known"])

    def test_bw_scope_by_batch(self):
        tmp, path = self._write(BW_HEADER, [["1024", "2", "1", "16", "1", "1", "1.0", "1.0"]])
        with tmp:
            sync = parse_udma_csv(path, _case(), metric="bw", batch=1, loop_count=40,
                                  correctness="pass", evidence_uri="x", round_index=0)
            batched = parse_udma_csv(path, _case(), metric="bw", batch=8, loop_count=40,
                                     correctness="pass", evidence_uri="x", round_index=0)
        self.assertEqual(sync[0].timing_scope, SCOPE_COMPLETE_SYNC)
        self.assertEqual(batched[0].timing_scope, SCOPE_COMPLETE_BATCHED)

    def test_multi_qp_payload(self):
        tmp, path = self._write(BW_HEADER, [["1024", "2", "4", "16", "1", "1", "1.0", "1.0"]])
        with tmp:
            out = parse_udma_csv(path, _case(qp=4), metric="bw", batch=0, loop_count=40,
                                 correctness="pass", evidence_uri="x", round_index=0)
        self.assertEqual(out[0].payload_bytes, 1024 * 4)
        self.assertEqual(out[0].qp_count, 4)

    def test_lat_variants_and_dash_skipped(self):
        tmp, path = self._write(LAT_HEADER, [["1024", "2", "1", "16", "0.85", "0.92", "0.31", "-"]])
        with tmp:
            out = parse_udma_csv(path, _case(mode={"metric": "lat", "batch": 100}),
                                 metric="lat", batch=100, loop_count=40,
                                 correctness="pass", evidence_uri="x", round_index=0)
        variants = {m.variant for m in out}
        self.assertEqual(variants, {"plain", "qp", "defer"})
        self.assertTrue(all(m.timing_scope == SCOPE_SUBMIT for m in out))
        plain = next(m for m in out if m.variant == "plain")
        self.assertAlmostEqual(plain.latency_us, 0.85)

    def test_unknown_metric(self):
        tmp, path = self._write(BW_HEADER, [["1024", "2", "1", "16", "1", "1", "1.0", "1.0"]])
        with tmp:
            with self.assertRaises(ValueError):
                parse_udma_csv(path, _case(), metric="nope", batch=0, loop_count=1,
                               correctness="pass", evidence_uri="x", round_index=0)


class CorrectnessTest(unittest.TestCase):
    def test_success(self):
        self.assertEqual(detect_correctness(["[INFO] [Verification] SUCCESS"]), "pass")

    def test_failed(self):
        self.assertEqual(detect_correctness(["[Verification] FAILED"]), "fail")

    def test_unknown(self):
        self.assertEqual(detect_correctness(["[INFO] start"]), "unknown")


class RejectTest(unittest.TestCase):
    def setUp(self):
        self.adapter = UdmaPerftestAdapter({"project_root": "D:/nonexistent"})

    def test_lat_rejects_multi_qp(self):
        case = _case(qp=2, mode={"metric": "lat", "batch": 100})
        self.assertIn("多 QP", self.adapter.reject(case))

    def test_lat_rejects_unsupported_op(self):
        case = Case("cid", "UDMA", "bi_put", "float", 1024, 2, "p2p", 1,
                    {"metric": "lat", "batch": 100})
        self.assertIn("lat", self.adapter.reject(case))

    def test_put_signal_single_qp_only(self):
        case = Case("cid", "UDMA", "put_signal", "float", 1024, 2, "p2p", 4, {"metric": "bw"})
        self.assertIn("单 QP", self.adapter.reject(case))

    def test_put_value_size_must_match_dtype(self):
        case = Case("cid", "UDMA", "put_value", "float", 1024, 2, "p2p", 1, {"metric": "bw"})
        self.assertIn("sizeof(T)", self.adapter.reject(case))
        ok = Case("cid", "UDMA", "put_value", "float", 4, 2, "p2p", 1, {"metric": "bw"})
        self.assertIsNone(self.adapter.reject(ok))

    def test_size_above_cap(self):
        case = _case(size=512 * 1024 * 1024)
        self.assertIn("max", self.adapter.reject(case))

    def test_non_power_of_two(self):
        case = _case(size=1000)
        self.assertIn("power of two", self.adapter.reject(case))

    def test_caps_notes_present(self):
        notes = " ".join(self.adapter.caps().notes)
        self.assertIn("Ascend 950", notes)
        self.assertIn("D2H", notes)


if __name__ == "__main__":
    unittest.main()