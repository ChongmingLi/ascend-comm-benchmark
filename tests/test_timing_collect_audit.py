import unittest

from bench.audit import audit_records, audit_summary
from bench.collect import Measurement
from bench.timing import (
    SCOPE_COMPLETE_ASYNC,
    SCOPE_E2E_PROCESS,
    SCOPE_SUBMIT,
    comparable,
    validate_scope,
)


def _measurement(**overrides) -> Measurement:
    base = dict(
        case_id="UDMA-put-float-r2-qp1-default-s1024",
        path="UDMA", engine="UDMA", op="put", dtype="float",
        size_bytes=1024, ranks=2, topology="p2p", qp_count=1,
        timing_scope=SCOPE_COMPLETE_ASYNC, latency_unit="per_op",
        latency_us=12.5, payload_bytes=1024, variant="bw_batch0",
        correctness="pass", clock_source="unit_test", evidence_uri="mem",
    )
    base.update(overrides)
    return Measurement(**base)


class TimingTest(unittest.TestCase):
    def test_validate(self):
        self.assertEqual(validate_scope(SCOPE_SUBMIT), SCOPE_SUBMIT)
        with self.assertRaises(ValueError):
            validate_scope("nope")

    def test_comparable(self):
        self.assertTrue(comparable(SCOPE_SUBMIT, SCOPE_SUBMIT))
        self.assertFalse(comparable(SCOPE_SUBMIT, SCOPE_COMPLETE_ASYNC))
        self.assertFalse(comparable(SCOPE_E2E_PROCESS, SCOPE_COMPLETE_ASYNC))
        # complete 家族内部可横比
        self.assertTrue(comparable("complete_async", "complete_sync"))


class RecordTest(unittest.TestCase):
    def test_to_record_has_required_fields(self):
        record = _measurement().to_record("run-1")
        self.assertEqual(record["run_id"], "run-1")
        self.assertEqual(record["stats_policy"], "median_5x_min5_v1")
        self.assertEqual(record["percentile_policy"], "nearest_rank_ceil_p_n_minus_1")

    def test_missing_required_field_raises(self):
        with self.assertRaises(ValueError):
            _measurement(clock_source="").to_record("run-1")

    def test_bad_scope_raises(self):
        with self.assertRaises(ValueError):
            _measurement(timing_scope="bogus").to_record("run-1")

    def test_bad_unit_raises(self):
        with self.assertRaises(ValueError):
            _measurement(latency_unit="seconds").to_record("run-1")


class AuditTest(unittest.TestCase):
    def test_clean(self):
        records = [_measurement().to_record("r")]
        violations = audit_records(records, [records[0]["case_id"]], {})
        self.assertEqual(violations, [])

    def test_missing_case(self):
        records = [_measurement().to_record("r")]
        violations = audit_records(records, ["other-case"], {})
        self.assertTrue(any("no records" in v for v in violations))

    def test_skipped_case_not_required(self):
        records = [_measurement().to_record("r")]
        violations = audit_records(records, ["other-case"], {"other-case": "reason"})
        self.assertEqual(violations, [])

    def test_correctness_fail(self):
        records = [_measurement(correctness="fail").to_record("r")]
        violations = audit_records(records, [records[0]["case_id"]], {})
        self.assertTrue(any("correctness failed" in v for v in violations))

    def test_unit_scope_mismatch(self):
        records = [_measurement(timing_scope=SCOPE_E2E_PROCESS, latency_unit="per_op").to_record("r")]
        violations = audit_records(records, [records[0]["case_id"]], {})
        self.assertTrue(any("e2e_process" in v for v in violations))

    def test_summary_counts_mock(self):
        records = [
            _measurement().to_record("r"),
            _measurement(clock_source="mock_synthetic").to_record("r"),
        ]
        summary = audit_summary(records)
        self.assertEqual(summary["records"], 2)
        self.assertEqual(summary["mock_records"], 1)
        self.assertEqual(summary["correctness"]["pass"], 2)


if __name__ == "__main__":
    unittest.main()