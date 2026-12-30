import json
import tempfile
import unittest
from pathlib import Path

from bench.cases import expand_cases
from bench.report import write_report
from bench.runner import load_run, run


def _config(**overrides) -> dict:
    config = {
        "run_id": "t-mock",
        "adapter": "mock",
        "adapter_options": {"loop_count": 8, "ub_size_kib": 16, "prof_pe": 0},
        "measure": {"repeats": 2, "outer_warmup_rounds": 1},
        "isolation": {"inter_case_sleep_s": 0},
        "sweep": {"min_bytes": 8, "max_bytes": 1024, "factor": 2,
                  "operator": "P2P", "ranks": 2, "include_extra": True},
        "cases": [{
            "path": "UDMA", "op": "put", "dtypes": ["float"], "ranks": [2],
            "topology": "p2p", "qp_counts": [1],
            "modes": [{"metric": "bw", "batch": 0}, {"metric": "lat", "batch": 100}],
        }],
    }
    config.update(overrides)
    return config


class EndToEndMockTest(unittest.TestCase):
    def test_full_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run(_config(), runs_root=Path(tmp))
            self.assertTrue(result.ok, msg=result.violations)
            self.assertTrue((result.run_dir / "records.jsonl").exists())
            self.assertTrue((result.run_dir / "manifest.json").exists())
            self.assertTrue((result.run_dir / "audit.json").exists())

            manifest, records = load_run(result.run_dir)
            self.assertGreater(len(records), 0)
            self.assertEqual(manifest.policies["outer_warmup_rounds"], 1)

            # 三口径都在：submit / complete / e2e_process
            scopes = {r["timing_scope"] for r in records}
            self.assertIn("submit", scopes)
            self.assertIn("complete_async", scopes)
            self.assertIn("e2e_process", scopes)

            summary = write_report(result.run_dir, manifest, records)
            self.assertTrue(summary["mock_data"])
            self.assertTrue((result.run_dir / "report.csv").exists())
            self.assertTrue((result.run_dir / "summary.json").exists())
            report_md = (result.run_dir / "report.md").read_text(encoding="utf-8")
            self.assertIn("mock 合成数据", report_md)
            self.assertIn("## 3. 规模曲线", report_md)

            audit = json.loads((result.run_dir / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit["violations"], [])

    def test_caps_skips_non_power_of_two(self):
        config = _config()
        config["sweep"] = {"min_bytes": 1000, "max_bytes": 4000, "factor": 2,
                           "operator": "P2P", "ranks": 2, "include_extra": False}
        with tempfile.TemporaryDirectory() as tmp:
            result = run(config, runs_root=Path(tmp))
            self.assertTrue(result.ok, msg=result.violations)
            self.assertEqual(len(result.records), 0)
            self.assertTrue(all("power of two" in v for v in result.skipped.values()))
            self.assertTrue(all(
                str(v).startswith("skipped:") for v in result.manifest.case_status.values()
            ))

    def test_expand_cases_deterministic(self):
        cases = expand_cases(_config())
        ids = [c.case_id for c in cases]
        self.assertEqual(ids, sorted(set(ids), key=ids.index))
        self.assertTrue(all(c.path == "UDMA" for c in cases))
        sizes = sorted({c.size_bytes for c in cases})
        self.assertEqual(sizes, [8, 16, 32, 64, 128, 256, 512, 1024])


if __name__ == "__main__":
    unittest.main()