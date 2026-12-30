import json
import tempfile
import unittest
from pathlib import Path

from bench.adapters.udma_perftest import BW_HEADER, LAT_HEADER
from bench.ingest_udma import ingest
from bench.timing import SCOPE_COMPLETE_ASYNC, SCOPE_E2E_PROCESS, SCOPE_SUBMIT


def _run_dir(tmp: str) -> Path:
    run_dir = Path(tmp) / "udma_sweep_20261228"
    (run_dir / "output").mkdir(parents=True)
    bw_csv = run_dir / "output" / "udma_bw_put_float_0.csv"
    bw_csv.write_text(
        ",".join(BW_HEADER) + "\n"
        + "1024,4,1,16,20.0,18.6,0.0512,0.0512\n"
        + "2048,4,1,16,21.0,19.5,0.0976,0.0976\n",
        encoding="utf-8",
    )
    lat_csv = run_dir / "output" / "udma_lat_put_float_0.csv"
    lat_csv.write_text(
        ",".join(LAT_HEADER) + "\n"
        + "1024,4,1,16,0.85,0.92,0.31,-\n",
        encoding="utf-8",
    )
    (run_dir / "sweep_manifest.json").write_text(
        json.dumps([
            {"csv": "udma_bw_put_float_0.csv", "op": "put", "dtype": "float",
             "metric": "bw", "batch": 0, "qp_count": 1, "ranks": 4, "gnpus": 4,
             "loop_count": 40, "ub_size_kib": 16, "wall_us": 12345678, "failed": 0},
            {"csv": "udma_lat_put_float_0.csv", "op": "put", "dtype": "float",
             "metric": "lat", "batch": 100, "qp_count": 1, "ranks": 4, "gnpus": 4,
             "loop_count": 40, "ub_size_kib": 16, "wall_us": 22345678, "failed": 0},
        ]),
        encoding="utf-8",
    )
    return run_dir


class IngestUdmaTest(unittest.TestCase):
    def test_ingest(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_dir(tmp)
            out_dir = Path(tmp) / "ingested"
            summary = ingest(run_dir, out_dir)
            self.assertEqual(summary["violations"], [])
            records = [json.loads(l) for l in
                       (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines() if l]
            scopes = {r["timing_scope"] for r in records}
            self.assertIn(SCOPE_COMPLETE_ASYNC, scopes)
            self.assertIn(SCOPE_SUBMIT, scopes)
            self.assertIn(SCOPE_E2E_PROCESS, scopes)

            bw = [r for r in records if r["timing_scope"] == SCOPE_COMPLETE_ASYNC]
            self.assertEqual(len(bw), 2)
            self.assertEqual({r["size_bytes"] for r in bw}, {1024, 2048})
            self.assertTrue(all(r["ranks"] == 4 for r in bw))
            self.assertTrue(all("s1024" in r["case_id"] or "s2048" in r["case_id"] for r in bw))

            lat = [r for r in records if r["timing_scope"] == SCOPE_SUBMIT]
            self.assertEqual({r["variant"] for r in lat}, {"plain", "qp", "defer"})

            e2e = [r for r in records if r["timing_scope"] == SCOPE_E2E_PROCESS]
            self.assertEqual(len(e2e), 2)
            self.assertTrue(all(r["latency_unit"] == "process" for r in e2e))

    def test_missing_csv_is_noted(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = _run_dir(tmp)
            (run_dir / "output" / "udma_bw_put_float_0.csv").unlink()
            out_dir = Path(tmp) / "ingested"
            summary = ingest(run_dir, out_dir)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(any("缺失 CSV" in n for n in manifest["notes"]))
            self.assertEqual(summary["violations"], [])


if __name__ == "__main__":
    unittest.main()
