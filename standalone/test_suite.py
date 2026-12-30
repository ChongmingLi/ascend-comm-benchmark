"""Regression tests for unattended scheduling. Run with standalone, bench and remote on PYTHONPATH."""
import csv
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import suite


class QueueTests(unittest.TestCase):
    def test_faults_and_busy_race_do_not_block_ready_work(self):
        args = SimpleNamespace(window_wait=0, task_timeout=5)
        groups = {"broken-build": (0, 2), "failed": (0, 2), "timeout": (0, 2),
                  "race": (0, 2), "no-ub": (1, 2), "busy": (3, 4), "good": (5, 7)}
        tasks = [dict(id=name, ids=ids, family="mte", kind="endpoint") for name, ids in groups.items()]
        statuses = [dict(id=t["id"], family=t["family"], status="pending", devices=",".join(map(str,t["ids"])))
                    for t in tasks]
        npu = {i: ("OK", 0 if i!=4 else 100) for i in range(8)}
        metrics = []
        calls = []

        def capture(log, cmd, limit, env):
            name = log.parent.name
            calls.append(name)
            if name == "failed":
                raise OSError("simulated launch failure")
            if name == "timeout":
                return 124
            status = "unavailable" if name == "race" and calls.count(name) == 1 else "pass"
            suite.atomic(log.with_name("result.json"), suite.result(status, bytes=64))
            return 0

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            builds = {"mte": {"status": "pass"}}
            with (patch.object(suite, "snapshot", return_value="mock"),
                  patch.object(suite, "topology", side_effect=lambda top, ids: ids != (1,2)),
                  patch.object(suite, "cards", return_value=npu),
                  patch.object(suite, "missing_binary", side_effect=lambda task, root: task["id"] == "broken-build"),
                  patch.object(suite, "capture", side_effect=capture)):
                suite.run_tasks(args, tasks, statuses, metrics, out, out, {}, builds, float("inf"), "mock")
            suite.outputs(out, statuses, metrics, True)
            with (out/"status.csv").open(newline="",encoding="utf8") as f:
                recorded = {row["id"]: row["status"] for row in csv.DictReader(f)}
            self.assertEqual(recorded, {"broken-build":"build_failed", "failed":"failed", "timeout":"timeout",
                                        "race":"pass", "no-ub":"unavailable", "busy":"unavailable", "good":"pass"})
            self.assertEqual(calls, ["failed", "timeout", "race", "good", "race"])
            self.assertEqual([m["id"] for m in metrics], ["good", "race"])
            self.assertEqual(suite.read(out/"raw/race.attempt1/result.json")["status"], "unavailable")


if __name__ == "__main__":
    unittest.main()
