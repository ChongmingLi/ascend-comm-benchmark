import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bench.p0 import Job, plan, native, validate, AICPU, CCU, MIB, paired_ratios
from bench.p0_runner import topology, usage, collect
from remote.p0_stage import instrument

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT/"tests/fixtures"


class NativeTests(unittest.TestCase):
    def test_instrumentation_on_both_reviewed_sources(self):
        repo = ROOT/"vendor/hccl_api_test"
        for ccu, path in ((True, "mc2_ccu_direct_bench/src/mc2_ccu_direct_bench.cc"),
                          (False, "src/hccl_api_test.cc")):
            original = (repo/path).read_text(encoding="utf-8")
            text = instrument(original, ccu)
            self.assertEqual(text.count("P0Write("),1)
            self.assertEqual(text.count("p0_samples["),1 if ccu else 2)
            self.assertLess(text.index("P0Mapping("), text.index("ret = aclrtSetDevice(context.device_id);"))
            self.assertGreater(text.index("P0Write("),text.rindex("p0_samples["))
            with self.assertRaises(ValueError):
                instrument(original.replace("rank_spread_us","other"),ccu)

    def test_ub_correctness_receipts(self):
        import subprocess
        import sys
        # Reuse the embedded native receipt checker against actual UB epochs.
        from remote.p1_mte import variant
        src = ROOT/"vendor/shmem/examples/benchmark/tests/suite/smoke_p2p_native.sh"
        sample = FIXTURES/"mte"
        shell = variant(src.read_text(encoding="utf-8"),"get","HBM","UB",1)
        code = shell.split("<<'PY'\n")[1].split("\nPY\n")[0]
        args = ["correctness",str(sample),"mte","get","4096","1","0",""]
        ok = subprocess.run([sys.executable,"-c",code,*args],capture_output=True)
        self.assertEqual(ok.returncode,0,ok.stderr)
        bad = subprocess.run([sys.executable,"-c",code.replace('!= "UB"','!= "HBM"'),*args],
                             capture_output=True)
        self.assertNotEqual(bad.returncode,0)

    def test_pairs(self):
        rows = [dict(backend=CCU, op="AllToAll", phase="main", ids=(0,1,2,3), gate_scope="calibration",
                     sdk="test", binary_sha256="test", source="test", warmup=10, iters=20, rep=i,
                     size=m*MIB, algBW=128/m) for m in (64,128) for i in range(1,7)]
        pairs = paired_ratios(rows)
        self.assertEqual(pairs[0]["ci95"], [.5,.5])
        self.assertIsNone(pairs[1]["median_ratio"])
        rows[0]["gate_scope"] = "screening"
        self.assertIsNone(paired_ratios(rows)[0]["ci95"])
        rows[1]["sdk"] = "different"
        self.assertEqual(len(paired_ratios(rows)), 4)

    def test_plan(self):
        src = ROOT/"plans/09-ccu-alltoall-plan.csv"
        jobs = plan(src)
        self.assertEqual(len(jobs), 105)
        self.assertEqual(len({j.key for j in jobs}), 105)
        self.assertEqual(sum(len(j.ids)*j.iters for j in jobs), 5880)
        self.assertEqual(jobs, plan(src))
        self.assertNotEqual(jobs, plan(src, 951))
        self.assertEqual(len([j for j in jobs if 1 not in j.ids]), 54)
        self.assertEqual({j.ids for j in jobs if len(j.ids)==4}, {(0,1,2,3)})

    def test_invalid_shapes(self):
        for ids, n in [((1,1),4096), ((0,4),4096), ((0,),4096), ((2,3),0),
                       ((0,2), 514), ((0,1,3), 4096), ((0,1), 16777216+512)]:
            with self.assertRaises(ValueError):
                Job(ids,n)
        root = Path("/opt/test")
        j = Job((2,0,3), 6144, "AllGather", AICPU)
        self.assertEqual((j.visible, j.peer), ("2,0,3",2048))
        cmd = j.command(root,root,root)
        self.assertEqual(cmd[2], "3")
        self.assertEqual(cmd[cmd.index("-p")+1], "3")
        self.assertIn("aicpu_ts", cmd)
        self.assertEqual(Job((0,1),4096,"AllReduce").remote, None)

    def test_replay(self):
        bw = sorted((FIXTURES/"native").glob("alltoall-*.txt"))
        self.assertEqual(len(bw), 3)
        rates = []
        for file in bw:
            info, points = native(file.read_text(encoding="utf-8"))
            self.assertEqual((len(points), info["ranks"]), (25, "4"))
            rates.append(round(points[128<<20]["native_algBW"], 5))
            self.assertNotIn("p95_us", points[128<<20])
        self.assertEqual(sorted(rates), [77.53479,140.52742,177.45167])

    def test_topology(self):
        root = FIXTURES/"native"
        topo = (root/"topology.txt").read_text()
        self.assertTrue(topology(topo,(0,1,2,3)))
        self.assertFalse(topology(topo.replace("UB","SYS"),(0,2)))
        self.assertFalse(topology("",(0,2)))
        status = usage((root/"npu-before.txt").read_text())
        self.assertNotIn(1,status)
        self.assertIn(0,status)


class SampleTests(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.job = Job((0,2), 4096, iters=2)
        d = self.root/self.job.key
        self.d = d
        (d/"rank_manifests").mkdir(parents=True)
        (d/"native-exit.txt").write_text("0")
        info = dict(operator="AllToAll", dtype="fp16", requested_bytes=4096, sample_count=2,
                    raw_mean_us=3, inlier_mean_us=3, bandwidth_gbps=4096/3000,
                    policy="test", excluded_count=0, wait_based=False)
        (d/"stdout.log").write_text(
            "op=AllToAll datatype=fp16 ranks=2 npus_per_node=2 accelerator=ccu_sched "
            "launch=mc2_ccu_direct iters=2 warmup=10 block_dim=1 gate=1 time_mode=device\n"
            "[INLIER_STATISTICS] "+json.dumps(info)+"\n4096 | 3 | 3 | 2 | 4 | 4.5 | 1.36533 | success\n")
        for r,ts in enumerate(((2,4),(8,1))):
            (d/f"rank_manifests/rank_{r}.env").write_text(
                f"global_rank={r}\nlocal_rank={r}\nlocal_device={r}\nnpus_per_node=2\n"
                "ascend_rt_visible_devices=0,2\nhccl_test_use_devs=\n")
            (d/f"rank-{r}.csv").write_text(
                "rank,world,logical,physical,request,input,output,payload,iteration,event_us\n"+
                "".join(f"{r},2,{r},{2*r},4096,4096,4096,4096,{i},{x}\n" for i,x in enumerate(ts)))

    def test_slowest(self):
        s, iterations = validate(self.job,self.d)
        self.assertEqual(s["mean_us"], 6)
        self.assertEqual(s["native_root_event_us"],3)
        self.assertEqual([r["slow_devices"] for r in iterations],[[2],[0]])
        self.assertAlmostEqual(s["algBW"],4096/6000)

    def test_three_and_four_rank_receipts(self):
        for ids, size in [((0,2,3),6144), ((0,1,2,3),4096)]:
            n = len(ids)
            job = Job(ids,size,iters=2)
            d = self.root/job.key
            (d/"rank_manifests").mkdir(parents=True)
            (d/"native-exit.txt").write_text("0")
            banner = (self.d/"stdout.log").read_text().replace("ranks=2", f"ranks={n}")
            banner = banner.replace("npus_per_node=2",f"npus_per_node={n}").replace("4096",str(size))
            banner = banner.replace(str(4096/3000),str(size/3000))
            (d/"stdout.log").write_text(banner)
            for r, physical in enumerate(ids):
                (d/f"rank_manifests/rank_{r}.env").write_text(
                    f"global_rank={r}\nlocal_rank={r}\nlocal_device={r}\nnpus_per_node={n}\n"
                    f"ascend_rt_visible_devices={job.visible}\nhccl_test_use_devs=\n")
                ts = (2,4) if r==0 else (8,1) if r==n-1 else (3,2)
                (d/f"rank-{r}.csv").write_text(
                    "rank,world,logical,physical,request,input,output,payload,iteration,event_us\n"+
                    "".join(f"{r},{n},{r},{physical},{size},{size},{size},{size},{i},{t}\n"
                            for i,t in enumerate(ts)))
            s, rounds = validate(job,d)
            self.assertEqual(s["mean_us"],6)
            self.assertEqual([t["slow_devices"] for t in rounds], [[3],[0]])

    def test_partial_collect(self):
        from dataclasses import asdict
        jobs = [asdict(self.job),asdict(Job((0,2),8192))]
        (self.root/"jobs.json").write_text(json.dumps(jobs))
        (self.d/"status.json").write_text(json.dumps(
            dict(id=self.job.key, status="pass", sha256="mock",sdk="test",source="test")))
        self.assertEqual(collect(self.root),1)
        with (self.root/"jobs.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(len(rows),1)
        self.assertEqual(float(rows[0]["mean_us"]),6)
        self.assertEqual(json.loads((self.root/"status.json").read_text())[1]["status"],"not_started")

    def test_rejection(self):
        for fn, old, new in [
            ("rank-1.csv", ",1,1\n", ",0,1\n"), ("rank-1.csv", ",0,8", ",0,nan"),
            ("rank-1.csv", "1,2,1,2,", "1,2,1,1,"), ("rank-1.csv","4096","8192"),
            ("rank_manifests/rank_1.env","0,2","0,1"), ("native-exit.txt","0","124"),
            ("stdout.log","success","failed"), ("stdout.log","4.5","4.2")]:
            file = self.d/fn
            text = file.read_text()
            self.assertIn(old,text)
            file.write_text(text.replace(old,new))
            with self.assertRaises(ValueError, msg=fn):
                validate(self.job,self.d)
            file.write_text(text)
        (self.d/"rank-1.csv").rename(self.d/"missing.csv")
        with self.assertRaises(ValueError):
            validate(self.job,self.d)
