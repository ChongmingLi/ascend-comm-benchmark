"""P0 FP16 native collectives. All sizes are logical bytes per rank."""
from __future__ import annotations

import csv
import json
import math
import os
import random
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path

MIB = 1 << 20
CCU = "mc2_ccu_direct"
AICPU = "aicpu_ts"
ACLNN_CCU = {"ccu_sched_aclnn": "ccu_sched", "ccu_ms_aclnn": "ccu_ms"}
OPS = {"AllToAll": "alltoall", "AllToAllV": "alltoallv",
       "AllReduce": "all_reduce", "AllGather": "all_gather"}
REDUCE_SCATTER = "ReduceScatter"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def devices(value):
    pattern = r"[0-7](?:\|[0-7]){1,7}" if os.environ.get("A5_STANDALONE") == "1" else r"[0-3](?:\|[0-3]){1,3}"
    require(re.fullmatch(pattern, value), f"invalid devices: {value}")
    ids = tuple(map(int, value.split("|")))
    require(len(set(ids)) == len(ids), "duplicate device")
    return ids


@dataclass(frozen=True)
class Job:
    ids: tuple[int, ...]
    size: int
    op: str = "AllToAll"
    backend: str = CCU
    warmup: int = 10
    iters: int = 20
    rep: int = 1
    phase: str = "main"

    def __post_init__(self):
        require(self.ids == devices("|".join(map(str, self.ids))), "invalid device sequence")
        extra_op = self.op == REDUCE_SCATTER and self.backend == AICPU and os.environ.get("A5_STANDALONE") == "1"
        require(extra_op or (self.op in OPS and (self.backend in (CCU, AICPU) or self.backend in ACLNN_CCU)),
                "unsupported backend/operator")
        probe = self.phase == "boundary" and self.backend == CCU and os.environ.get("A5_STANDALONE") == "1"
        require(0 < self.size <= (768 if probe else 512)*MIB and self.size % 2 == 0, "invalid FP16 payload")
        require(self.rep > 0 and self.warmup >= 0 and self.iters > 0, "invalid rounds")
        require(re.fullmatch(r"[A-Za-z0-9_-]+", self.phase), "invalid phase")
        # Do not silently measure an aligned neighbour under the requested label.
        if self.op != "AllReduce":
            require(self.size % (2*len(self.ids)) == 0, "partial FP16 peer")
            if self.size > 16*MIB:
                require(self.peer % 512 == 0, "unaligned large peer")
            if self.op.startswith("AllToAll") and self.peer >= 256:
                require(self.peer % 256 == 0, "unaligned AllToAll peer")

    @property
    def peer(self):
        return None if self.op == "AllReduce" else self.size // len(self.ids)

    @property
    def remote(self):
        return None if self.peer is None else self.size - self.peer

    @property
    def visible(self):
        return ",".join(map(str, self.ids))

    @property
    def key(self):
        return (f"{self.phase}-{self.backend}-{self.op}-d{self.visible.replace(',', '')}"
                f"-b{self.size}-w{self.warmup}-n{self.iters}-r{self.rep}")

    @property
    def binary(self):
        directory = "ccu/bin/mc2_" if self.backend == CCU else "ccu_aclnn/bin/" if self.backend in ACLNN_CCU else "source/bin/"
        return directory + ("reduce_scatter" if self.op == REDUCE_SCATTER else OPS[self.op]) + "_test"

    def command(self, root, mpi, out):
        ranks = str(len(self.ids))
        flags = (["--block-dim", "1", "--gate", "1", "--device-timeout-ms", "60000"]
                 if self.backend == CCU else ["-a", "aicpu_ts", "-s", "mpi", "-t", "0"])
        if self.backend in ACLNN_CCU:
            flags = ["-a", ACLNN_CCU[self.backend], "-s", "device"]
        return [str(mpi/"bin/mpirun"), "-n", ranks, str(root/"source/scripts/run_mpi_rank_isolated.sh"),
                str(out), ranks, "0", "--", str(root/self.binary), "-p", ranks, "-b", str(self.size),
                "-e", str(self.size), "-f", "2", "-d", "fp16", "-w", str(self.warmup),
                "-n", str(self.iters), *flags]


def plan(path: Path, seed=950):
    jobs, seen = [], set()
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            ids = devices(row["devices_in_rank_order"])
            require(row["status"] == "planned" and row["dtype"] == "fp16", "invalid status/dtype")
            require(len(ids) == int(row["ranks"]), "rank count mismatch")
            count = int(row["independent_jobs"])
            require(count > 0, "no repetitions")
            for rep in range(1, count+1):
                job = Job(ids, int(row["request_bytes_per_rank"]), row["operator"], row["backend"],
                          int(row["warmup"]), int(row["iters"]), rep, row["phase"])
                if job.backend == CCU:
                    require((row["gate"], row["block_dim"]) == ("1", "1"), "CCU gate/block mismatch")
                for col, expected in (("expected_bytes_per_peer", job.peer),
                                      ("expected_remote_send_bytes_per_rank",
                                       job.remote if job.op.startswith("AllToAll") else None),
                                      ("fixed_rank_mib", job.size/MIB),
                                      ("fixed_peer_mib", job.peer/MIB if job.peer else None)):
                    if row.get(col):
                        require(int(row[col]) == expected, f"mismatched {col}")
                require(job.key not in seen, f"duplicate {job.key}")
                seen.add(job.key)
                jobs.append(job)
    require(jobs, "empty plan")
    # Pair common byte points within each window; alternate rank order by repeat.
    rng = random.Random(seed)
    order = {k: rng.random() for k in sorted({(j.phase, j.rep, j.size) for j in jobs})}
    return sorted(jobs, key=lambda j: (j.phase, j.rep, order[j.phase, j.rep, j.size],
                                       len(j.ids) * (1 if j.rep % 2 else -1)))


def native(log, allow_wait=False):
    """Parse stdout independently. Old aggregates never become rank samples."""
    lines = log.splitlines()
    banners = [s for s in lines if s.startswith("op=")]
    require(len(banners) == 1, "expected one native banner")
    info = dict(item.split("=", 1) for item in banners[0].split() if "=" in item)
    stats = [json.loads(s.split(" ", 1)[1]) for s in lines if s.startswith("[INLIER_STATISTICS] ")]
    rows = [s.split("|") for s in lines if re.match(r"^\s*\d+\s*\|", s)]
    require(len(stats) == len(rows) > 0, "incomplete native output")
    points = {}
    for st, row in zip(stats, rows):
        size = int(row[0])
        wait_based = st["wait_based"] is True
        require(len(row) == (9 if wait_based else 8) and row[-1].strip() == "success", "native correctness failed")
        require((allow_wait or not wait_based) and st["requested_bytes"] == size and size not in points,
                "wrong scope, size or duplicate point")
        require(st["sample_count"] == int(info["iters"]) and st["operator"] == info["op"]
                and st["dtype"] == info["datatype"], "native identity mismatch")
        for field in ("raw_mean_us", "inlier_mean_us", "bandwidth_gbps"):
            require(math.isfinite(st[field]) and st[field] > 0, "invalid native statistic")
        points[size] = dict(native_root_event_us=st["raw_mean_us"], native_inlier_us=st["inlier_mean_us"],
                            native_algBW=st["bandwidth_gbps"], excluded=st["excluded_count"],
                            native_policy=st["policy"], native_spread_us=float(row[5]),
                            native_p50_us=float(row[3]), native_p95_us=float(row[4]))
        if allow_wait:
            points[size]["native_time_scope"] = "rank0_wait" if wait_based else "rank0_event"
        if wait_based:
            points[size].update(native_root_event_us=None, native_root_wait_us=st["raw_mean_us"],
                                native_paired_event_us=st["paired_event_mean_us"],
                                native_retained_indices=st["retained_indices"])
    return info, points


def validate(job: Job, directory: Path):
    """One accepted sample matrix must contain exactly ranks x iters entries."""
    require((directory/"native-exit.txt").read_text().strip() == "0", "native exit failure")
    info, points = native((directory/"stdout.log").read_text(encoding="utf-8"), allow_wait=job.backend in ACLNN_CCU)
    n = len(job.ids)
    expect = dict(op=job.op, datatype="fp16", ranks=n, npus_per_node=n,
                  iters=job.iters, warmup=job.warmup, time_mode="device")
    if job.backend == CCU:
        expect.update(accelerator="ccu_sched", launch=CCU, gate=1, block_dim=1)
    elif job.backend in ACLNN_CCU:
        expect.update(accelerator=ACLNN_CCU[job.backend], sync="device")
    else:
        expect.update(accelerator=AICPU, sync="mpi")
    require(all(info.get(k) == str(v) for k, v in expect.items()), "native banner mismatch")
    require(list(points) == [job.size], "unexpected native sizes")
    summary = points[job.size]
    manifests = directory/"rank_manifests"
    require(len(list(manifests.glob("rank_*.env"))) == n and
            len(list(directory.glob("rank-*.csv"))) == n, "missing or excess ranks")
    samples = []
    for rank, device in enumerate(job.ids):
        lines = (manifests/f"rank_{rank}.env").read_text().splitlines()
        env = dict(line.split("=", 1) for line in lines)
        require(len(env) == len(lines), "duplicate manifest fields")
        fields = dict(global_rank=rank, local_rank=rank, local_device=rank, npus_per_node=n,
                      ascend_rt_visible_devices=job.visible, hccl_test_use_devs="")
        require(all(env.get(k) == str(v) for k, v in fields.items()), "wrong rank manifest")
        with (directory/f"rank-{rank}.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        require(len(rows) == job.iters, "wrong sample count")
        times = []
        for i, row in enumerate(rows):
            fields = dict(rank=rank, world=n, logical=rank, physical=device, iteration=i,
                          request=job.size, payload=job.size,
                          output=job.peer if job.op == REDUCE_SCATTER else job.size,
                          input=job.peer if job.op == "AllGather" else job.size)
            require(all(row.get(k) == str(v) for k, v in fields.items()), "rank, iteration or shape mismatch")
            t = float(row["event_us"])
            require(math.isfinite(t) and t > 0, "bad event")
            times.append(t)
        samples.append(times)
    if summary.get("native_time_scope") == "rank0_wait":
        indices = summary["native_retained_indices"]
        require(indices and all(type(i) is int and 0 <= i < job.iters for i in indices), "invalid inlier indices")
        reference = summary["native_paired_event_us"]
        root_series = [samples[0][i] for i in indices]
        summary["native_root_event_us"] = statistics.mean(samples[0])
    else:
        reference = summary["native_root_event_us"]
        root_series = samples[0]
    require(math.isclose(statistics.mean(root_series), reference, rel_tol=1e-8),
            "rank 0 differs from native mean")
    rounds = []
    for i, values in enumerate(zip(*samples)):
        slow = [r for r, v in enumerate(values) if v == max(values)]
        rounds.append(dict(iteration=i, times_us=values, max_us=max(values), spread_us=max(values)-min(values),
                           slow_ranks=slow, slow_devices=[job.ids[r] for r in slow]))
    require(abs(statistics.mean(x["spread_us"] for x in rounds)-summary["native_spread_us"]) <= .00501,
            "rank spread differs from native output")
    maxima = sorted(r["max_us"] for r in rounds)
    mean = statistics.mean(maxima)
    summary.update(asdict(job), job_id=job.key, ranks=n, dtype="fp16", peer_bytes=job.peer,
                   remote_bytes=job.remote, time_scope="per_iteration_max_rank_acl_event",
                   mean_us=mean, min_us=maxima[0], max_us=maxima[-1], algBW=job.size/mean/1000,
                   remote_GBps=job.remote/mean/1000 if job.remote else None)
    for p in (50, 95, 99):
        summary[f"p{p}_us"] = maxima[math.ceil(p*len(maxima)/100)-1]
    return summary, rounds


def paired_ratios(summaries):
    """Predeclared 4-card comparisons. Resample independent pairs, never inner iterations."""
    groups = {}
    for s in summaries:
        if (s["phase"] != "main" or s["backend"] != CCU or s["op"] != "AllToAll"
                or tuple(s["ids"]) != (0, 1, 2, 3) or s["gate_scope"] != "calibration"):
            continue
        key = (s["binary_sha256"], s["sdk"], s["source"], s["warmup"], s["iters"])
        by_size = groups.setdefault(key, {}).setdefault(s["rep"], {})
        require(s["size"] not in by_size, "duplicate repeat in paired data")
        by_size[s["size"]] = s["algBW"]
    comparisons = []
    for key, reps in groups.items():
        for size in (128*MIB, 256*MIB):
            pairs = {rep: bw[size]/bw[64*MIB] for rep, bw in sorted(reps.items())
                     if size in bw and 64*MIB in bw}
            values = list(pairs.values())
            result = dict(binary_sha256=key[0], sdk=key[1], source=key[2], warmup=key[3], iters=key[4],
                          numerator_bytes=size, baseline_bytes=64*MIB, paired_ratios=pairs,
                          median_ratio=statistics.median(values) if pairs else None, ci95=None)
            if len(values) >= 6:
                rng = random.Random(950)
                draws = sorted(statistics.median(rng.choices(values, k=len(values))) for _ in range(10000))
                result["ci95"] = [draws[249], draws[9749]]
            comparisons.append(result)
    return comparisons
