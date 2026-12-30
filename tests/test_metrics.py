import unittest

from bench.metrics import (
    algo_bandwidth_gbps,
    bus_bandwidth_gbps,
    bus_factor,
    logical_payload_bytes,
    ops_per_s,
    peak_bandwidth_gbps,
    utilization_pct,
)


class BusFactorTest(unittest.TestCase):
    def test_allreduce(self):
        self.assertAlmostEqual(bus_factor("AllReduce", 8), 2 * 7 / 8)

    def test_collectives(self):
        for op in ("ReduceScatter", "AllGather", "AllToAll", "Shuffle", "dispatch", "combine"):
            self.assertAlmostEqual(bus_factor(op, 4), 3 / 4)

    def test_p2p_and_broadcast(self):
        self.assertEqual(bus_factor("P2P", 8), 1.0)
        self.assertEqual(bus_factor("Broadcast", 8), 1.0)

    def test_alltoallv_assumed_like_alltoall(self):
        from bench.metrics import BUS_FACTOR_ASSUMED_OPS

        self.assertAlmostEqual(bus_factor("AllToAllV", 4), 0.75)
        self.assertAlmostEqual(bus_factor("AllToAllVWrite", 8), 7 / 8)
        self.assertIn("AllToAllV", BUS_FACTOR_ASSUMED_OPS)

    def test_unknown_op_raises(self):
        with self.assertRaises(KeyError):
            bus_factor("MyCustomOp", 8)

    def test_invalid_pes(self):
        with self.assertRaises(ValueError):
            bus_factor("P2P", 0)


class PeakTest(unittest.TestCase):
    def test_table(self):
        self.assertEqual(peak_bandwidth_gbps("p2p"), 28.0)
        self.assertEqual(peak_bandwidth_gbps("collective_8pe"), 196.0)

    def test_unknown_mode(self):
        with self.assertRaises(KeyError):
            peak_bandwidth_gbps("nvlink")


class FormulaTest(unittest.TestCase):
    def test_algo_bandwidth(self):
        # 1 MB / 1000 us = 1 MB / 1e-3 s = 1e6 B / 1e-3 s = 1e9 B/s = 1 GB/s
        self.assertAlmostEqual(algo_bandwidth_gbps(1_000_000, 1000.0), 1.0)

    def test_bus_and_utilization(self):
        bus = bus_bandwidth_gbps(10.0, 1.75)
        self.assertAlmostEqual(bus, 17.5)
        self.assertAlmostEqual(utilization_pct(bus, 28.0), 62.5)

    def test_ops_per_s(self):
        self.assertAlmostEqual(ops_per_s(1, 2.0), 500_000.0)

    def test_invalid_latency(self):
        with self.assertRaises(ValueError):
            algo_bandwidth_gbps(1024, 0)


class PayloadTest(unittest.TestCase):
    def test_alltoall(self):
        self.assertEqual(
            logical_payload_bytes("AllToAll", n_pes=8, shard_elems=1024, dtype_size=2),
            8 * 1024 * 2,
        )

    def test_dispatch(self):
        self.assertEqual(
            logical_payload_bytes("dispatch", local_tokens=100, hidden=64), 100 * 64 * 2
        )

    def test_p2p(self):
        self.assertEqual(logical_payload_bytes("P2P", p2p_bytes=4096), 4096)

    def test_unknown(self):
        with self.assertRaises(KeyError):
            logical_payload_bytes("Nope")


if __name__ == "__main__":
    unittest.main()