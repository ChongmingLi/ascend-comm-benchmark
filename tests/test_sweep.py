import unittest

from bench.sweep import (
    BUF_ALIGN_LINE,
    align_endpoint,
    build_size_ladder,
    exponent_ladder,
    generate_data_sizes,
    is_power_of_two,
    size_to_exponent,
)


class AlignEndpointTest(unittest.TestCase):
    def test_below_line_aligns_to_ranks(self):
        # 8 B, ranks=2 -> alignment=2 -> 8
        self.assertEqual(align_endpoint(8, 2), 8)
        # 3 B 被抬到 ranks=2 的倍数
        self.assertEqual(align_endpoint(3, 2), 2)
        # value 先不小于 ranks
        self.assertEqual(align_endpoint(1, 8), 8)

    def test_above_line_aligns_to_ranks_times_512(self):
        value = 32 * 1024 * 1024
        self.assertGreater(value, BUF_ALIGN_LINE)
        self.assertEqual(align_endpoint(value, 8), value)  # 已是 4096 的倍数
        self.assertEqual(align_endpoint(value + 1, 8), value)

    def test_invalid_ranks(self):
        with self.assertRaises(ValueError):
            align_endpoint(8, 0)


class GenerateDataSizesTest(unittest.TestCase):
    def test_p2p_ladder(self):
        self.assertEqual(generate_data_sizes(8, 64, 2, "P2P", 2), [8, 16, 32, 64])

    def test_collective_endpoint_alignment(self):
        # AllGather 属于 ALIGN_OPERATORS，端点先对齐到 ranks
        sizes = generate_data_sizes(3, 64, 2, "AllGather", 8)
        self.assertEqual(sizes[0], 8)

    def test_max_less_than_min(self):
        with self.assertRaises(ValueError):
            generate_data_sizes(64, 8, 2, "P2P", 2)

    def test_non_advancing_factor(self):
        with self.assertRaises(ValueError):
            generate_data_sizes(8, 64, 1.0, "P2P", 2)


class LadderTest(unittest.TestCase):
    def test_exponent_ladder(self):
        self.assertEqual(exponent_ladder(3, 5), [8, 16, 32])

    def test_power_of_two_helpers(self):
        self.assertTrue(is_power_of_two(1024))
        self.assertFalse(is_power_of_two(1000))
        self.assertEqual(size_to_exponent(1024), 10)
        with self.assertRaises(ValueError):
            size_to_exponent(1000)

    def test_build_ladder_dedup_and_extra_points(self):
        sizes = build_size_ladder(8, 4096, 2, "P2P", 2)
        self.assertEqual(sizes, [8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096])
        # 额外对齐点在范围内但不在 2^k 上时应被插入
        sizes = build_size_ladder(8, 4096, 2, "P2P", 2, extra_points=(3000,))
        self.assertIn(3000, sizes)
        self.assertEqual(sizes, sorted(set(sizes)))


if __name__ == "__main__":
    unittest.main()