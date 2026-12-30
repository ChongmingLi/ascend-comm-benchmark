import unittest

from bench.stats import percentile_nearest_rank, summarize_inliers, summarize_latency


class InlierTest(unittest.TestCase):
    def test_filters_outlier_when_at_least_five_samples(self):
        values = [10, 10, 10, 10, 10, 500]
        summary = summarize_inliers(values)
        self.assertEqual(summary.sample_count, 6)
        self.assertEqual(summary.retained_count, 5)
        self.assertEqual(summary.excluded_count, 1)
        self.assertEqual(summary.reason, "median_5x")
        self.assertAlmostEqual(summary.mean, 10.0)
        self.assertAlmostEqual(summary.raw_mean, sum(values) / 6)
        self.assertEqual(summary.retained_indices, (0, 1, 2, 3, 4))

    def test_no_filter_below_five_samples(self):
        summary = summarize_inliers([1, 2, 100])
        self.assertEqual(summary.reason, "fewer_than_five")
        self.assertEqual(summary.retained_count, 3)
        self.assertIsNone(summary.threshold)

    def test_no_filter_when_median_not_positive(self):
        summary = summarize_inliers([0, 0, 0, 0, 0, 9])
        self.assertEqual(summary.reason, "nonpositive_median")
        self.assertEqual(summary.retained_count, 6)

    def test_empty(self):
        summary = summarize_inliers([])
        self.assertEqual(summary.reason, "no_samples")
        self.assertIsNone(summary.mean)

    def test_non_finite_rejected(self):
        with self.assertRaises(ValueError):
            summarize_inliers([1.0, float("nan"), 2.0])

    def test_even_median_is_average(self):
        summary = summarize_inliers([1, 2, 3, 4])
        self.assertAlmostEqual(summary.median, 2.5)


class PercentileTest(unittest.TestCase):
    def test_nearest_rank(self):
        values = list(range(1, 11))  # 1..10
        self.assertEqual(percentile_nearest_rank(values, 50), 5)
        self.assertEqual(percentile_nearest_rank(values, 95), 10)
        self.assertEqual(percentile_nearest_rank(values, 100), 10)
        self.assertEqual(percentile_nearest_rank(values, 1), 1)

    def test_single_sample(self):
        self.assertEqual(percentile_nearest_rank([7.5], 99), 7.5)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            percentile_nearest_rank([], 50)


class SummarizeLatencyTest(unittest.TestCase):
    def test_fields(self):
        result = summarize_latency([1, 2, 3, 4, 5, 100])
        self.assertEqual(result["min"], 1)
        self.assertEqual(result["p95"], 100)
        self.assertIn("inlier", result)
        self.assertEqual(result["inlier"]["policy"], "median_5x_min5_v1")


if __name__ == "__main__":
    unittest.main()