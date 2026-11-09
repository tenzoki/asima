"""Median, spread and the lead test of the spec's protocol step 7."""

from __future__ import annotations

import unittest

from bench.harness import stats


def summary(median: float, spread: float) -> stats.Summary:
    return stats.Summary(runs=10, median=median, spread=spread, fastest=median, slowest=median + spread)


class SummaryTest(unittest.TestCase):
    def test_median_of_ten_runs_is_the_mean_of_the_two_middle_ones(self):
        self.assertEqual(stats.median([10, 1, 2, 3, 4, 6, 7, 8, 9, 5]), 5.5)

    def test_median_of_an_odd_number(self):
        self.assertEqual(stats.median([3.0, 1.0, 2.0]), 2.0)

    def test_spread_is_slowest_minus_fastest(self):
        self.assertEqual(stats.spread([2.0, 5.0, 3.5]), 3.0)
        self.assertEqual(stats.spread([4.0]), 0.0)

    def test_summarise(self):
        result = stats.summarise([2.0, 4.0, 3.0, 9.0])
        self.assertEqual(result, stats.Summary(runs=4, median=3.5, spread=7.0, fastest=2.0, slowest=9.0))

    def test_no_values_is_an_error(self):
        with self.assertRaises(ValueError):
            stats.median([])
        with self.assertRaises(ValueError):
            stats.spread([])


class LeadTestTest(unittest.TestCase):
    def test_a_lower_median_with_a_gap_above_both_spreads_leads(self):
        result = stats.lead_test(summary(10.0, 0.5), summary(12.0, 1.5))
        self.assertTrue(result.leads)
        self.assertEqual(result.gap, 2.0)
        self.assertEqual(result.larger_spread, 1.5)

    def test_the_larger_of_the_two_spreads_decides(self):
        self.assertFalse(stats.lead_test(summary(10.0, 2.5), summary(12.0, 0.1)).leads)
        self.assertFalse(stats.lead_test(summary(10.0, 0.1), summary(12.0, 2.5)).leads)

    def test_a_gap_equal_to_the_larger_spread_is_no_lead(self):
        self.assertFalse(stats.lead_test(summary(10.0, 2.0), summary(12.0, 1.0)).leads)

    def test_a_higher_or_equal_median_never_leads(self):
        slower = stats.lead_test(summary(12.0, 0.0), summary(10.0, 0.0))
        self.assertFalse(slower.leads)
        self.assertEqual(slower.gap, -2.0)
        self.assertFalse(stats.lead_test(summary(10.0, 0.0), summary(10.0, 0.0)).leads)


if __name__ == "__main__":
    unittest.main()
