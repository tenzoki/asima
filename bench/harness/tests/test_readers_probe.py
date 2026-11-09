"""The verdicts of the readers probe on given figures. The probe itself needs
the GPU and is not run here."""

from __future__ import annotations

import unittest

from bench.harness.probes import readers_probe as probe

SIZE = 512 * 2**20


def load(share: float, mean: float | None) -> dict:
    return {"gpu_share_if_nanoseconds": share, "system_utilisation_mean_percent": mean}


class UnitVerdictTest(unittest.TestCase):
    def test_a_share_that_agrees_with_the_system_wide_reading_confirms(self):
        self.assertEqual(probe.unit_verdict([load(0.94, 97.5), load(0.955, 97.5)]), probe.CONFIRMED)

    def test_another_unit_refutes(self):
        # Ticks of 125/3 ns would give a share of about 0.023, microseconds 0.001.
        self.assertEqual(probe.unit_verdict([load(0.023, 97.0), load(0.023, 98.0)]), probe.REFUTED)
        self.assertEqual(probe.unit_verdict([load(0.001, 97.0), load(0.001, 98.0)]), probe.REFUTED)
        self.assertEqual(probe.unit_verdict([load(970.0, 97.0), load(980.0, 98.0)]), probe.REFUTED)

    def test_a_share_between_the_bands_is_inconclusive(self):
        self.assertEqual(probe.unit_verdict([load(0.5, 97.0), load(0.5, 97.0)]), probe.INCONCLUSIVE)

    def test_loads_that_disagree_with_each_other_are_inconclusive(self):
        self.assertEqual(probe.unit_verdict([load(0.95, 97.0), load(0.001, 97.0)]), probe.INCONCLUSIVE)

    def test_a_load_the_system_wide_reading_does_not_show_is_inconclusive(self):
        self.assertEqual(probe.unit_verdict([load(0.95, None)]), probe.INCONCLUSIVE)
        self.assertEqual(probe.unit_verdict([load(0.05, 5.0)]), probe.INCONCLUSIVE)
        self.assertEqual(probe.unit_verdict([]), probe.INCONCLUSIVE)


class MemoryVerdictTest(unittest.TestCase):
    def test_growth_by_the_size_means_counted(self):
        self.assertEqual(probe.counts_verdict(SIZE, SIZE), probe.CONFIRMED)
        self.assertEqual(probe.leaves_out_verdict(SIZE, SIZE), probe.REFUTED)

    def test_no_growth_means_left_out(self):
        self.assertEqual(probe.counts_verdict(65_536, SIZE), probe.REFUTED)
        self.assertEqual(probe.leaves_out_verdict(65_536, SIZE), probe.CONFIRMED)

    def test_growth_by_half_the_size_is_inconclusive(self):
        self.assertEqual(probe.counts_verdict(SIZE // 2, SIZE), probe.INCONCLUSIVE)
        self.assertEqual(probe.leaves_out_verdict(SIZE // 2, SIZE), probe.INCONCLUSIVE)


if __name__ == "__main__":
    unittest.main()
