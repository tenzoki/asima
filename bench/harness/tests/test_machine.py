"""The machine checks on given states. No test reads the machine."""

from __future__ import annotations

import dataclasses
import unittest

from bench.harness import machine

READY = machine.MachineState(
    chip="Apple M2 Max",
    memory_bytes=64 * 2**30,
    os_version="27.2",
    power_source="AC Power",
    load_average_1m=0.99,
    gpu_utilisation_percent=4.0,
)


class PowerSourceTest(unittest.TestCase):
    def test_mains_power(self):
        output = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t78%; AC attached; not charging present: true\n"
        self.assertEqual(machine.parse_power_source(output), machine.MAINS_POWER)

    def test_battery_power(self):
        output = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t77%; discharging; 5:10 remaining present: true\n"
        self.assertEqual(machine.parse_power_source(output), "Battery Power")

    def test_output_without_a_power_source_is_an_error(self):
        with self.assertRaises(machine.MachineError):
            machine.parse_power_source("")


class ChecksTest(unittest.TestCase):
    def failures(self, **changes) -> tuple[str, ...]:
        return machine.failures(dataclasses.replace(READY, **changes))

    def test_a_ready_machine_fails_no_check(self):
        self.assertEqual(machine.failures(READY), ())

    def test_battery_power_fails(self):
        (failure,) = self.failures(power_source="Battery Power")
        self.assertIn("not on mains power", failure)

    def test_the_load_average_has_to_be_under_one(self):
        self.assertEqual(len(self.failures(load_average_1m=1.0)), 1)
        self.assertIn("load average 1.37", self.failures(load_average_1m=1.37)[0])

    def test_the_idle_gpu_has_to_read_under_five_percent(self):
        self.assertEqual(len(self.failures(gpu_utilisation_percent=5.0)), 1)
        self.assertIn("GPU reads 40 percent", self.failures(gpu_utilisation_percent=40.0)[0])

    def test_every_failed_check_is_named(self):
        found = self.failures(power_source="Battery Power", load_average_1m=2.0, gpu_utilisation_percent=9.0)
        self.assertEqual(len(found), 3)


class ReportTest(unittest.TestCase):
    def test_a_checked_state_without_failures_is_ready(self):
        self.assertTrue(machine.MachineReport(READY, checked=True, failures=()).ready)
        self.assertFalse(machine.MachineReport(READY, checked=True, failures=("x",)).ready)
        self.assertFalse(machine.MachineReport(READY, checked=False, failures=()).ready)

    def test_the_record_carries_state_and_outcome(self):
        record = machine.MachineReport(READY, checked=True, failures=("x",)).as_record()
        self.assertEqual(record["chip"], "Apple M2 Max")
        self.assertEqual(record["power_source"], "AC Power")
        self.assertEqual(record["load_average_1m"], 0.99)
        self.assertEqual(record["gpu_utilisation_percent"], 4.0)
        self.assertEqual((record["checked"], record["failures"]), (True, ["x"]))


if __name__ == "__main__":
    unittest.main()
