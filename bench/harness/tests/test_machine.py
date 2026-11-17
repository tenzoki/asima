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

    def test_the_load_average_has_to_be_under_the_bar_of_three_by_default(self):
        # 3.0 is the user's ruling of 2026-11-10; 1.0 was the report's value.
        self.assertEqual(machine.DEFAULT_MAX_LOAD_AVERAGE, 3.0)
        self.assertEqual(machine.REPORT_MAX_LOAD_AVERAGE, 1.0)
        self.assertEqual(self.failures(load_average_1m=2.5), ())
        self.assertEqual(len(self.failures(load_average_1m=3.0)), 1)
        self.assertIn("load average 3.37 is not under 3.0", self.failures(load_average_1m=3.37)[0])

    def test_a_lower_bar_refuses_what_the_default_passes(self):
        state = dataclasses.replace(READY, load_average_1m=2.5)
        (failure,) = machine.failures(state, machine.Bars(load_max=1.0))
        self.assertIn("load average 2.50 is not under 1.0", failure)

    def test_the_environment_overrides_the_load_bar_and_nothing_else(self):
        self.assertEqual(machine.bars_in_force({}), machine.Bars(load_max=3.0, gpu_max_percent=5.0))
        self.assertEqual(machine.bars_in_force({machine.LOAD_MAX_VARIABLE: "1.5"}), machine.Bars(load_max=1.5, gpu_max_percent=5.0))
        for bad in ("", "three", "0", "-1"):
            with self.subTest(value=bad):
                with self.assertRaises(machine.MachineError):
                    machine.bars_in_force({machine.LOAD_MAX_VARIABLE: bad})

    def test_the_idle_gpu_has_to_read_under_five_percent(self):
        self.assertEqual(len(self.failures(gpu_utilisation_percent=5.0)), 1)
        self.assertIn("GPU reads 40 percent", self.failures(gpu_utilisation_percent=40.0)[0])

    def test_every_failed_check_is_named(self):
        found = self.failures(power_source="Battery Power", load_average_1m=4.0, gpu_utilisation_percent=9.0)
        self.assertEqual(len(found), 3)


class WaitingCheckTest(unittest.TestCase):
    """The waiting check against readings a test supplies. The clock advances
    by the interval on every sleep, so the seconds waited are the readings
    taken less one."""

    def wait(self, readings, limit_seconds=600.0, bars=None):
        clock = [0.0]
        taken = iter(readings)

        def read():
            load, gpu = next(taken)
            return machine.Reading(load_average_1m=load, gpu_utilisation_percent=gpu)

        def sleep(seconds):
            clock[0] += seconds

        return machine.wait_for_idle(
            read, bars=bars or machine.Bars(), sleep=sleep, clock=lambda: clock[0], limit_seconds=limit_seconds
        )

    def test_an_idle_machine_passes_at_the_third_reading(self):
        wait = self.wait([(0.5, 1.0), (0.4, 2.0), (0.3, 0.0), (9.0, 99.0)])
        self.assertTrue(wait.passed)
        self.assertEqual(wait.seconds, 2.0)
        self.assertEqual([reading.load_average_1m for reading in wait.last_readings], [0.5, 0.4, 0.3])

    def test_a_busy_reading_restarts_the_count(self):
        # The GPU spikes once after two idle readings; three idle readings
        # follow, so the check passes at the sixth reading.
        wait = self.wait([(0.5, 1.0), (0.4, 2.0), (0.4, 98.0), (0.4, 1.0), (0.4, 1.0), (0.4, 1.0)])
        self.assertTrue(wait.passed)
        self.assertEqual(wait.seconds, 5.0)
        self.assertEqual([reading.gpu_utilisation_percent for reading in wait.last_readings], [1.0, 1.0, 1.0])

    def test_a_load_average_at_the_bar_is_not_idle(self):
        wait = self.wait([(3.0, 0.0), (2.5, 0.0), (2.5, 0.0), (2.5, 0.0)])
        self.assertTrue(wait.passed)
        self.assertEqual(wait.seconds, 3.0)

    def test_the_bar_of_the_report_refuses_a_reading_of_two_and_a_half(self):
        wait = self.wait([(2.5, 0.0)] * 6, limit_seconds=4.0, bars=machine.Bars(load_max=1.0))
        self.assertFalse(wait.passed)
        wait = self.wait([(0.9, 0.0)] * 3, bars=machine.Bars(load_max=1.0))
        self.assertTrue(wait.passed)

    def test_the_wait_refuses_after_the_limit(self):
        wait = self.wait([(2.0, 50.0)] * 20, limit_seconds=10.0)
        self.assertFalse(wait.passed)
        self.assertEqual(wait.seconds, 10.0)
        self.assertEqual(len(wait.last_readings), 3)
        self.assertEqual(wait.last_readings[-1].load_average_1m, 2.0)

    def test_the_limit_is_ten_minutes_at_one_reading_per_second(self):
        self.assertEqual(machine.WAIT_LIMIT_SECONDS, 600.0)
        self.assertEqual(machine.READING_INTERVAL_SECONDS, 1.0)
        self.assertEqual(machine.CONSECUTIVE_READINGS, 3)

    def test_the_wait_enters_the_record(self):
        wait = self.wait([(0.5, 1.0)] * 3)
        record = machine.MachineReport(READY, checked=True, failures=(), wait=wait).as_record()
        self.assertEqual(record["wait"]["seconds"], 2.0)
        self.assertTrue(record["wait"]["passed"])
        self.assertEqual(len(record["wait"]["last_readings"]), 3)
        self.assertEqual(record["wait"]["last_readings"][0], {"load_average_1m": 0.5, "gpu_utilisation_percent": 1.0})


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
        # A report that did not wait says so.
        self.assertIsNone(record["wait"])

    def test_the_record_carries_the_bars_in_force(self):
        record = machine.MachineReport(READY, checked=True, failures=()).as_record()
        self.assertEqual((record["load_max"], record["gpu_max_percent"]), (3.0, 5.0))
        lowered = machine.MachineReport(READY, checked=True, failures=(), bars=machine.Bars(load_max=1.0)).as_record()
        self.assertEqual((lowered["load_max"], lowered["gpu_max_percent"]), (1.0, 5.0))



class IdentityTest(unittest.TestCase):
    def test_the_id_is_the_lowercased_brand_with_hyphens_and_the_memory_in_gib(self):
        self.assertEqual(machine.machine_id("Apple M2 Max", 64 * 2**30), "apple-m2-max-64gb")
        self.assertEqual(machine.machine_id("Apple M3 Max", 128 * 2**30), "apple-m3-max-128gb")
        self.assertEqual(machine.machine_id("  Apple   M4 Pro ", 24 * 2**30), "apple-m4-pro-24gb")

    def test_the_two_measurement_machines_and_their_chip_classes(self):
        self.assertEqual(machine.MEASUREMENT_MACHINES, {"apple-m2-max-64gb": "m2", "apple-m3-max-128gb": "m3"})
        self.assertEqual(machine.Identity("Apple M3 Max", 128 * 2**30).chip_class, "m3")
        # Any other Mac has an id and no class.
        other = machine.Identity("Apple M4 Pro", 24 * 2**30)
        self.assertEqual((other.id, other.chip_class), ("apple-m4-pro-24gb", None))

    def test_the_identity_block_names_nothing_but_the_chip_and_the_memory(self):
        self.assertEqual(
            machine.Identity("Apple M2 Max", 64 * 2**30).as_record(),
            {"id": "apple-m2-max-64gb", "chip": "Apple M2 Max", "memory_bytes": 64 * 2**30, "chip_class": "m2"},
        )

    def test_an_empty_brand_or_no_memory_has_no_id(self):
        for chip, memory in (("", 2**30), ("Apple M2", 0), ("Apple M2", -1)):
            with self.subTest(chip=chip, memory=memory), self.assertRaises(machine.MachineError):
                machine.machine_id(chip, memory)

    def test_the_report_names_the_machine_and_its_class(self):
        record = machine.MachineReport(READY, checked=True, failures=()).as_record()
        self.assertEqual((record["id"], record["chip_class"]), ("apple-m2-max-64gb", "m2"))

    def test_a_stand_in_check_stands_in_for_the_identity(self):
        report = machine.MachineReport(dataclasses.replace(READY, chip="Apple M3 Max", memory_bytes=128 * 2**30), True, ())
        given = machine.Identity("Apple M4 Pro", 24 * 2**30)
        self.assertEqual(machine.identity_reader(lambda: given, lambda: report)(), given)
        self.assertEqual(machine.identity_reader(None, lambda: report)().id, "apple-m3-max-128gb")
        self.assertIs(machine.identity_reader(None, None), machine.identify)


if __name__ == "__main__":
    unittest.main()
