"""The readers: parsing on given registry output, the sampler on a stand-in
reading, and the memory reading on this test process and a child of it. No
test starts `ioreg` or touches the GPU."""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
import unittest

from bench.harness import readers

CLIENTS = plistlib.dumps(
    [
        {"IOUserClientCreator": "pid 507, WindowServer", "AppUsage": []},
        {
            "IOUserClientCreator": "pid 507, WindowServer",
            "AppUsage": [
                {"API": "Metal", "accumulatedGPUTime": 1_000, "lastSubmittedTime": 5},
                {"API": "Metal", "accumulatedGPUTime": 234, "lastSubmittedTime": 6},
            ],
        },
        {
            "IOUserClientCreator": "pid 4242, python3.11",
            "AppUsage": [{"API": "Metal", "accumulatedGPUTime": 3_856_173_459, "lastSubmittedTime": 7}],
        },
        {"IOUserClientCreator": "pid 4242, python3.11", "AppUsage": [{"API": "Metal"}]},
        {"IOClass": "AGXDeviceUserClient"},
    ]
)


class GpuTimeTest(unittest.TestCase):
    def test_the_time_is_summed_over_all_entries_of_a_process(self):
        clients = readers.parse_gpu_clients(CLIENTS)
        self.assertEqual(clients[507], readers.GpuTime(connections=2, nanoseconds=1_234))
        self.assertEqual(clients[4242], readers.GpuTime(connections=2, nanoseconds=3_856_173_459))
        self.assertEqual(set(clients), {507, 4242})

    def test_no_entry_at_all_reads_as_no_process(self):
        self.assertEqual(readers.parse_gpu_clients(b""), {})

    def test_output_that_is_no_property_list_is_an_error(self):
        with self.assertRaises(readers.ReaderError):
            readers.parse_gpu_clients(b"+-o AGXDeviceUserClient  <class AGXDeviceUserClient>")
        with self.assertRaises(readers.ReaderError):
            readers.parse_gpu_clients(plistlib.dumps({"not": "an array"}))


class SystemGpuTest(unittest.TestCase):
    STATISTICS = {
        "Device Utilization %": 97,
        "In use system memory": 345_931_776,
        "Alloc system memory": 3_611_394_048,
        "Renderer Utilization %": 1,
    }

    def test_the_performance_statistics_are_read(self):
        plist = plistlib.dumps([{"IOClass": "AGXAcceleratorG14X", "PerformanceStatistics": self.STATISTICS}])
        self.assertEqual(
            readers.parse_system_gpu(plist),
            readers.SystemGpu(utilisation_percent=97.0, in_use_bytes=345_931_776, allocated_bytes=3_611_394_048),
        )

    def test_exactly_one_gpu_is_expected(self):
        for entries in ([], [{"IOClass": "x"}], [{"PerformanceStatistics": self.STATISTICS}] * 2):
            with self.subTest(entries=len(entries)):
                with self.assertRaises(readers.ReaderError):
                    readers.parse_system_gpu(plistlib.dumps(entries))

    def test_a_missing_key_is_an_error(self):
        statistics = dict(self.STATISTICS)
        del statistics["Device Utilization %"]
        with self.assertRaises(readers.ReaderError):
            readers.parse_system_gpu(plistlib.dumps([{"PerformanceStatistics": statistics}]))


class SamplerTest(unittest.TestCase):
    def test_samples_are_taken_until_stop(self):
        import threading

        enough = threading.Event()
        values = iter(range(10, 10_000))

        def read() -> readers.SystemGpu:
            value = next(values)
            if value >= 12:
                enough.set()
            return readers.SystemGpu(float(value), 0, 0)

        sampler = readers.SystemGpuSampler(interval_seconds=0.001, read=read).start()
        self.assertTrue(enough.wait(timeout=10))
        samples = sampler.stop()
        self.assertEqual(list(samples[:3]), [10.0, 11.0, 12.0])

    def test_a_load_shorter_than_the_interval_yields_no_sample(self):
        sampler = readers.SystemGpuSampler(interval_seconds=60.0, read=lambda: self.fail("read")).start()
        self.assertEqual(sampler.stop(), ())

    def test_a_failed_reading_is_raised_at_stop(self):
        import threading

        failed = threading.Event()

        def read() -> readers.SystemGpu:
            failed.set()
            raise readers.ReaderError("ioreg exited 1")

        sampler = readers.SystemGpuSampler(interval_seconds=0.001, read=read).start()
        self.assertTrue(failed.wait(timeout=10))
        with self.assertRaises(readers.ReaderError):
            sampler.stop()


@unittest.skipUnless(sys.platform == "darwin", "proc_pid_rusage and wait4 in bytes are macOS")
class ProcessMemoryTest(unittest.TestCase):
    def test_the_own_process_is_read(self):
        memory = readers.process_memory(os.getpid())
        self.assertGreater(memory.footprint_bytes, 0)
        self.assertGreater(memory.resident_bytes, 0)
        self.assertGreaterEqual(memory.peak_footprint_bytes, memory.footprint_bytes)

    def test_a_child_is_read_while_it_lives_and_reaped_with_its_peak(self):
        child = subprocess.Popen(
            [sys.executable, "-B", "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
        )
        try:
            memory = readers.process_memory(child.pid)
            self.assertGreater(memory.peak_footprint_bytes, 0)
        finally:
            child.stdin.close()
            ended = readers.reap_child(child)
        self.assertEqual(ended.returncode, 0)
        # macOS states ru_maxrss in bytes; an interpreter is far above a megabyte.
        self.assertGreater(ended.peak_resident_bytes, 2**20)
        self.assertEqual(child.returncode, 0)
        self.assertEqual(child.wait(), 0)
        with self.assertRaises(readers.ReaderError):
            readers.reap_child(child)

    def test_a_process_that_does_not_exist_is_an_error(self):
        child = subprocess.Popen([sys.executable, "-B", "-c", "pass"])
        child.wait()
        with self.assertRaises(readers.ReaderError):
            readers.process_memory(child.pid)


if __name__ == "__main__":
    unittest.main()
