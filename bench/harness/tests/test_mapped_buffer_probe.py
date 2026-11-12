"""The mapped-buffer probe's reading of its child and its verdicts on given
figures. The probe itself needs the GPU and the built child and is not run
here."""

from __future__ import annotations

import subprocess
import unittest

from bench.harness import readers
from bench.harness.probes import mapped_buffer_probe as probe

GIB = 2**30


def memory(footprint: int, resident: int) -> readers.ProcessMemory:
    return readers.ProcessMemory(peak_footprint_bytes=footprint, footprint_bytes=footprint, resident_bytes=resident)


class ReplyTest(unittest.TestCase):
    def test_an_ok_reply_yields_its_fields(self):
        self.assertEqual(
            probe.parse_reply("ok\tdevice=Apple M2 Max\tgpu_family=8\tpage_size=16384\n"),
            {"device": "Apple M2 Max", "gpu_family": "8", "page_size": "16384"},
        )
        self.assertEqual(probe.parse_reply("ok\n"), {})

    def test_an_error_reply_raises_with_the_message(self):
        with self.assertRaises(probe.ChildStageError) as raised:
            probe.parse_reply("error\tMetal did not wrap 1073741824 bytes at 0x1000\n")
        self.assertEqual(str(raised.exception), "Metal did not wrap 1073741824 bytes at 0x1000")

    def test_anything_else_is_a_probe_error(self):
        with self.assertRaises(probe.ProbeError):
            probe.parse_reply("thread 'main' panicked\n")
        with self.assertRaises(probe.ProbeError):
            probe.parse_reply("ok\tno-value\n")


class VerdictTest(unittest.TestCase):
    def test_growth_by_the_known_size_matches(self):
        self.assertEqual(probe.reading_verdict(GIB, GIB), probe.MATCHES)
        self.assertEqual(probe.reading_verdict(GIB + 131_072, GIB), probe.MATCHES)

    def test_growth_far_below_undercounts_and_far_above_overcounts(self):
        self.assertEqual(probe.reading_verdict(131_072, GIB), probe.UNDERCOUNTS)
        self.assertEqual(probe.reading_verdict(GIB, 2 * GIB), probe.UNDERCOUNTS)
        self.assertEqual(probe.reading_verdict(2 * GIB, GIB), probe.OVERCOUNTS)

    def test_with_nothing_known_only_bookkeeping_growth_matches(self):
        self.assertEqual(probe.reading_verdict(65_536, 0), probe.MATCHES)
        self.assertEqual(probe.reading_verdict(GIB, 0), probe.OVERCOUNTS)

    def test_the_four_candidates_against_two_buffers(self):
        # Two figures that each count one of the two buffers: each undercounts,
        # the larger undercounts, their sum matches.
        readings = probe.figures_against(2 * GIB, footprint_growth=GIB, resident_growth=GIB)
        self.assertEqual(readings["footprint"]["verdict"], probe.UNDERCOUNTS)
        self.assertEqual(readings["resident"]["verdict"], probe.UNDERCOUNTS)
        self.assertEqual(readings["larger"]["verdict"], probe.UNDERCOUNTS)
        self.assertEqual(readings["sum"]["verdict"], probe.MATCHES)
        self.assertEqual(readings["sum"]["growth_bytes"], 2 * GIB)


class StageRecordTest(unittest.TestCase):
    def test_a_stage_states_its_known_sizes_and_both_growths(self):
        start = memory(footprint=100, resident=50)
        before = memory(footprint=100 + GIB, resident=50)
        after = memory(footprint=100 + GIB, resident=50 + GIB)
        record = probe.stage_record(
            "cpu_read_mapping", {"mapped_file": GIB, "gpu_buffer": 0}, {"checksum": "7"}, None, start, before, after
        )
        self.assertEqual(record["known_bytes"], {"mapped_file": GIB, "gpu_buffer": 0, "total": GIB})
        self.assertEqual(record["growth_in_stage"], {"footprint_bytes": 0, "resident_bytes": GIB})
        self.assertEqual(record["growth_since_start"]["footprint"]["verdict"], probe.MATCHES)
        self.assertEqual(record["growth_since_start"]["resident"]["verdict"], probe.MATCHES)
        self.assertEqual(record["growth_since_start"]["sum"]["verdict"], probe.OVERCOUNTS)
        self.assertEqual(record["memory"]["resident_bytes"], 50 + GIB)
        self.assertIsNone(record["error"])


class ToolReportTest(unittest.TestCase):
    def test_a_tool_that_ran_is_reported_with_the_lines_of_interest(self):
        completed = subprocess.CompletedProcess(
            ["vmmap"], 0, stdout="REGION TYPE\nmapped file  1.0G\nIOAccelerator  1.0G\nStack 8K\n", stderr=""
        )
        report = probe.tool_report("vmmap_summary", completed, None)
        self.assertTrue(report["works_without_sudo"])
        self.assertEqual(report["lines_about_mapped_file_and_gpu"], ["mapped file  1.0G", "IOAccelerator  1.0G"])

    def test_a_tool_that_failed_or_could_not_run_is_reported_so(self):
        failed = subprocess.CompletedProcess(["footprint"], 1, stdout="", stderr="footprint: Operation not permitted")
        self.assertFalse(probe.tool_report("footprint", failed, None)["works_without_sudo"])
        missing = probe.tool_report("footprint", None, "footprint could not be run: No such file")
        self.assertFalse(missing["works_without_sudo"])
        self.assertIn("could not be run", missing["error"])


if __name__ == "__main__":
    unittest.main()
