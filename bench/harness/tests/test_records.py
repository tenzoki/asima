"""The record check, the record file and the command line of `records`."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from bench.harness import protocol, records
from bench.harness.tests.fakes import FakeAdapter, FakeReaders, embed_set, generate_set, ready_machine

STARTED = datetime(2026, 11, 9, 20, 15, 0, tzinfo=timezone.utc)


def session_record(request_set, **options) -> dict:
    adapters = [FakeAdapter("a", [], **options)]
    session = protocol.Session(
        model="test-model",
        request_set=request_set,
        adapters=adapters,
        started=STARTED,
        readers=FakeReaders(adapters),
        machine_check=ready_machine,
    )
    return session.run().records[0]


NOT_RUN = dict(
    status=records.STATUS_CANNOT_RUN,
    model="test-model",
    project="a",
    session_id="20261109T201500Z",
    date="2026-11-09T20:15:00Z",
    dry=True,
    request_set=embed_set(),
    reason="no route for the architecture",
)


def not_run(status=records.STATUS_CANNOT_RUN) -> dict:
    return records.not_run_record(**{**NOT_RUN, "status": status})


class CheckTest(unittest.TestCase):
    def setUp(self):
        self.timed = session_record(generate_set())

    def changed(self, change) -> list[str]:
        record = copy.deepcopy(self.timed)
        change(record)
        return records.problems(record)

    def test_records_of_every_status_pass(self):
        self.assertEqual(records.problems(self.timed), [])
        self.assertEqual(records.problems(session_record(embed_set())), [])
        self.assertEqual(records.problems(session_record(generate_set(), misses_on=[1, 2])), [])
        self.assertEqual(records.problems(not_run(records.STATUS_CANNOT_RUN)), [])
        self.assertEqual(records.problems(not_run(records.STATUS_DOES_NOT_TAKE_PART)), [])

    def test_a_record_survives_json(self):
        self.assertEqual(records.problems(json.loads(json.dumps(self.timed))), [])

    def test_something_that_is_no_object_is_refused(self):
        self.assertEqual(records.problems([]), ["the record is not a JSON object"])

    def test_an_unknown_status_is_refused(self):
        found = self.changed(lambda record: record.update(status="finished"))
        self.assertEqual(len(found), 1)
        self.assertIn("status", found[0])

    def test_a_not_run_record_needs_its_reason(self):
        record = not_run()
        del record["reason"]
        self.assertEqual(records.problems(record), ["reason is missing"])

    def test_a_timed_record_needs_ten_counted_runs(self):
        def drop_a_run(record):
            del record["runs"][-1]
            del record["run_seconds"][-1]

        self.assertIn("a timed record needs 10 counted runs, this one has 9", self.changed(drop_a_run))

    def test_median_and_spread_are_recomputed(self):
        found = self.changed(lambda record: record.update(median_seconds=record["median_seconds"] + 0.5))
        self.assertEqual(found, ["median_seconds is not the median of run_seconds"])
        found = self.changed(lambda record: record.update(spread_seconds=0.0))
        self.assertEqual(found, ["spread_seconds is not slowest minus fastest of run_seconds"])

    def test_run_seconds_are_the_counted_runs(self):
        found = self.changed(lambda record: record["run_seconds"].reverse())
        self.assertIn("run_seconds is not the list of the counted runs' seconds", found)

    def test_a_run_counts_exactly_when_it_met_the_token_rule(self):
        def flip(record):
            record["runs"][0]["requests"][0]["token_rule_met"] = False

        found = self.changed(flip)
        self.assertIn("runs[0].token_rule_met is true exactly when every request met the rule", found)

    def test_the_session_mode_is_one_of_the_two(self):
        found = self.changed(lambda record: record["session"].update(mode="mixed"))
        self.assertEqual(len(found), 1)
        self.assertIn("session.mode", found[0])

    def test_dry_and_status_agree(self):
        found = self.changed(lambda record: record.update(dry=True))
        self.assertEqual(found, ['"dry" is true exactly when the status is dry'])

    def test_a_run_record_carries_its_configuration_and_a_not_run_record_none(self):
        self.assertEqual(self.timed["configuration"], "default")
        self.assertEqual(session_record(embed_set(), configuration="q4_k_m")["configuration"], "q4_k_m")
        self.assertNotIn("configuration", not_run())
        found = self.changed(lambda record: record.pop("configuration"))
        self.assertEqual(found, ["configuration is missing"])
        found = self.changed(lambda record: record.update(configuration=""))
        self.assertEqual(len(found), 1)
        self.assertIn("configuration", found[0])

    def test_a_missing_field_is_named(self):
        for key in ("project_version", "settings", "model_files", "loading_seconds", "gpu", "memory", "machine", "token_rule", "first_piece_seconds"):
            with self.subTest(key=key):
                found = self.changed(lambda record: record.pop(key))
                self.assertTrue(any(key in problem for problem in found), found)

    def test_both_memory_figures_are_required(self):
        found = self.changed(lambda record: record["memory"].update(peak_resident_bytes=None))
        self.assertEqual(found, ["memory.peak_resident_bytes is null"])

    def test_the_model_file_needs_a_sha_256(self):
        found = self.changed(lambda record: record["model_files"][0].update(sha256="abc"))
        self.assertEqual(len(found), 1)
        self.assertIn("model_files[0].sha256", found[0])

    def test_check_raises_with_every_problem(self):
        record = copy.deepcopy(self.timed)
        record["median_seconds"] = 0.0
        record["session"]["mode"] = "mixed"
        with self.assertRaises(records.RecordError) as raised:
            records.check(record)
        self.assertIn("median_seconds", str(raised.exception))
        self.assertIn("session.mode", str(raised.exception))


class FileTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.record = session_record(embed_set())

    def test_the_file_is_named_by_session_and_project(self):
        path = records.write(self.record, self.directory / "model")
        self.assertEqual(path, self.directory / "model" / "20261109T201500Z-a.json")
        text = path.read_text(encoding="utf-8")
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(records.read(path), self.record)

    def test_a_record_file_is_never_overwritten(self):
        records.write(self.record, self.directory)
        with self.assertRaises(FileExistsError):
            records.write(self.record, self.directory)

    def test_an_invalid_record_is_not_written(self):
        self.record["median_seconds"] = -1.0
        with self.assertRaises(records.RecordError):
            records.write(self.record, self.directory)
        self.assertEqual(list(self.directory.iterdir()), [])

    def run_check(self, *paths) -> tuple[int, str, str]:
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = records.main(["--check", *map(str, paths)])
        return code, output.getvalue(), errors.getvalue()

    def test_the_command_line_checks_files_and_directories(self):
        path = records.write(self.record, self.directory / "model")
        records.write(not_run(), self.directory / "other")
        code, output, errors = self.run_check(self.directory)
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("timed", output)
        self.assertIn("cannot_run", output)
        self.assertEqual(self.run_check(path)[0], 0)

    def test_the_command_line_fails_on_a_changed_record(self):
        path = records.write(self.record, self.directory)
        changed = json.loads(path.read_text(encoding="utf-8"))
        changed["run_seconds"][0] += 1.0
        path.write_text(json.dumps(changed), encoding="utf-8")
        code, _, errors = self.run_check(path)
        self.assertEqual(code, 1)
        self.assertIn("run_seconds", errors)

    def test_the_command_line_fails_on_no_file_and_on_no_json(self):
        self.assertEqual(self.run_check(self.directory)[0], 1)
        (self.directory / "broken.json").write_text("{", encoding="utf-8")
        code, _, errors = self.run_check(self.directory)
        self.assertEqual(code, 1)
        self.assertIn("not a JSON file", errors)



class MachineTest(unittest.TestCase):
    """The machine a record names, the legacy rule and the lead test
    (plan `261116-2028-…`, step 30)."""

    def setUp(self):
        self.timed = session_record(embed_set())

    def test_a_new_record_names_its_machine(self):
        self.assertEqual(self.timed["machine"]["id"], "apple-m2-max-64gb")
        self.assertEqual(records.machine_of(self.timed), "apple-m2-max-64gb")
        cannot = records.not_run_record(**{**NOT_RUN, "machine": {"id": "apple-m3-max-128gb", "chip": "Apple M3 Max"}})
        self.assertEqual(records.problems(cannot), [])
        self.assertEqual(records.machine_of(cannot), "apple-m3-max-128gb")

    def test_a_record_without_an_id_is_the_m2_maxs(self):
        legacy = copy.deepcopy(self.timed)
        del legacy["machine"]["id"]
        self.assertEqual(records.problems(legacy), [])
        self.assertEqual(records.machine_of(legacy), records.LEGACY_MACHINE_ID)
        # A not-run record of before step 30 has no machine block at all.
        self.assertNotIn("machine", not_run())
        self.assertEqual(records.machine_of(not_run()), "apple-m2-max-64gb")

    def test_a_record_without_an_id_naming_another_chip_fails(self):
        other = copy.deepcopy(self.timed)
        del other["machine"]["id"]
        other["machine"]["chip"] = "Apple M3 Max"
        found = records.problems(other)
        self.assertEqual(len(found), 1, found)
        self.assertIn("'Apple M3 Max'", found[0])
        with self.assertRaises(records.RecordError) as caught:
            records.machine_of(other)
        self.assertIn("Apple M2 Max", str(caught.exception))

    def test_an_id_that_is_not_one_fails(self):
        for value in ("", "Apple M2 Max", "apple-m2-max", 64):
            broken = copy.deepcopy(self.timed)
            broken["machine"]["id"] = value
            with self.subTest(value=value):
                self.assertTrue(any("machine.id" in problem for problem in records.problems(broken)))

    def test_the_lead_test_refuses_two_machines_naming_both(self):
        faster = session_record(embed_set(), base_seconds=0.5)
        self.assertTrue(records.lead_test(faster, self.timed).leads)
        elsewhere = copy.deepcopy(faster)
        elsewhere["machine"]["id"] = "apple-m3-max-128gb"
        with self.assertRaises(records.RecordError) as caught:
            records.lead_test(elsewhere, self.timed)
        self.assertIn("apple-m3-max-128gb", str(caught.exception))
        self.assertIn("apple-m2-max-64gb", str(caught.exception))
        # A legacy record is the M2 Max's, and joins an M2 Max record.
        legacy = copy.deepcopy(self.timed)
        del legacy["machine"]["id"]
        self.assertTrue(records.lead_test(faster, legacy).leads)
        with self.assertRaises(records.RecordError):
            records.lead_test(elsewhere, legacy)


if __name__ == "__main__":
    unittest.main()
