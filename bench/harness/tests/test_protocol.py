"""The protocol runner against a fake adapter: both session modes, the
rotation, the token rule with its single repeat and its second miss, the dry
mode and the machine checks."""

from __future__ import annotations

import unittest
from datetime import datetime, timezone

from bench.harness import protocol, records, stats
from bench.harness.adapters.base import AdapterContractError, AdapterError
from bench.harness.records import (
    MODE_ALL_LOADED,
    MODE_LOAD_PER_ROUND,
    STATUS_CANNOT_MEET_TOKEN_RULE,
    STATUS_DRY,
    STATUS_TIMED,
    TIMED_RUNS,
)
from bench.harness.tests.fakes import (
    GIB,
    FakeAdapter,
    FakeReaders,
    busy_machine,
    embed_set,
    generate_set,
    ready_machine,
    unchecked_machine,
)

STARTED = datetime(2026, 11, 9, 20, 15, 0, tzinfo=timezone.utc)


def run_session(adapters, request_set, *, readers=None, machine_check=ready_machine, **options):
    readers = readers or FakeReaders(adapters)
    session = protocol.Session(
        model="test-model",
        request_set=request_set,
        adapters=adapters,
        started=STARTED,
        readers=readers,
        machine_check=machine_check,
        **options,
    )
    result = session.run()
    for record in result.records:
        records.check(record)
    return result


def events(log, kind):
    return [(project, detail) for project, event, detail in log if event == kind]


class RotationTest(unittest.TestCase):
    def test_the_starting_project_moves_on_by_one_per_round(self):
        projects = ["a", "b", "c"]
        self.assertEqual(protocol.rotation(projects, 0), ["a", "b", "c"])
        self.assertEqual(protocol.rotation(projects, 1), ["b", "c", "a"])
        self.assertEqual(protocol.rotation(projects, 2), ["c", "a", "b"])
        self.assertEqual(protocol.rotation(projects, 3), ["a", "b", "c"])

    def test_no_project_always_runs_first_or_last_in_a_session(self):
        log = []
        adapters = [FakeAdapter(name, log) for name in ("a", "b", "c")]
        run_session(adapters, embed_set())
        # Full run 0 is each project's warm-up; the timed runs follow.
        timed = [project for project, index in events(log, "run") if index >= 1]
        rounds = [timed[start : start + 3] for start in range(0, len(timed), 3)]
        self.assertEqual(len(rounds), TIMED_RUNS)
        for round_index, order in enumerate(rounds):
            self.assertEqual(order, protocol.rotation(["a", "b", "c"], round_index))
        self.assertEqual({order[0] for order in rounds}, {"a", "b", "c"})
        self.assertEqual({order[-1] for order in rounds}, {"a", "b", "c"})


class AllLoadedSessionTest(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.adapters = [
            FakeAdapter("a", self.log, base_seconds=1.0),
            FakeAdapter("b", self.log, base_seconds=2.0, own_child=False),
        ]
        self.readers = FakeReaders(self.adapters)
        self.result = run_session(self.adapters, embed_set(), readers=self.readers)
        self.a, self.b = self.result.records

    def test_every_project_stays_loaded_for_the_whole_session(self):
        self.assertEqual(self.result.mode, MODE_ALL_LOADED)
        self.assertEqual(self.a["session"]["mode"], MODE_ALL_LOADED)
        self.assertEqual(events(self.log, "load"), [("a", 1), ("b", 1)])
        self.assertEqual(events(self.log, "unload"), [("a", 1), ("b", 1)])
        # Both are loaded and warmed up before the first timed run.
        self.assertEqual(
            self.log[:4], [("a", "load", 1), ("a", "run", 0), ("b", "load", 1), ("b", "run", 0)]
        )
        self.assertEqual(events(self.log, "first-request"), [])

    def test_ten_timed_runs_with_median_and_spread(self):
        self.assertEqual(self.a["status"], STATUS_TIMED)
        self.assertFalse(self.a["dry"])
        expected = [1.0 + 0.01 * index for index in range(1, TIMED_RUNS + 1)]
        self.assertEqual(self.a["run_seconds"], expected)
        self.assertEqual(self.a["median_seconds"], stats.median(expected))
        self.assertEqual(self.a["spread_seconds"], stats.spread(expected))
        self.assertEqual([run["round"] for run in self.a["runs"]], list(range(1, TIMED_RUNS + 1)))
        self.assertTrue(all(run["counted"] and not run["repeat"] for run in self.a["runs"]))

    def test_the_warm_up_run_is_not_a_timed_run(self):
        self.assertEqual(self.a["warmup"]["seconds"], 1.0)
        self.assertNotIn(1.0, self.a["run_seconds"])

    def test_the_passes_that_do_not_decide_come_after_the_rounds(self):
        last_run = max(index for index, entry in enumerate(self.log) if entry[1] == "run")
        first_pass = min(index for index, entry in enumerate(self.log) if entry[1] == "single-texts")
        self.assertLess(last_run, first_pass)
        self.assertEqual(self.a["single_text_seconds"]["per_request"], [0.01, 0.02, 0.03])
        self.assertEqual(self.a["single_text_seconds"]["median"], 0.02)
        self.assertIsNone(self.a["first_piece_seconds"])
        self.assertEqual(self.a["loading_seconds"], 0.51)

    def test_gpu_time_spans_the_ten_timed_runs_only(self):
        gpu = self.a["gpu"]
        self.assertEqual(gpu["process_time_ns"], TIMED_RUNS * FakeAdapter.GPU_NS_PER_FULL_RUN)
        self.assertAlmostEqual(gpu["wall_seconds"], sum(self.a["run_seconds"]))
        self.assertAlmostEqual(gpu["ratio"], gpu["process_time_ns"] / 1e9 / gpu["wall_seconds"])

    def test_system_wide_gpu_use_is_sampled_during_the_warm_up_only(self):
        self.assertEqual(self.readers.samplers_started, len(self.adapters))
        self.assertEqual(self.a["gpu"]["system_utilisation_mean_percent"], 50.0)
        self.assertEqual(self.a["gpu"]["system_utilisation_max_percent"], 60.0)
        self.assertEqual(self.a["gpu"]["system_samples"], 2)

    def test_both_memory_figures_are_recorded(self):
        self.assertEqual(self.a["memory"]["peak_footprint_bytes"], GIB)
        # A child of the harness reports its peak resident size when it is reaped.
        self.assertEqual(self.a["memory"]["peak_resident_bytes"], GIB + 4096)
        self.assertEqual(self.a["memory"]["peak_resident_source"], records.RESIDENT_FROM_WAIT4)
        # A process the harness did not start is sampled between the runs.
        self.assertEqual(self.b["memory"]["peak_resident_bytes"], GIB // 2)
        self.assertEqual(self.b["memory"]["peak_resident_source"], records.RESIDENT_FROM_SAMPLES)

    def test_the_record_names_model_project_request_set_and_machine(self):
        self.assertEqual(self.a["model"], "test-model")
        self.assertEqual(self.a["project"], "a")
        self.assertEqual(self.a["project_version"], "1.2.3")
        self.assertEqual(self.a["model_files"], [{"path": "models/a.bin", "sha256": "ab" * 32}])
        self.assertEqual(self.a["request_set"]["sha256"], embed_set().sha256)
        self.assertEqual(self.a["request_set"]["requests"], 3)
        self.assertEqual(self.a["session"]["id"], "20261109T201500Z")
        self.assertEqual(self.a["session"]["projects"], ["a", "b"])
        self.assertEqual(self.a["date"], "2026-11-09T20:15:00Z")
        self.assertEqual(self.a["machine"]["power_source"], "AC Power")
        self.assertTrue(self.a["machine"]["checked"])
        self.assertEqual(self.a["token_rule"], {"applies": False, "met": None, "misses": 0})


class LoadPerRoundSessionTest(unittest.TestCase):
    def run_three(self, memories, limit):
        self.log = []
        self.adapters = [
            FakeAdapter(name, self.log, memory_bytes=memory)
            for name, memory in zip(("a", "b", "c"), memories)
        ]
        return run_session(self.adapters, embed_set(), memory_limit_bytes=limit)

    def loaded_at_once(self):
        """The largest number of projects loaded at the same time, per phase:
        before the first timed run and from it on."""
        loaded, warm_up_peak, later_peak, timed_seen = set(), 0, 0, False
        for project, event, detail in self.log:
            if event == "load":
                loaded.add(project)
            elif event == "unload":
                loaded.discard(project)
            elif event == "run" and detail >= 1:
                timed_seen = True
            if timed_seen:
                later_peak = max(later_peak, len(loaded))
            else:
                warm_up_peak = max(warm_up_peak, len(loaded))
        return warm_up_peak, later_peak

    def test_the_48_gib_rule_selects_the_mode(self):
        self.assertEqual(protocol.MEMORY_LIMIT_BYTES, 48 * GIB)
        at_the_limit = self.run_three([16 * GIB] * 3, protocol.MEMORY_LIMIT_BYTES)
        self.assertEqual(at_the_limit.mode, MODE_ALL_LOADED)
        above = self.run_three([16 * GIB, 16 * GIB, 16 * GIB + 1], protocol.MEMORY_LIMIT_BYTES)
        self.assertEqual(above.mode, MODE_LOAD_PER_ROUND)
        record = above.records[0]
        self.assertEqual(record["session"]["mode"], MODE_LOAD_PER_ROUND)
        self.assertEqual(record["session"]["memory_limit_bytes"], 48 * GIB)
        self.assertEqual(record["session"]["warmup_memory_bytes"], 16 * GIB)
        self.assertEqual(record["session"]["warmup_memory_sum_bytes"], 48 * GIB + 1)

    def test_each_round_loads_sends_the_first_request_runs_and_unloads(self):
        result = self.run_three([30 * GIB] * 3, protocol.MEMORY_LIMIT_BYTES)
        self.assertEqual(result.mode, MODE_LOAD_PER_ROUND)
        # Round 1 starts after the three warm-up runs; `a` runs first in it.
        start = self.log.index(("a", "run", 1)) - 3
        self.assertEqual(
            self.log[start : start + 10],
            [
                ("a", "load", 2),
                ("a", "first-request", "e-001"),
                ("a", "fresh-start", 1),
                ("a", "run", 1),
                ("a", "unload", 2),
                ("b", "load", 2),
                ("b", "first-request", "e-001"),
                ("b", "fresh-start", 1),
                ("b", "run", 1),
                ("b", "unload", 2),
            ],
        )
        # One load for the warm-up, ten for the rounds, one for the last pass.
        self.assertEqual(self.adapters[0].loads, 1 + TIMED_RUNS + 1)
        warm_up_peak, later_peak = self.loaded_at_once()
        self.assertEqual(later_peak, 1)
        # 30 GiB and 30 GiB pass the limit, so the third is warmed up alone.
        self.assertEqual(warm_up_peak, 2)
        for record in result.records:
            self.assertEqual(record["status"], STATUS_TIMED)
            self.assertEqual(len(record["run_seconds"]), TIMED_RUNS)
            self.assertEqual(record["single_text_seconds"]["per_request"], [0.01, 0.02, 0.03])

    def test_the_untimed_first_request_lies_outside_the_gpu_interval(self):
        result = self.run_three([30 * GIB] * 3, protocol.MEMORY_LIMIT_BYTES)
        for record in result.records:
            self.assertEqual(
                record["gpu"]["process_time_ns"], TIMED_RUNS * FakeAdapter.GPU_NS_PER_FULL_RUN
            )
            self.assertAlmostEqual(record["gpu"]["wall_seconds"], sum(record["run_seconds"]))

    def test_the_rotation_holds_in_this_mode_too(self):
        self.run_three([30 * GIB] * 3, protocol.MEMORY_LIMIT_BYTES)
        timed = [project for project, index in events(self.log, "run") if index >= 1]
        for round_index in range(TIMED_RUNS):
            self.assertEqual(
                timed[3 * round_index : 3 * round_index + 3],
                protocol.rotation(["a", "b", "c"], round_index),
            )


class FreshStartTest(unittest.TestCase):
    """Every timed run and every pass that does not decide begins with the
    adapter's `fresh_start`, and the GPU reading survives a start that
    replaces the process, as Ollama's does."""

    def test_a_fresh_start_precedes_every_timed_run_and_the_pass(self):
        log = []
        adapters = [FakeAdapter("a", log), FakeAdapter("b", log)]
        run_session(adapters, embed_set())
        for adapter in adapters:
            self.assertEqual(adapter.fresh_starts, TIMED_RUNS + 1)
        for index, (project, event, detail) in enumerate(log):
            if event == "run" and detail >= 1:
                self.assertEqual(log[index - 1], (project, "fresh-start", detail))
            if event == "single-texts":
                self.assertEqual(log[index - 1][:2], (project, "fresh-start"))
        # The warm-up run follows the load directly: no fresh start before it.
        self.assertEqual(log[:2], [("a", "load", 1), ("a", "run", 0)])

    def test_the_repeat_of_a_missed_run_starts_fresh_too(self):
        log = []
        adapters = [FakeAdapter("a", log, misses_on=[3]), FakeAdapter("b", log)]
        run_session(adapters, generate_set(), reference_prompt_tokens={"g-001": 98, "g-002": 101})
        self.assertEqual(adapters[0].fresh_starts, TIMED_RUNS + 2)
        self.assertEqual(log[log.index(("a", "run", 4)) - 1], ("a", "fresh-start", 4))

    def test_the_gpu_reading_spans_the_timed_runs_when_the_start_replaces_the_process(self):
        for limit in (protocol.MEMORY_LIMIT_BYTES, GIB):
            with self.subTest(mode="all_loaded" if limit > GIB else "load_per_round"):
                log = []
                adapters = [FakeAdapter("a", log, replaces_process=True), FakeAdapter("b", log)]
                result = run_session(adapters, embed_set(), memory_limit_bytes=limit)
                for record in result.records:
                    self.assertEqual(record["status"], STATUS_TIMED)
                    self.assertEqual(record["gpu"]["process_time_ns"], TIMED_RUNS * FakeAdapter.GPU_NS_PER_FULL_RUN)
                    self.assertAlmostEqual(record["gpu"]["wall_seconds"], sum(record["run_seconds"]))
                # The process changed before every timed run and before the pass.
                self.assertEqual(adapters[0].fresh_starts, TIMED_RUNS + 1)
                self.assertEqual(adapters[0]._process, adapters[0].loads + TIMED_RUNS + 1)

    def test_a_fresh_start_that_fails_stops_the_session_without_a_second_unload(self):
        log = []
        adapters = [FakeAdapter("a", log, fresh_start_fails=True), FakeAdapter("b", log)]
        with self.assertRaises(AdapterError):
            run_session(adapters, embed_set())
        self.assertEqual(events(log, "unload"), [("b", 1)])
        self.assertFalse(any(adapter.loaded for adapter in adapters))


class TokenRuleTest(unittest.TestCase):
    def run_two(self, **first_project):
        self.log = []
        self.adapters = [FakeAdapter("a", self.log, **first_project), FakeAdapter("b", self.log)]
        reference = {"g-001": 98, "g-002": 101}
        result = run_session(self.adapters, generate_set(), reference_prompt_tokens=reference)
        return result.records

    def test_a_session_that_meets_the_rule(self):
        a, _ = self.run_two()
        self.assertEqual(a["status"], STATUS_TIMED)
        self.assertEqual(a["token_rule"], {"applies": True, "met": True, "misses": 0})
        first = a["runs"][0]["requests"][0]
        self.assertEqual(first["id"], "g-001")
        self.assertEqual(first["max_tokens"], 5)
        self.assertEqual(first["generated_tokens"], 5)
        self.assertEqual(first["stop_cause"], "limit")
        self.assertTrue(first["token_rule_met"])
        self.assertEqual(first["details"], {"cached_prompt_tokens": 0})
        # Prompt tokens are set against the reference count of the facts file.
        self.assertEqual((first["prompt_tokens"], first["reference_prompt_tokens"]), (100, 98))
        self.assertEqual(first["prompt_token_difference"], 2)
        self.assertEqual(a["runs"][0]["requests"][1]["prompt_token_difference"], 0)
        # Generation takes the streamed pass, not the single-text pass.
        self.assertEqual(a["first_piece_seconds"]["per_request"], [0.2, 0.4])
        self.assertIsNone(a["single_text_seconds"])

    def test_a_missed_run_is_left_out_and_repeated_once(self):
        # Full run 3 is the timed run of round 3; full run 4 is its repeat.
        a, b = self.run_two(misses_on=[3])
        self.assertEqual(a["status"], STATUS_TIMED)
        self.assertEqual(len(a["runs"]), TIMED_RUNS + 1)
        missed, repeat = a["runs"][2], a["runs"][3]
        self.assertFalse(missed["token_rule_met"])
        self.assertFalse(missed["counted"])
        self.assertFalse(missed["repeat"])
        self.assertEqual(missed["requests"][0]["generated_tokens"], 4)
        self.assertFalse(missed["requests"][0]["token_rule_met"])
        self.assertTrue(missed["requests"][1]["token_rule_met"])
        self.assertTrue(repeat["repeat"])
        self.assertTrue(repeat["counted"])
        self.assertEqual((repeat["round"], repeat["position"]), (missed["round"], missed["position"]))
        self.assertEqual(len(a["run_seconds"]), TIMED_RUNS)
        self.assertNotIn(missed["seconds"], a["run_seconds"])
        self.assertIn(repeat["seconds"], a["run_seconds"])
        self.assertEqual(a["token_rule"], {"applies": True, "met": True, "misses": 1})
        # The missed run lies between the GPU readings, so its time is in the wall time.
        self.assertAlmostEqual(a["gpu"]["wall_seconds"], sum(run["seconds"] for run in a["runs"]))
        self.assertEqual(a["gpu"]["process_time_ns"], (TIMED_RUNS + 1) * FakeAdapter.GPU_NS_PER_FULL_RUN)
        self.assertEqual(b["status"], STATUS_TIMED)

    def test_a_second_miss_on_the_repeat_marks_the_project_as_unable(self):
        a, b = self.run_two(misses_on=[3, 4])
        self.assertEqual(a["status"], STATUS_CANNOT_MEET_TOKEN_RULE)
        self.assertEqual(a["token_rule"], {"applies": True, "met": False, "misses": 2})
        self.assertEqual([run["counted"] for run in a["runs"]], [True, True, False, False])
        self.assertEqual(len(a["run_seconds"]), 2)
        self.assertIsNone(a["median_seconds"])
        self.assertIsNone(a["spread_seconds"])
        self.assertIsNone(a["first_piece_seconds"])
        # It leaves the session at once: no further run, no streamed pass.
        self.assertEqual(self.adapters[0].full_runs, 5)
        self.assertNotIn(("a", "first-pieces", 2), self.log)
        self.assertLess(self.log.index(("a", "unload", 1)), self.log.index(("b", "run", 4)))
        # The other project goes on to its ten runs.
        self.assertEqual(b["status"], STATUS_TIMED)
        self.assertEqual(len(b["run_seconds"]), TIMED_RUNS)

    def test_a_second_miss_in_a_later_round_gets_no_second_repeat(self):
        # Miss in round 3, repeat passes (full run 4), miss again in round 7 (full run 8).
        a, _ = self.run_two(misses_on=[3, 8])
        self.assertEqual(a["status"], STATUS_CANNOT_MEET_TOKEN_RULE)
        self.assertEqual(a["token_rule"]["misses"], 2)
        self.assertEqual(sum(run["repeat"] for run in a["runs"]), 1)
        self.assertEqual(self.adapters[0].full_runs, 9)
        self.assertFalse(a["runs"][-1]["counted"])
        self.assertEqual(a["runs"][-1]["round"], 7)

    def test_the_count_alone_does_not_meet_the_rule(self):
        # The request reaches max_tokens but reports the end token as its stop cause.
        a, _ = self.run_two(ends_on_end_token=[3])
        missed = a["runs"][2]
        self.assertEqual(missed["requests"][0]["generated_tokens"], 5)
        self.assertEqual(missed["requests"][0]["stop_cause"], "end_token")
        self.assertFalse(missed["token_rule_met"])
        self.assertEqual(a["token_rule"]["misses"], 1)

    def test_a_miss_in_the_warm_up_run_is_recorded_and_not_counted(self):
        a, _ = self.run_two(misses_on=[0])
        self.assertFalse(a["warmup"]["token_rule_met"])
        self.assertEqual(a["status"], STATUS_TIMED)
        self.assertEqual(a["token_rule"]["misses"], 0)
        self.assertEqual(len(a["runs"]), TIMED_RUNS)

    def test_the_rule_holds_in_load_per_round_mode(self):
        log = []
        adapters = [
            FakeAdapter("a", log, memory_bytes=30 * GIB, misses_on=[3, 4]),
            FakeAdapter("b", log, memory_bytes=30 * GIB),
        ]
        a, b = run_session(adapters, generate_set()).records
        self.assertEqual(a["session"]["mode"], MODE_LOAD_PER_ROUND)
        self.assertEqual(a["status"], STATUS_CANNOT_MEET_TOKEN_RULE)
        self.assertIsNone(a["runs"][0]["requests"][0]["reference_prompt_tokens"])
        self.assertIsNone(a["runs"][0]["requests"][0]["prompt_token_difference"])
        self.assertEqual(b["status"], STATUS_TIMED)
        self.assertFalse(any(adapter.loaded for adapter in adapters))


class DrySessionTest(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.adapters = [FakeAdapter("a", self.log), FakeAdapter("b", self.log)]

    def test_dry_loads_warms_up_and_writes_a_record_marked_dry(self):
        result = run_session(self.adapters, generate_set(), dry=True)
        self.assertEqual(
            self.log,
            [
                ("a", "load", 1),
                ("a", "run", 0),
                ("b", "load", 1),
                ("b", "run", 0),
                ("a", "unload", 1),
                ("b", "unload", 1),
            ],
        )
        for record in result.records:
            self.assertEqual(record["status"], STATUS_DRY)
            self.assertTrue(record["dry"])
            self.assertEqual(record["runs"], [])
            self.assertEqual(record["run_seconds"], [])
            self.assertIsNone(record["median_seconds"])
            self.assertIsNone(record["first_piece_seconds"])
            self.assertIsNone(record["gpu"]["process_time_ns"])
            self.assertEqual(record["gpu"]["system_samples"], 2)
            self.assertEqual(record["session"]["mode"], MODE_ALL_LOADED)
            self.assertEqual(record["memory"]["peak_footprint_bytes"], GIB)
            # The warm-up run carries what every request did.
            self.assertTrue(record["warmup"]["token_rule_met"])
            self.assertEqual(
                [outcome["generated_tokens"] for outcome in record["warmup"]["requests"]], [5, 7]
            )
            self.assertEqual(record["token_rule"], {"applies": True, "met": None, "misses": 0})

    def test_a_dry_record_has_the_fields_of_a_timed_one(self):
        dry = run_session(self.adapters, embed_set(), dry=True).records[0]
        timed = run_session(
            [FakeAdapter("a", []), FakeAdapter("b", [])], embed_set()
        ).records[0]
        self.assertEqual(set(dry), set(timed))

    def test_a_dry_session_names_the_mode_the_rule_selects(self):
        adapters = [FakeAdapter(name, self.log, memory_bytes=30 * GIB) for name in ("a", "b")]
        result = run_session(adapters, embed_set(), dry=True)
        self.assertEqual(result.mode, MODE_LOAD_PER_ROUND)
        self.assertFalse(any(adapter.loaded for adapter in adapters))

    def test_a_dry_session_does_not_wait_for_an_idle_machine(self):
        result = run_session(self.adapters, embed_set(), dry=True, machine_check=busy_machine)
        self.assertEqual(result.records[0]["status"], STATUS_DRY)
        self.assertEqual(len(result.records[0]["machine"]["failures"]), 1)


class ScreeningSessionTest(unittest.TestCase):
    def test_three_rounds_without_the_passes_that_do_not_decide(self):
        log = []
        adapters = [FakeAdapter("a", log, configuration="f16")]
        session = protocol.Session(
            model="test-model",
            request_set=embed_set(),
            adapters=adapters,
            started=STARTED,
            readers=FakeReaders(adapters),
            machine_check=ready_machine,
            rounds=3,
            passes_that_do_not_decide=False,
        )
        record = session.run().records[0]
        # A warm-up run and three timed runs, no single-text pass.
        self.assertEqual(events(log, "run"), [("a", 0), ("a", 1), ("a", 2), ("a", 3)])
        self.assertNotIn("single-texts", {event for _, event, _ in log})
        self.assertEqual(len(record["run_seconds"]), 3)
        self.assertIsNone(record["single_text_seconds"])
        self.assertEqual(record["configuration"], "f16")
        self.assertEqual(events(log, "unload"), [("a", 1)])

    def test_a_session_needs_at_least_one_round(self):
        with self.assertRaises(protocol.ProtocolError):
            run_session([FakeAdapter("a", [])], embed_set(), rounds=0)

    def test_the_record_names_the_configuration_the_adapter_runs_in(self):
        record = run_session([FakeAdapter("a", [])], embed_set()).records[0]
        self.assertEqual(record["configuration"], "default")


class MachineCheckTest(unittest.TestCase):
    def test_a_timed_session_does_not_start_on_a_machine_that_fails_a_check(self):
        log = []
        with self.assertRaises(protocol.MachineNotReady) as raised:
            run_session([FakeAdapter("a", log)], embed_set(), machine_check=busy_machine)
        self.assertIn("load average", str(raised.exception))
        self.assertEqual(log, [])

    def test_a_skipped_check_is_named_in_the_record(self):
        result = run_session([FakeAdapter("a", [])], embed_set(), machine_check=unchecked_machine)
        self.assertFalse(result.records[0]["machine"]["checked"])


class AdapterContractTest(unittest.TestCase):
    def test_outcomes_out_of_order_stop_the_session_and_unload_everything(self):
        log = []
        adapters = [FakeAdapter("a", log), FakeAdapter("b", log, broken_outcomes=True)]
        with self.assertRaises(AdapterContractError):
            run_session(adapters, embed_set())
        self.assertFalse(any(adapter.loaded for adapter in adapters))

    def test_a_session_needs_distinct_projects(self):
        with self.assertRaises(protocol.ProtocolError):
            run_session([], embed_set())
        with self.assertRaises(protocol.ProtocolError):
            run_session([FakeAdapter("a", []), FakeAdapter("a", [])], embed_set())

    def test_a_reference_has_to_cover_every_request(self):
        with self.assertRaises(protocol.ProtocolError):
            run_session(
                [FakeAdapter("a", [])], generate_set(), reference_prompt_tokens={"g-001": 1}
            )


if __name__ == "__main__":
    unittest.main()
