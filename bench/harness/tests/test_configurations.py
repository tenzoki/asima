"""The choice of a configuration with fake adapters that have candidates: a
failing candidate, one the project cannot run, a single remaining one,
generated text under a bar, a stand-in and an empty selection; the screening
of three rounds; the selection record and its check. No test runs a model."""

from __future__ import annotations

import contextlib
import io
import json
import math
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from bench.harness import closeness, closeness_generation, configurations, raw, records
from bench.harness.adapters.base import Candidate, CannotRun, DoesNotTakePart, token_limit
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import (
    EMBED_LINES,
    GENERATE_LINES,
    VALID_MANIFEST,
    FakeAdapter,
    M3_MAX,
    FakeReaders,
    fake_module,
    ready_machine,
    request_bytes,
)

STARTED = datetime(2026, 11, 9, 20, 15, 0, tzinfo=timezone.utc)
SESSION = "20261109T201500Z"

EMBED_CHECK = [
    {"id": "e-001", "kind": "embed", "role": "passage", "texts": ["a", "b"]},
    {"id": "e-002", "kind": "embed", "role": "query", "texts": ["c"]},
]
GENERATION_CHECK = [
    {"id": "g-001", "messages": [{"role": "user", "content": "u"}], "template_vars": {}, "max_tokens": 5, "temperature": 0},
]


def unit(*values):
    norm = math.sqrt(sum(v * v for v in values))
    return tuple(raw.float32(v / norm) for v in values)


REFERENCE_VECTORS = {("e-001", 0): unit(1, 0, 0), ("e-001", 1): unit(0, 1, 0), ("e-002", 0): unit(1, 1, 1)}
FAR = unit(0, 0, 1)

# The limit the reference answered under: tiny-embedder's published limit of
# VALID_MANIFEST, above ax-k2-1's cap of 256 there.
REFERENCE_LIMIT = 512
CAP = 256


def results_with(vectors):
    return {(r, i): raw.EmbedResult(r, i, "ok", vector=v) for (r, i), v in vectors.items()}


class CommandTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        # The fake generative model's bar: three of its four positions.
        bars = mock.patch.dict(closeness_generation.BARS, {"tiny:1b": 0.75})
        bars.start()
        self.addCleanup(bars.stop)
        (self.root / "models.toml").write_text(VALID_MANIFEST, encoding="utf-8")
        for directory, lines in (("tiny-embedder", EMBED_LINES), ("tiny-1b", GENERATE_LINES)):
            (self.root / "requests" / directory).mkdir(parents=True)
            (self.root / "requests" / directory / "requests.jsonl").write_bytes(request_bytes(lines))
        (self.root / "requests" / "tiny-1b" / "facts.json").write_text(
            json.dumps({"requests": [{"id": "g-001", "tokens": 98}, {"id": "g-002", "tokens": 101}]}), encoding="utf-8"
        )
        (self.root / "checksets" / "closeness").mkdir(parents=True)
        (self.root / "checksets" / "generation").mkdir(parents=True)
        self.check_path = self.root / "checksets" / "closeness" / "tiny-embedder.jsonl"
        self.check_path.write_bytes(request_bytes(EMBED_CHECK))
        (self.root / "checksets" / "generation" / "tiny-1b.jsonl").write_bytes(request_bytes(GENERATION_CHECK))
        check = parse_request_bytes(self.check_path.read_bytes(), str(self.check_path))
        self.check = check
        self.write_embed_reference({"project": "reference", "token_limit": REFERENCE_LIMIT})
        (self.root / "checksets" / "FROZEN.sha256").write_text(
            f"{check.sha256}  closeness/tiny-embedder.jsonl\n", encoding="utf-8"
        )
        self.log = []
        self.readers = FakeReaders()
        self.errors = ""
        self.output = ""

    def write_embed_reference(self, producer):
        """The reference record of the embedder, with `producer` as its
        producer; the file is replaced where one exists."""
        directory = self.root / "reference" / "tiny-embedder"
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "closeness.json"
        path.unlink(missing_ok=True)
        raw.write(
            path,
            raw.RawResults(
                kind="embed",
                model="tiny-embedder",
                check_set_path=str(self.check_path),
                check_set_sha256=self.check.sha256,
                producer=producer,
                results=tuple(results_with(REFERENCE_VECTORS)[position] for position in raw.positions(self.check)),
            ),
        )

    # --- Fake modules ----------------------------------------------------------

    def module(self, candidates, adapters):
        """`candidates` is a list or an exception; `adapters` maps a candidate
        name to the keyword arguments of its fake adapter, or to an exception
        `create` raises."""

        def candidates_function(context):
            if isinstance(candidates, Exception):
                raise candidates
            return candidates

        def create(context):
            name = context.configuration
            if name is None:
                raise AssertionError("create received no configuration although the project has candidates")
            options = adapters[name]
            if isinstance(options, Exception):
                raise options
            adapter = FakeAdapter("fake", self.log, configuration=name, **options)
            self.readers.adapters.append(adapter)
            return adapter

        return fake_module(create, candidates_function if candidates is not None else None)

    def run_cli(self, module, *arguments, identify=None):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = configurations.main(
                [
                    "--manifest", str(self.root / "models.toml"),
                    "--requests", str(self.root / "requests"),
                    "--checksets", str(self.root / "checksets"),
                    "--reference", str(self.root / "reference"),
                    "--raw", str(self.root / "raw"),
                    "--closeness", str(self.root / "closeness"),
                    "--selection", str(self.root / "selection"),
                    "--project", "fake",
                    *arguments,
                ],
                find_module=lambda project, part: module,
                readers=self.readers,
                machine_check=ready_machine,
                now=lambda: STARTED,
                identify=identify,
            )
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def closeness_record(self, directory, project, configuration):
        return closeness.read(self.root / "closeness" / directory / f"{SESSION}-{project}-{configuration}.json")

    def selection(self, directory="tiny-embedder", project="fake"):
        return configurations.read(self.root / "selection" / directory / f"{SESSION}-{project}.json")

    # --- The choice with a verdict ---------------------------------------------

    def test_passing_candidates_are_screened_and_the_lowest_median_is_selected(self):
        module = self.module(
            [Candidate("slow"), Candidate("fast"), Candidate("ollama-file", stands_in_for="ollama"), Candidate("broken"), Candidate("off")],
            {
                "slow": {"base_seconds": 2.0, "results_by_position": results_with(REFERENCE_VECTORS)},
                "fast": {"base_seconds": 1.0, "results_by_position": results_with(REFERENCE_VECTORS)},
                "ollama-file": {"results_by_position": results_with(REFERENCE_VECTORS)},
                "broken": CannotRun("no route for the architecture"),
                "off": {"results_by_position": results_with({**REFERENCE_VECTORS, ("e-002", 0): FAR})},
            },
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        selection = self.selection()
        self.assertEqual(selection["selected"], ["fast"])
        self.assertIsNone(selection["reason"])
        self.assertEqual(selection["model"], "tiny-embedder")
        self.assertEqual(selection["project_version"], "1.2.3")
        self.assertEqual(selection["session"]["id"], SESSION)
        by_name = {entry["name"]: entry for entry in selection["candidates"]}
        self.assertEqual(list(by_name), ["slow", "fast", "ollama-file", "broken", "off"])
        self.assertTrue(by_name["fast"]["selected"])
        self.assertFalse(by_name["slow"]["selected"])
        self.assertFalse(by_name["slow"]["dropped"])
        # Both passing candidates were screened: a warm-up and three runs each.
        for name in ("slow", "fast"):
            screening = by_name[name]["screening"]
            self.assertEqual(len(screening["run_seconds"]), 3)
            self.assertEqual(screening["median_seconds"], sorted(screening["run_seconds"])[1])
            self.assertIsNone(screening["token_rule_met"])
            self.assertEqual(by_name[name]["closeness"]["verdict"], "pass")
        self.assertLess(by_name["fast"]["screening"]["median_seconds"], by_name["slow"]["screening"]["median_seconds"])
        # The stand-in is listed, never screened, never selected, and its record speaks for ollama.
        self.assertIsNone(by_name["ollama-file"]["screening"])
        self.assertFalse(by_name["ollama-file"]["selected"])
        standin = self.closeness_record("tiny-embedder", "ollama", "default")
        self.assertEqual(standin["measured_through"], {"project": "fake", "candidate": "ollama-file"})
        self.assertTrue(standin["verdict_does_not_decide_participation"])
        # The candidate the project cannot run and the one that fails drop out.
        self.assertTrue(by_name["broken"]["dropped"])
        self.assertIn("no route", by_name["broken"]["reason"])
        self.assertEqual(self.closeness_record("tiny-embedder", "fake", "broken")["status"], "not_measurable")
        self.assertTrue(by_name["off"]["dropped"])
        self.assertEqual(by_name["off"]["closeness"]["verdict"], "fail")
        off = self.closeness_record("tiny-embedder", "fake", "off")
        self.assertFalse(off["verdict_does_not_decide_participation"])
        self.assertEqual(off["figures"]["texts_below_threshold"], 1)
        # The machine report of the first screening is kept, naming the machine.
        self.assertTrue(selection["machine"]["checked"])
        self.assertEqual(selection["machine"]["id"], "apple-m2-max-64gb")
        # Every closeness record names the machine it was measured on.
        for name in ("broken", "off"):
            self.assertEqual(self.closeness_record("tiny-embedder", "fake", name)["machine"]["id"], "apple-m2-max-64gb")
        self.assertEqual(standin["machine"]["chip_class"], "m2")
        # The raw results of every measured candidate lie under --raw.
        self.assertEqual(
            sorted(path.name for path in (self.root / "raw" / "tiny-embedder").iterdir()),
            [f"{SESSION}-fake-{name}.json" for name in ("fast", "off", "ollama-file", "slow")],
        )
        self.assertEqual(raw.read(self.root / "raw" / "tiny-embedder" / f"{SESSION}-fake-fast.json").producer["configuration"], "fast")
        # Every record passes the two checks of the command lines.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(configurations.main(["--check", str(self.root / "selection")]), 0)
            self.assertEqual(
                closeness.main(["--check", str(self.root / "closeness"), "--frozen", str(self.root / "checksets" / "FROZEN.sha256")]),
                0,
            )

    def test_a_single_remaining_candidate_is_selected_without_a_screening(self):
        module = self.module(
            [Candidate("only"), Candidate("off")],
            {
                "only": {"results_by_position": results_with(REFERENCE_VECTORS)},
                "off": {"results_by_position": results_with({**REFERENCE_VECTORS, ("e-001", 1): FAR})},
            },
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        selection = self.selection()
        self.assertEqual(selection["selected"], ["only"])
        only = selection["candidates"][0]
        self.assertIsNone(only["screening"])
        self.assertIn("without a screening", only["reason"])
        # Nothing was screened, so no machine check ran; the record still
        # names the machine, by its identity.
        self.assertEqual(
            selection["machine"],
            {"id": "apple-m2-max-64gb", "chip": "Apple M2 Max", "memory_bytes": 64 * 2**30, "chip_class": "m2"},
        )
        self.assertEqual([event for event in self.log if event[1] == "run"], [])

    def test_the_records_of_a_run_on_the_m3_max_name_the_m3_max(self):
        module = self.module([Candidate("only")], {"only": {"results_by_position": results_with(REFERENCE_VECTORS)}})
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder", identify=lambda: M3_MAX), 0, self.errors)
        selection = self.selection()
        record = self.closeness_record("tiny-embedder", "fake", "only")
        for written in (selection, record):
            self.assertEqual(written["machine"]["id"], "apple-m3-max-128gb")
            self.assertEqual(written["machine"]["chip_class"], "m3")
            self.assertEqual(records.machine_of(written), "apple-m3-max-128gb")

    def test_no_passing_candidate_gives_an_empty_selection_with_the_reason(self):
        module = self.module(
            [Candidate("a"), Candidate("b")],
            {"a": {"results_by_position": results_with({**REFERENCE_VECTORS, ("e-001", 1): FAR})}, "b": {}},
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        selection = self.selection()
        self.assertEqual(selection["selected"], [])
        self.assertIn("a (its closeness verdict is fail)", selection["reason"])
        self.assertIn("b (its closeness could not be measured", selection["reason"])
        self.assertEqual(self.closeness_record("tiny-embedder", "fake", "b")["status"], "not_measurable")
        self.assertIn("returns no results", self.closeness_record("tiny-embedder", "fake", "b")["reason"])

    def test_a_project_whose_candidates_raise_cannot_run_selects_nothing(self):
        module = self.module(CannotRun("the architecture is not supported"), {})
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        selection = self.selection()
        self.assertEqual((selection["selected"], selection["candidates"]), ([], []))
        self.assertIn("the architecture is not supported", selection["reason"])
        self.assertFalse((self.root / "closeness").exists())

    def test_a_project_that_does_not_take_part_gets_no_record(self):
        module = self.module(DoesNotTakePart("ax-k2-1 does not run it"), {})
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        self.assertIn("does not take part", self.output)
        self.assertFalse((self.root / "selection").exists())

    def test_candidate_restricts_the_run(self):
        module = self.module(
            [Candidate("a"), Candidate("b")],
            {"a": {"results_by_position": results_with(REFERENCE_VECTORS)}, "b": {"results_by_position": results_with(REFERENCE_VECTORS)}},
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder", "--candidate", "b"), 0, self.errors)
        self.assertEqual([entry["name"] for entry in self.selection()["candidates"]], ["b"])
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder", "--candidate", "zz"), 1)
        self.assertIn("no candidate named zz", self.errors)

    # --- Generated text under a bar -----------------------------------------------

    def write_generation_reference(self):
        """The reference record of the generative model: one check prompt of
        three prompt ids and four continuation ids, the second a tie."""
        directory = self.root / "reference" / "tiny-1b"
        directory.mkdir(parents=True)
        record = {
            "schema": 1,
            "kind": "generate",
            "model": "tiny:1b",
            "check_set": {"path": "bench/checksets/generation/tiny-1b.jsonl", "sha256": "ab" * 32},
            "template": {"path": "models/tiny-1b/chat_template.jinja", "sha256": "cd" * 32},
            "tokenizer": {"path": "models/tiny-1b/tokenizer.json", "sha256": "ef" * 32},
            "producer": {"library": "transformers"},
            "prompts": [
                {
                    "id": "g-001",
                    "prompt_tokens": 3,
                    "continuation_tokens": 4,
                    "end_token_positions": [],
                    "bf16_top_ties": 1,
                    "bf16_tie_positions": [1],
                    "prompt_ids": [7, 8, 9],
                    "continuation_ids": [10, 11, 12, 13],
                    "top_ids": [[10, 1, 2, 3, 4], [11, 1, 2, 3, 4], [12, 1, 2, 3, 4], [13, 1, 2, 3, 4]],
                    "top_scores": [[9.0, 8.0, 7.0, 6.0, 5.0]] * 4,
                    "text": "xxxx",
                }
            ],
        }
        (directory / "generation.json").write_text(json.dumps(record), encoding="utf-8")

    def test_generated_text_is_measured_through_most_likely_tokens_and_screened_under_the_bar(self):
        self.write_generation_reference()

        def exact(sequences):
            # The token after every position: the next id of the sequence, then 0.
            return [list(sequence[1:]) + [0] for sequence in sequences]

        def off_at_the_tie(sequences):
            return [[8, 9, 10, 99, 12, 13, 0] for _ in sequences]

        def off_twice(sequences):
            return [[8, 9, 10, 99, 98, 13, 0] for _ in sequences]

        module = self.module(
            [
                Candidate("q4"),
                Candidate("q3"),
                Candidate("q8"),
                Candidate("ollama-q4", stands_in_for="ollama"),
                Candidate("blind"),
                Candidate("broken"),
            ],
            {
                "q4": {"most_likely": off_at_the_tie, "base_seconds": 1.0},
                "q3": {"most_likely": off_twice, "base_seconds": 0.5},
                "q8": {"most_likely": exact, "base_seconds": 2.0},
                "ollama-q4": {"most_likely": off_at_the_tie},
                "blind": {},
                "broken": CannotRun("cannot load"),
            },
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny:1b"), 0, self.errors)
        selection = self.selection("tiny-1b")
        # The share equal to the bar passes, one position fewer fails; the
        # passing rungs are screened and the lowest median is selected.
        self.assertEqual(selection["selected"], ["q4"])
        self.assertIsNone(selection["reason"])
        self.assertEqual(selection["kind"], "generate")
        by_name = {entry["name"]: entry for entry in selection["candidates"]}
        self.assertEqual(by_name["q4"]["closeness"]["verdict"], "pass")
        self.assertEqual(by_name["q4"]["reason"], "the lowest screening median")
        self.assertEqual(by_name["q3"]["closeness"]["verdict"], "fail")
        self.assertTrue(by_name["q3"]["dropped"])
        self.assertIsNone(by_name["q3"]["screening"])
        for name in ("q4", "q8"):
            screening = by_name[name]["screening"]
            self.assertFalse(by_name[name]["dropped"])
            self.assertEqual(len(screening["run_seconds"]), 3)
            self.assertEqual(screening["median_seconds"], sorted(screening["run_seconds"])[1])
            self.assertTrue(screening["token_rule_met"])
        self.assertLess(by_name["q4"]["screening"]["median_seconds"], by_name["q8"]["screening"]["median_seconds"])
        self.assertFalse(by_name["q8"]["selected"])
        self.assertTrue(by_name["broken"]["dropped"])
        self.assertFalse(by_name["ollama-q4"]["selected"])
        self.assertIsNone(by_name["ollama-q4"]["screening"])
        # A candidate without scores is not measurable and drops out.
        self.assertTrue(by_name["blind"]["dropped"])
        self.assertIn("could not be measured", by_name["blind"]["reason"])
        exact_record = self.closeness_record("tiny-1b", "fake", "q8")
        self.assertEqual((exact_record["status"], exact_record["verdict"]), ("measured", "pass"))
        self.assertEqual(exact_record["thresholds"], {"most_likely_equal_share_minimum": 0.75})
        self.assertEqual(exact_record["figures"]["most_likely_equal_share"], 1.0)
        self.assertEqual(exact_record["figures"]["positions"], 4)
        self.assertFalse(exact_record["verdict_does_not_decide_participation"])
        off_record = self.closeness_record("tiny-1b", "fake", "q4")
        self.assertEqual(off_record["verdict"], "pass")
        self.assertEqual(off_record["figures"]["most_likely_equal_share"], 0.75)
        self.assertEqual(off_record["figures"]["most_likely_in_top_five_share"], 0.75)
        self.assertEqual(off_record["figures"]["tie_positions_differing"], 1)
        self.assertEqual(off_record["figures"]["most_likely_equal_share_outside_ties"], 1.0)
        self.assertEqual(off_record["figures"]["prompts"][0]["first_differing_position"], 1)
        twice_record = self.closeness_record("tiny-1b", "fake", "q3")
        self.assertEqual((twice_record["figures"]["most_likely_equal_share"], twice_record["verdict"]), (0.5, "fail"))
        # The stand-in's record speaks for ollama in its single configuration.
        standin = self.closeness_record("tiny-1b", "ollama", "default")
        self.assertEqual(standin["measured_through"], {"project": "fake", "candidate": "ollama-q4"})
        self.assertTrue(standin["verdict_does_not_decide_participation"])
        self.assertEqual(standin["figures"]["most_likely_equal_share"], 0.75)
        blind = self.closeness_record("tiny-1b", "fake", "blind")
        self.assertEqual(blind["status"], "not_measurable")
        self.assertIn("no scores", blind["reason"])
        # The tokens of every measured candidate lie under --raw and are pointed to.
        tokens = json.loads(Path(exact_record["raw_results"]["path"]).read_text(encoding="utf-8"))
        self.assertEqual(tokens["prompts"][0]["most_likely"], [8, 9, 10, 11, 12, 13, 0])
        self.assertEqual(tokens["reference"], exact_record["reference"])
        self.assertEqual(
            sorted(path.name for path in (self.root / "raw" / "tiny-1b").iterdir()),
            [f"{SESSION}-fake-{name}.json" for name in ("ollama-q4", "q3", "q4", "q8")],
        )
        # Every record passes the two checks of the command lines.
        (self.root / "checksets" / "FROZEN.sha256").write_text(
            f"{parse_request_bytes(request_bytes(GENERATION_CHECK), 'g').sha256}  generation/tiny-1b.jsonl\n", encoding="utf-8"
        )
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(configurations.main(["--check", str(self.root / "selection")]), 0)
            self.assertEqual(
                closeness.main(["--check", str(self.root / "closeness"), "--frozen", str(self.root / "checksets" / "FROZEN.sha256")]),
                0,
            )

    def test_a_model_without_a_bar_stops_the_generative_run(self):
        self.write_generation_reference()
        del closeness_generation.BARS["tiny:1b"]
        module = self.module([Candidate("q8")], {"q8": {"most_likely": lambda sequences: [list(s[1:]) + [0] for s in sequences]}})
        self.assertEqual(self.run_cli(module, "--model", "tiny:1b"), 1)
        self.assertIn("no closeness bar", self.errors)
        # Refused before the first candidate was loaded.
        self.assertEqual([event for event in self.log if event[1] == "load"], [])
        self.assertFalse((self.root / "raw").exists())

    def test_a_missing_generation_reference_stops_the_run(self):
        module = self.module([Candidate("q8")], {"q8": {"most_likely": lambda sequences: []}})
        self.assertEqual(self.run_cli(module, "--model", "tiny:1b"), 1)
        self.assertIn("generation.json", self.errors)

    # --- A project without candidates -----------------------------------------

    def test_a_project_without_candidates_gets_a_closeness_record_and_no_selection(self):
        def create(context):
            self.assertIsNone(context.configuration)
            adapter = FakeAdapter("fake", self.log, results_by_position=results_with(REFERENCE_VECTORS))
            self.readers.adapters.append(adapter)
            return adapter

        self.assertEqual(self.run_cli(fake_module(create), "--model", "tiny-embedder"), 0, self.errors)
        record = self.closeness_record("tiny-embedder", "fake", "default")
        self.assertEqual((record["status"], record["verdict"]), ("measured", "pass"))
        self.assertEqual(record["measured_through"], {"project": "fake", "candidate": "default"})
        self.assertFalse((self.root / "selection").exists())
        self.assertEqual(self.run_cli(fake_module(create), "--model", "tiny-embedder", "--candidate", "x"), 1)
        self.assertIn("has no candidates", self.errors)

    def test_a_project_without_candidates_that_does_not_take_part_gets_no_record(self):
        def create(context):
            raise DoesNotTakePart("ax-k2-1 configures no ONNX file for it")

        self.assertEqual(self.run_cli(fake_module(create), "--model", "tiny-embedder"), 0, self.errors)
        self.assertIn("does not take part", self.output)
        self.assertFalse((self.root / "closeness").exists())
        self.assertFalse((self.root / "raw").exists())

    def test_the_flag_is_set_for_the_projects_taken_as_ax_k2_1_runs_them(self):
        self.assertEqual(configurations.PROJECTS_TAKEN_AS_AX_K2_1_RUNS_THEM, ("ort", "ollama"))

    # --- The limit a run is held to ---------------------------------------------------

    def test_a_capped_models_closeness_run_is_held_to_the_references_limit_and_a_timed_run_to_the_cap(self):
        """Issue 261113-1251, reading (1): the closeness run names the limit
        the reference answered under; the screening, a timed run, names none
        and the adapter holds to ax-k2-1's cap."""

        def candidates_function(context):
            return [Candidate("a"), Candidate("b")]

        def create(context):
            limit = token_limit(context)
            self.log.append(("fake", "create", (context.configuration, context.token_limit, limit)))
            adapter = FakeAdapter(
                "fake",
                self.log,
                configuration=context.configuration,
                results_by_position=results_with(REFERENCE_VECTORS),
                settings={"limit": limit},
            )
            self.readers.adapters.append(adapter)
            return adapter

        module = fake_module(create, candidates_function)
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        creates = [event[2] for event in self.log if event[1] == "create"]
        # Per candidate the closeness run first, then the screening of both.
        self.assertEqual(
            creates,
            [("a", REFERENCE_LIMIT, REFERENCE_LIMIT), ("b", REFERENCE_LIMIT, REFERENCE_LIMIT), ("a", None, CAP), ("b", None, CAP)],
        )
        # The closeness record's settings carry the limit the run used.
        for name in ("a", "b"):
            record = self.closeness_record("tiny-embedder", "fake", name)
            self.assertEqual(record["verdict"], "pass")
            self.assertEqual(record["settings"]["limit"], REFERENCE_LIMIT)
        self.assertEqual(self.selection()["candidates"][0]["settings"], {"limit": REFERENCE_LIMIT})

    def test_a_reference_without_a_limit_stops_the_closeness_run(self):
        self.write_embed_reference({"project": "reference"})
        module = self.module([Candidate("a")], {"a": {"results_by_position": results_with(REFERENCE_VECTORS)}})
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 1)
        self.assertIn("producer.token_limit", self.errors)
        self.assertFalse((self.root / "closeness").exists())

    def test_generated_text_names_no_limit(self):
        self.write_generation_reference()
        limits = []

        def create(context):
            limits.append(context.token_limit)
            adapter = FakeAdapter("fake", self.log, configuration=context.configuration, most_likely=lambda sequences: [list(s[1:]) + [0] for s in sequences])
            self.readers.adapters.append(adapter)
            return adapter

        module = fake_module(create, lambda context: [Candidate("q8")])
        self.assertEqual(self.run_cli(module, "--model", "tiny:1b"), 0, self.errors)
        self.assertEqual(limits, [None])

    # --- The screening session ------------------------------------------------------

    def test_a_screening_is_three_rounds_without_the_passes_that_do_not_decide(self):
        module = self.module(
            [Candidate("a"), Candidate("b")],
            {"a": {"results_by_position": results_with(REFERENCE_VECTORS)}, "b": {"results_by_position": results_with(REFERENCE_VECTORS)}},
        )
        self.assertEqual(self.run_cli(module, "--model", "tiny-embedder"), 0, self.errors)
        runs = [event for event in self.log if event[1] == "run"]
        # Per candidate: the closeness pass loads without a run; the screening
        # takes a warm-up run and three timed runs.
        self.assertEqual(len(runs), 2 * 4)
        self.assertNotIn("single-texts", {event[1] for event in self.log})


class SelectionRecordCheckTest(unittest.TestCase):
    def record(self):
        return {
            "schema": 1,
            "model": "tiny-embedder",
            "project": "llamacpp",
            "kind": "embed",
            "project_version": "b1",
            "date": "2026-11-09T20:15:00Z",
            "session": {"id": SESSION},
            "request_set": {"path": "bench/requests/tiny-embedder/requests.jsonl", "sha256": "ab" * 32},
            "machine": None,
            "candidates": [
                {
                    "name": "f16",
                    "stands_in_for": None,
                    "settings": {},
                    "model_files": [],
                    "closeness": {"path": "x.json", "sha256": "cd" * 32, "status": "measured", "verdict": "pass"},
                    "dropped": False,
                    "reason": None,
                    "screening": None,
                    "selected": True,
                }
            ],
            "selected": ["f16"],
            "reason": None,
        }

    def test_a_record_passes_and_the_selected_list_matches_the_flags(self):
        self.assertEqual(configurations.problems(self.record()), [])
        record = self.record()
        record["selected"] = []
        self.assertTrue(any("selected" in problem for problem in configurations.problems(record)))
        record = self.record()
        record["candidates"][0]["dropped"] = True
        self.assertTrue(any("although it dropped out" in problem for problem in configurations.problems(record)))

    def test_an_empty_selection_needs_a_reason(self):
        record = self.record()
        record["candidates"][0]["selected"] = False
        record["selected"] = []
        self.assertIn("an empty selection carries no reason", configurations.problems(record))
        record["reason"] = "no candidate remains"
        self.assertEqual(configurations.problems(record), [])

    def test_the_command_line_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = configurations.write(self.record(), Path(temporary) / "tiny-embedder")
            self.assertEqual(path.name, f"{SESSION}-llamacpp.json")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(configurations.main(["--check", temporary]), 0)
            path.write_text("{", encoding="utf-8")
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(configurations.main(["--check", temporary]), 1)


if __name__ == "__main__":
    unittest.main()
