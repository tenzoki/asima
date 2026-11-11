"""The baseline check against records the test writes: result records from
sessions over the fake adapter, selection and closeness records built by
hand, and frozen files whose hashes the records have to meet."""

from __future__ import annotations

import contextlib
import copy
import io
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bench.harness import baseline_check, closeness, configurations, manifest, protocol, records
from bench.harness.requests import KIND_EMBED, KIND_GENERATE
from bench.harness.tests.fakes import (
    VALID_MANIFEST,
    FakeAdapter,
    FakeReaders,
    embed_set,
    generate_set,
    ready_machine,
    unchecked_machine,
)

STARTED = datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc)
EMBEDDER = "tiny-embedder"
LABELS = "tiny-labels"
GENERATIVE = "tiny:1b"
GENERATIVE_DIR = "tiny-1b"
PROJECTS = ("ort", "ollama", "llamacpp", "mlx")
FOUR_PROJECTS = ("ort", "ollama", "llamacpp", "mlx")
NOTE = "no route"

EMBED_FIGURES_PASS = {
    "texts_compared": 3, "texts_unanswered": 0, "cosine_minimum": 0.9995, "cosine_first_percentile": 0.9995,
    "cosine_mean": 0.9999, "texts_below_threshold": 0, "every_text_reaches_threshold": True,
}
EMBED_FIGURES_FAIL = {**EMBED_FIGURES_PASS, "texts_below_threshold": 1, "every_text_reaches_threshold": False}
GENERATE_FIGURES = {
    "positions": 10, "most_likely_equal_share": 0.9, "most_likely_in_top_five_share": 1.0, "prompts": [],
    "tie_positions": 0, "tie_positions_differing": 0, "most_likely_equal_share_outside_ties": 0.9,
    "tie_treatment": closeness.TIE_TREATMENT,
}


class BaselineCheckTest(unittest.TestCase):
    """Every test starts from a complete baseline of the three manifest
    models that passes, and changes one thing."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "models.toml").write_text(VALID_MANIFEST, encoding="utf-8")
        self.models = manifest.load(self.root / "models.toml")
        self.results = self.root / "results"
        self.selection = self.root / "selection"
        self.closeness = self.root / "closeness"
        self.sessions = 0
        self.requests_frozen = {
            f"{EMBEDDER}/requests.jsonl": embed_set().sha256,
            f"{LABELS}/requests.jsonl": "11" * 32,
            f"{GENERATIVE_DIR}/requests.jsonl": generate_set().sha256,
        }
        self.checksets_frozen = {
            f"closeness/{EMBEDDER}.jsonl": "aa" * 32,
            f"closeness/{LABELS}.jsonl": "bb" * 32,
            f"generation/{GENERATIVE_DIR}.jsonl": "cc" * 32,
        }
        self.must_be_timed: tuple[str, ...] = ()
        self.projects: tuple[str, ...] = FOUR_PROJECTS
        self.write_complete_baseline()

    # --- Writing records ---------------------------------------------------------

    def next_start(self) -> datetime:
        self.sessions += 1
        return STARTED + timedelta(seconds=self.sessions)

    def session_record(self, model: str, project: str, configuration: str = "default", *, machine=ready_machine, misses_on=()) -> dict:
        """A timed record of one project from a session over the fake adapter."""
        request_set = generate_set() if model == GENERATIVE else embed_set()
        adapters = [FakeAdapter(project, [], configuration=configuration, misses_on=misses_on)]
        session = protocol.Session(
            model=model,
            request_set=request_set,
            adapters=adapters,
            started=self.next_start(),
            readers=FakeReaders(adapters),
            machine_check=machine,
        )
        return session.run().records[0]

    def not_run_record(self, model: str, project: str, status: str = records.STATUS_CANNOT_RUN) -> dict:
        started = self.next_start()
        return records.not_run_record(
            status=status,
            model=model,
            project=project,
            session_id=protocol.session_id(started),
            date=protocol.iso_date(started),
            dry=False,
            request_set=generate_set() if model == GENERATIVE else embed_set(),
            reason=NOTE,
        )

    def write_result(self, record: dict) -> Path:
        return records.write(record, self.results / self.models.model(record["model"])["dir"])

    def write_selection(self, model: str, project: str, selected, reason=None) -> Path:
        started = self.next_start()
        kind = KIND_GENERATE if model == GENERATIVE else KIND_EMBED
        record = {
            "schema": 1,
            "model": model,
            "project": project,
            "kind": kind,
            "project_version": "1.2.3",
            "date": protocol.iso_date(started),
            "session": {"id": protocol.session_id(started)},
            "request_set": {"path": "x", "sha256": "ab" * 32},
            "machine": None,
            "candidates": [
                {
                    "name": name, "stands_in_for": None, "settings": {}, "model_files": [], "closeness": None,
                    "dropped": False, "reason": None, "screening": None, "selected": True,
                }
                for name in selected
            ],
            "selected": list(selected),
            "reason": reason,
        }
        return configurations.write(record, self.selection / self.models.model(model)["dir"])

    def closeness_record(
        self, model: str, project: str, configuration: str = "default", *, verdict="pass", through=None,
        version="1.2.3", model_files=None, reason=None, check_set_sha256=None, flag=False,
    ) -> dict:
        """A closeness record as `configurations` writes one; `through` names
        the project it was measured through where that is another."""
        started = self.next_start()
        kind = KIND_GENERATE if model == GENERATIVE else KIND_EMBED
        directory = configurations.CHECKSET_DIRECTORY[kind]
        model_dir = self.models.model(model)["dir"]
        common = dict(
            model=model,
            project=project,
            configuration=configuration,
            measured_through_project=through or project,
            measured_through_candidate=configuration if through is None else "stand-in",
            kind=kind,
            session_id=protocol.session_id(started),
            date=protocol.iso_date(started),
            check_set={
                "path": f"checksets/{directory}/{model_dir}.jsonl",
                "sha256": check_set_sha256 or self.checksets_frozen[f"{directory}/{model_dir}.jsonl"],
            },
            verdict_does_not_decide_participation=flag,
        )
        if reason is not None:
            return closeness.closeness_record(**common, reason=reason)
        if kind == KIND_GENERATE:
            figures, verdict = GENERATE_FIGURES, closeness.VERDICT_NONE
        else:
            figures = EMBED_FIGURES_PASS if verdict == "pass" else EMBED_FIGURES_FAIL
        measurement = closeness.Measurement(kind, figures, (), (), closeness.THRESHOLDS[kind], verdict)
        return closeness.closeness_record(
            **common,
            project_version=version,
            settings={"threads": "default"},
            model_files=model_files or [{"path": f"models/{project}.bin", "sha256": "ab" * 32}],
            reference={"path": "reference.json", "sha256": "ee" * 32},
            raw_results={"path": "raw.json", "sha256": "ff" * 32},
            measurement=measurement,
        )

    def write_closeness(self, record: dict) -> Path:
        return closeness.write(record, self.closeness / self.models.model(record["model"])["dir"])

    def write_complete_baseline(self):
        # The embedder: ONNX Runtime timed as ax-k2-1 runs it, llama.cpp in
        # its selected candidate, MLX unable, Ollama not taking part.
        self.write_result(self.session_record(EMBEDDER, "ort"))
        self.write_closeness(self.closeness_record(EMBEDDER, "ort", flag=True))
        self.write_selection(EMBEDDER, "llamacpp", ["f16-whole"])
        self.write_result(self.session_record(EMBEDDER, "llamacpp", "f16-whole"))
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole"))
        self.write_selection(EMBEDDER, "mlx", [], reason="no candidate remains")
        self.write_result(self.not_run_record(EMBEDDER, "mlx"))
        self.write_result(self.not_run_record(EMBEDDER, "ollama", records.STATUS_DOES_NOT_TAKE_PART))
        # The token-label model: nobody runs it.
        for project in FOUR_PROJECTS:
            self.write_result(self.not_run_record(LABELS, project))
        # The generative model: Ollama timed, its closeness measured through
        # a stand-in of llama.cpp; llama.cpp in two rungs; MLX in one rung
        # whose closeness could not be measured; ONNX Runtime not taking part.
        self.write_result(self.session_record(GENERATIVE, "ollama"))
        self.write_closeness(self.closeness_record(GENERATIVE, "ollama", through="llamacpp", version="9.9.9", flag=True))
        self.write_selection(GENERATIVE, "llamacpp", ["q4", "bf16"])
        for rung in ("q4", "bf16"):
            self.write_result(self.session_record(GENERATIVE, "llamacpp", rung))
            self.write_closeness(self.closeness_record(GENERATIVE, "llamacpp", rung))
        self.write_selection(GENERATIVE, "mlx", ["q4"])
        self.write_result(self.session_record(GENERATIVE, "mlx", "q4"))
        self.write_closeness(self.closeness_record(GENERATIVE, "mlx", "q4", reason="the adapter returns no scores"))
        self.write_result(self.not_run_record(GENERATIVE, "ort", records.STATUS_DOES_NOT_TAKE_PART))

    # --- Running the check ---------------------------------------------------------

    def findings(self, models=None) -> list[baseline_check.Finding]:
        inputs = baseline_check.Inputs(
            results=self.results,
            selection=self.selection,
            closeness=self.closeness,
            requests_frozen=self.requests_frozen,
            checksets_frozen=self.checksets_frozen,
            projects=self.projects,
            must_be_timed=self.must_be_timed,
        )
        return baseline_check.check(models or self.models.models, inputs)

    def failures(self, models=None) -> list[str]:
        return [finding.line() for finding in self.findings(models) if not finding.passed]

    def assert_one_failure(self, *fragments: str, models=None):
        failures = self.failures(models)
        self.assertEqual(len(failures), 1, failures)
        for fragment in fragments:
            self.assertIn(fragment, failures[0])

    # --- The complete baseline ----------------------------------------------------

    def test_a_complete_baseline_passes(self):
        findings = self.findings()
        self.assertEqual([finding.line() for finding in findings if not finding.passed], [])
        # One finding per pair, and one more for the second rung of llama.cpp.
        self.assertEqual(len(findings), 3 * len(FOUR_PROJECTS) + 1)
        timed = {(f.model, f.project, f.configuration) for f in findings if f.text.startswith("timed")}
        self.assertEqual(
            timed,
            {
                (EMBEDDER, "ort", "default"), (EMBEDDER, "llamacpp", "f16-whole"),
                (GENERATIVE, "ollama", "default"), (GENERATIVE, "llamacpp", "q4"),
                (GENERATIVE, "llamacpp", "bf16"), (GENERATIVE, "mlx", "q4"),
            },
        )

    def test_a_pair_without_a_record_is_named(self):
        for path in (self.results / LABELS).glob("*-mlx.json"):
            path.unlink()
        self.assert_one_failure(f"{LABELS}  mlx  -", "no result record")

    def test_a_record_that_fails_the_record_check_is_named(self):
        broken = self.results / LABELS / "broken.json"
        broken.write_text("{}", encoding="utf-8")
        self.assert_one_failure(str(broken), "not a result record")

    def test_a_dry_record_decides_nothing(self):
        record = self.session_record(EMBEDDER, "ort")
        record = copy.deepcopy(record)
        record.update(status=records.STATUS_DRY, dry=True, runs=[], run_seconds=[], median_seconds=None, spread_seconds=None)
        record["gpu"].update(process_time_ns=None, wall_seconds=None, ratio=None)
        record["single_text_seconds"] = None
        self.write_result(record)
        self.assert_one_failure(f"{EMBEDDER}  ort  default", "the status dry decides nothing")

    # --- Which record decides ------------------------------------------------------

    def test_the_newest_selection_record_names_the_configurations(self):
        # A newer selection of llama.cpp names another candidate, which has no record yet.
        self.write_selection(EMBEDDER, "llamacpp", ["f32-whole"])
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f32-whole", "has no result record")
        self.write_result(self.session_record(EMBEDDER, "llamacpp", "f32-whole"))
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f32-whole"))
        self.assertEqual(self.failures(), [])

    def test_a_selection_that_selects_nothing_needs_cannot_run(self):
        self.write_result(self.session_record(EMBEDDER, "mlx", "f16-whole"))
        self.assert_one_failure(f"{EMBEDDER}  mlx  f16-whole", "has to show cannot_run", "newest record is timed")

    def test_a_not_run_record_does_not_stand_for_a_selected_configuration(self):
        for path in (self.results / EMBEDDER).glob("*-llamacpp.json"):
            path.unlink()
        self.write_result(self.not_run_record(EMBEDDER, "llamacpp"))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "has no result record")

    def test_the_newest_record_decides_for_a_project_without_a_selection(self):
        self.write_result(self.not_run_record(EMBEDDER, "ort"))
        self.assertEqual(self.failures(), [])
        self.assertIn(
            f"ok      {EMBEDDER}  ort  -  cannot_run",
            [finding.line() for finding in self.findings()],
        )

    def test_a_project_that_has_to_be_timed_fails_on_an_excuse(self):
        self.projects = ("ort", "mlx")
        self.must_be_timed = ("mlx",)
        self.assert_one_failure(f"{EMBEDDER}  mlx  -", "mlx has to be timed", "cannot_run", models=[self.models.model(EMBEDDER)])
        self.must_be_timed = ("ort",)
        self.assertEqual(self.failures(models=[self.models.model(EMBEDDER)]), [])

    # --- The two halves of a timed record -------------------------------------------

    def test_a_timed_record_needs_a_checked_machine(self):
        self.write_result(self.session_record(EMBEDDER, "ort", machine=unchecked_machine))
        self.assert_one_failure(f"{EMBEDDER}  ort  default", "without being checked")

    def test_a_timed_record_needs_a_machine_that_passed(self):
        record = self.session_record(EMBEDDER, "ort")
        record["machine"]["failures"] = ["not on mains power: drawing from Battery Power"]
        self.write_result(record)
        self.assert_one_failure(f"{EMBEDDER}  ort  default", "machine check failed", "Battery Power")

    def test_a_timed_record_needs_the_frozen_request_set(self):
        self.requests_frozen[f"{EMBEDDER}/requests.jsonl"] = "99" * 32
        self.assertEqual(len(self.failures()), 2)
        for line in self.failures():
            self.assertIn("not the frozen one", line)

    def test_the_request_set_is_joined_on_the_model_and_never_on_the_hash(self):
        # The record's own path names another model; the hash is the model's frozen one.
        record = self.session_record(EMBEDDER, "ort")
        record["request_set"]["path"] = "elsewhere/requests.jsonl"
        self.write_result(record)
        self.assertEqual(self.failures(), [])
        del self.requests_frozen[f"{EMBEDDER}/requests.jsonl"]
        self.assertEqual(len(self.failures()), 2)
        self.assertIn("names no request set", self.failures()[0])

    def test_a_record_that_cannot_meet_the_token_rule_passes_with_its_closeness_record(self):
        self.write_result(self.session_record(GENERATIVE, "mlx", "q4", misses_on=[1, 2]))
        self.assertEqual(self.failures(), [])
        self.assertIn(
            f"ok      {GENERATIVE}  mlx  q4  cannot_meet_token_rule  closeness not_measurable",
            [finding.line() for finding in self.findings()],
        )

    # --- The closeness half -----------------------------------------------------------

    def test_a_timed_record_needs_a_closeness_record(self):
        for path in (self.closeness / EMBEDDER).glob("*-llamacpp-f16-whole.json"):
            path.unlink()
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "no closeness record")

    def test_the_closeness_record_needs_the_frozen_check_set(self):
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole", check_set_sha256="99" * 32))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "check set is not the frozen one")

    def test_a_closeness_record_of_the_project_itself_names_the_same_version_and_files(self):
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole", version="1.2.4"))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "project version 1.2.4", "result record 1.2.3")
        self.write_closeness(
            self.closeness_record(EMBEDDER, "llamacpp", "f16-whole", model_files=[{"path": "models/other.bin", "sha256": "ab" * 32}])
        )
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "other model files")

    def test_a_stand_in_closeness_record_may_name_another_version(self):
        # The baseline already holds one for Ollama; a newer one with yet another version passes too.
        self.write_closeness(self.closeness_record(GENERATIVE, "ollama", through="mlx", version="0.0.1", flag=True))
        self.assertEqual(self.failures(), [])

    def test_a_failing_verdict_fails_unless_the_configuration_is_taken_as_ax_k2_1_runs_it(self):
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole", verdict="fail"))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "verdict is fail")
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole"))
        self.write_closeness(self.closeness_record(EMBEDDER, "ort", verdict="fail", flag=True))
        self.assertEqual(self.failures(), [])

    def test_an_encoder_kind_whose_closeness_could_not_be_measured_fails(self):
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole", reason="the adapter returns no results"))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "could not be measured", "returns no results")

    def test_generated_text_passes_with_the_verdict_none_and_with_not_measurable(self):
        lines = [finding.line() for finding in self.findings()]
        self.assertIn(f"ok      {GENERATIVE}  llamacpp  q4  timed  closeness measured none", lines)
        self.assertIn(f"ok      {GENERATIVE}  mlx  q4  timed  closeness not_measurable", lines)

    def test_a_broken_closeness_file_is_named_beside_the_pair(self):
        (self.closeness / EMBEDDER / "20261111T095959Z-llamacpp-f16-whole.json").write_text("[]", encoding="utf-8")
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "not a closeness record")

    # --- The command line --------------------------------------------------------------

    def run_cli(self, *arguments) -> tuple[int, str, str]:
        requests_frozen = self.root / "requests-frozen"
        requests_frozen.write_text("".join(f"{sha}  {name}\n" for name, sha in self.requests_frozen.items()), encoding="utf-8")
        checksets_frozen = self.root / "checksets-frozen"
        checksets_frozen.write_text("".join(f"{sha}  {name}\n" for name, sha in self.checksets_frozen.items()), encoding="utf-8")
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = baseline_check.main(
                [
                    "--manifest", str(self.root / "models.toml"),
                    "--results", str(self.results),
                    "--selection", str(self.selection),
                    "--closeness", str(self.closeness),
                    "--requests-frozen", str(requests_frozen),
                    "--checksets-frozen", str(checksets_frozen),
                    *arguments,
                ]
            )
        return code, output.getvalue(), errors.getvalue()

    def test_the_command_line_passes_a_complete_baseline(self):
        code, output, errors = self.run_cli()
        self.assertEqual((code, errors), (0, ""), output)
        self.assertIn("13 passed, 0 failed", output)

    def test_the_command_line_fails_and_names_the_pair(self):
        for path in (self.results / LABELS).glob("*-ort.json"):
            path.unlink()
        code, output, errors = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn(f"FAILED  {LABELS}  ort  -: no result record", errors)
        self.assertIn("12 passed, 1 failed", output)

    def test_the_command_line_takes_a_part_and_the_projects_that_have_to_be_timed(self):
        code, output, _ = self.run_cli("--part", "generation")
        self.assertEqual(code, 0)
        self.assertIn("5 passed, 0 failed", output)
        # MLX cannot run either encoder model of the manifest, so both pairs fail.
        code, output, errors = self.run_cli("--part", "encoders", "--project", "mlx", "--must-be-timed", "mlx")
        self.assertEqual(code, 1)
        self.assertEqual(errors.count("mlx has to be timed"), 2)
        self.assertIn("0 passed, 2 failed", output)

    def test_the_command_line_refuses_a_must_be_timed_project_it_does_not_check(self):
        with self.assertRaises(SystemExit):
            self.run_cli("--project", "ort", "--must-be-timed", "asima")


if __name__ == "__main__":
    unittest.main()
