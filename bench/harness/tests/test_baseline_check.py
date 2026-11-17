"""The baseline check against records the test writes: result records from
sessions over the fake adapter, selection and closeness records built by
hand, and frozen files whose hashes the records have to meet."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

from bench.harness import baseline_check, closeness, configurations, manifest, protocol, records
from bench.harness.requests import KIND_EMBED, KIND_GENERATE
from bench.harness.tests.fakes import (
    M3_MAX,
    VALID_MANIFEST,
    FakeAdapter,
    FakeReaders,
    embed_set,
    generate_set,
    ready_machine,
    ready_machine_of,
    unchecked_machine,
)

STARTED = datetime(2026, 11, 11, 9, 0, 0, tzinfo=timezone.utc)
EMBEDDER = "tiny-embedder"
LABELS = "tiny-labels"
GENERATIVE = "tiny:1b"
GENERATIVE_DIR = "tiny-1b"
PROJECTS = ("ort", "ollama", "llamacpp", "mlx")
FOUR_PROJECTS = ("ort", "ollama", "llamacpp", "mlx")
ASIRL = "asirl"
COMPARISON_PROJECTS = (ASIRL, *FOUR_PROJECTS)
# The name asirl's records carried before the rename, and the model files
# the fake adapter records for asirl.
OLD_NAME = "asima"
ASIRL_FILES = [{"path": f"models/{ASIRL}.bin", "sha256": "ab" * 32}]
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

    def write_selection(self, model: str, project: str, selected, reason=None, *, machine=None) -> Path:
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
            "machine": machine,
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
        version="1.2.3", model_files=None, reason=None, check_set_sha256=None, flag=False, machine=None,
    ) -> dict:
        """A closeness record as `configurations` writes one; `through` names
        the project it was measured through where that is another. Without
        `machine`, the identity block, it is a record of before step 30."""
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
            machine=machine,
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

    def write_measured(self, model: str, project: str, configuration: str = "default", **closeness_arguments) -> None:
        """The closeness record, then the timed result record of one
        configuration, in the order `make configurations` and a session
        write them: the check pairs a result record with the closeness
        record in force when its session ran."""
        self.write_closeness(self.closeness_record(model, project, configuration, **closeness_arguments))
        self.write_result(self.session_record(model, project, configuration))

    def write_complete_baseline(self):
        # The embedder: ONNX Runtime timed as ax-k2-1 runs it, llama.cpp in
        # its selected candidate, MLX unable, Ollama not taking part.
        self.write_measured(EMBEDDER, "ort", flag=True)
        self.write_selection(EMBEDDER, "llamacpp", ["f16-whole"])
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole")
        self.write_selection(EMBEDDER, "mlx", [], reason="no candidate remains")
        self.write_result(self.not_run_record(EMBEDDER, "mlx"))
        self.write_result(self.not_run_record(EMBEDDER, "ollama", records.STATUS_DOES_NOT_TAKE_PART))
        # The token-label model: nobody runs it.
        for project in FOUR_PROJECTS:
            self.write_result(self.not_run_record(LABELS, project))
        # The generative model: Ollama timed, its closeness measured through
        # a stand-in of llama.cpp; llama.cpp in two rungs; MLX in one rung
        # whose closeness could not be measured; ONNX Runtime not taking part.
        self.write_measured(GENERATIVE, "ollama", through="llamacpp", version="9.9.9", flag=True)
        self.write_selection(GENERATIVE, "llamacpp", ["q4", "bf16"])
        for rung in ("q4", "bf16"):
            self.write_measured(GENERATIVE, "llamacpp", rung)
        self.write_selection(GENERATIVE, "mlx", ["q4"])
        self.write_measured(GENERATIVE, "mlx", "q4", reason="the adapter returns no scores")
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

    def dry_record(self, model: str, project: str, configuration: str = "default") -> dict:
        """A dry record of one project, as a dry session writes one."""
        record = copy.deepcopy(self.session_record(model, project, configuration))
        record.update(status=records.STATUS_DRY, dry=True, runs=[], run_seconds=[], median_seconds=None, spread_seconds=None)
        record["gpu"].update(process_time_ns=None, wall_seconds=None, ratio=None)
        record["single_text_seconds"] = None
        return record

    def test_a_dry_record_decides_nothing(self):
        self.write_result(self.dry_record(EMBEDDER, "ort"))
        self.assert_one_failure(f"{EMBEDDER}  ort  default", "the status dry decides nothing")

    # --- Which record decides ------------------------------------------------------

    def notes(self, models=None) -> list[str]:
        return [finding.line() for finding in self.findings(models) if finding.note]

    def test_the_selection_in_force_names_the_configurations(self):
        # A newer selection of llama.cpp names another candidate. It was not
        # in force when the pair's last session ran, so the older selection
        # decides, and the newer one is a note the check does not fail on.
        self.write_selection(EMBEDDER, "llamacpp", ["f32-whole"])
        self.assertEqual(self.failures(), [])
        notes = self.notes()
        self.assertEqual(len(notes), 1, notes)
        self.assertIn(f"note    {EMBEDDER}  llamacpp  -", notes[0])
        self.assertIn("selects f32-whole", notes[0])
        # A session after it that times the older configuration runs under the
        # newer selection, which then names a configuration without a record.
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole")
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f32-whole", "has no result record")
        self.assertEqual(self.notes(), [])
        self.write_measured(EMBEDDER, "llamacpp", "f32-whole")
        self.assertEqual(self.failures(), [])
        lines = [finding.line() for finding in self.findings()]
        self.assertIn(f"ok      {EMBEDDER}  llamacpp  f32-whole  timed  closeness measured pass", lines)
        self.assertFalse([line for line in lines if f"{EMBEDDER}  llamacpp  f16-whole" in line], lines)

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
        self.projects = ("llamacpp", "mlx")
        self.must_be_timed = ("mlx",)
        self.assert_one_failure(f"{EMBEDDER}  mlx  -", "mlx has to be timed", "cannot_run", models=[self.models.model(EMBEDDER)])
        # llama.cpp is timed, through itself, passing and without the flag.
        self.must_be_timed = ("llamacpp",)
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

    def test_a_result_record_is_held_to_the_closeness_record_preceding_it(self):
        # A later closeness run of another build (the case `make compare
        # MODEL=<m>` makes beside an older part comparison) leaves the older
        # result record paired with the record in force when it ran, and only
        # a session after the later record is held to that one.
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole", version="1.2.4"))
        self.assertEqual(self.failures(), [])
        self.write_result(self.session_record(EMBEDDER, "llamacpp", "f16-whole"))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "project version 1.2.4", "result record 1.2.3")

    def test_a_closeness_record_written_after_the_session_does_not_stand_for_it(self):
        for path in (self.closeness / EMBEDDER).glob("*-llamacpp-f16-whole.json"):
            path.unlink()
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole"))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "no closeness record of the session or before it")

    def test_the_closeness_record_needs_the_frozen_check_set(self):
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole", check_set_sha256="99" * 32)
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "check set is not the frozen one")

    def test_a_closeness_record_of_the_project_itself_names_the_same_version_and_files(self):
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole", version="1.2.4")
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "project version 1.2.4", "result record 1.2.3")
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole", model_files=[{"path": "models/other.bin", "sha256": "ab" * 32}])
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "other model files")

    def test_a_stand_in_closeness_record_may_name_another_version(self):
        # The baseline already holds one for Ollama; a newer one with yet another version passes too.
        self.write_measured(GENERATIVE, "ollama", through="mlx", version="0.0.1", flag=True)
        self.assertEqual(self.failures(), [])

    def test_a_failing_verdict_fails_unless_the_configuration_is_taken_as_ax_k2_1_runs_it(self):
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole", verdict="fail")
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "verdict is fail")
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole")
        self.write_measured(EMBEDDER, "ort", verdict="fail", flag=True)
        self.assertEqual(self.failures(), [])

    def test_an_encoder_kind_whose_closeness_could_not_be_measured_fails(self):
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole", reason="the adapter returns no results")
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "could not be measured", "returns no results")

    def test_generated_text_passes_with_the_verdict_none_and_with_not_measurable(self):
        lines = [finding.line() for finding in self.findings()]
        self.assertIn(f"ok      {GENERATIVE}  llamacpp  q4  timed  closeness measured none", lines)
        self.assertIn(f"ok      {GENERATIVE}  mlx  q4  timed  closeness not_measurable", lines)

    def test_a_broken_closeness_file_is_named_beside_the_pair(self):
        (self.closeness / EMBEDDER / "20261111T095959Z-llamacpp-f16-whole.json").write_text("[]", encoding="utf-8")
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "not a closeness record")

    # --- A project that has to be timed: asirl in a comparison (plan step 32) -------

    def write_asirl(self, configuration: str = "default", **closeness_arguments) -> None:
        """asirl's records for the embedder as a comparison run writes them:
        the selection record naming its configuration, the closeness record
        measured through asirl itself and then the timed result record."""
        self.write_selection(EMBEDDER, ASIRL, [configuration])
        self.write_measured(EMBEDDER, ASIRL, configuration, **closeness_arguments)

    def comparison_failures(self) -> list[str]:
        self.projects = COMPARISON_PROJECTS
        self.must_be_timed = (ASIRL,)
        return self.failures(models=[self.models.model(EMBEDDER)])

    def assert_one_comparison_failure(self, *fragments: str):
        failures = self.comparison_failures()
        self.assertEqual(len(failures), 1, failures)
        for fragment in fragments:
            self.assertIn(fragment, failures[0])
        self.assertIn(f"{EMBEDDER}  {ASIRL}  ", failures[0])

    def test_a_comparison_with_asirl_timed_and_passing_passes(self):
        self.write_asirl()
        self.assertEqual(self.comparison_failures(), [])
        self.assertIn(
            f"ok      {EMBEDDER}  {ASIRL}  default  timed  closeness measured pass",
            [finding.line() for finding in self.findings(models=[self.models.model(EMBEDDER)])],
        )

    def test_asirl_without_any_record_is_named(self):
        self.assert_one_comparison_failure("no result record")

    def test_asirls_result_record_has_to_be_timed(self):
        # A selection that selects nothing with the cannot_run record it asks
        # for passes the baseline and fails the comparison.
        self.write_selection(EMBEDDER, ASIRL, [], reason="no candidate remains")
        self.write_result(self.not_run_record(EMBEDDER, ASIRL))
        self.assert_one_comparison_failure(f"{ASIRL} has to be timed", "cannot_run")
        self.must_be_timed = ()
        self.assertEqual(self.failures(models=[self.models.model(EMBEDDER)]), [])

    def test_asirls_dry_record_decides_nothing(self):
        self.write_asirl()
        self.write_result(self.dry_record(EMBEDDER, ASIRL))
        self.assert_one_comparison_failure("the status dry decides nothing")

    def test_asirls_result_record_has_to_be_of_the_build_of_its_closeness_record(self):
        self.write_asirl(version="0.1.0+other")
        self.assert_one_comparison_failure("project version 0.1.0+other", "result record 1.2.3")
        self.write_measured(EMBEDDER, ASIRL, model_files=[{"path": "models/other.safetensors", "sha256": "ab" * 32}])
        self.assert_one_comparison_failure("other model files")

    def test_a_later_closeness_run_of_another_build_leaves_an_older_comparison_green(self):
        # The case of 2026-11-14: `make compare MODEL=<m>` wrote asirl's
        # closeness record of a later build into the shared directory beside
        # the part comparison's result, which rests on the record before it.
        self.write_asirl()
        self.write_closeness(self.closeness_record(EMBEDDER, ASIRL, version="0.1.0+later"))
        self.assertEqual(self.comparison_failures(), [])
        self.write_result(self.session_record(EMBEDDER, ASIRL))
        self.assert_one_comparison_failure("project version 0.1.0+later", "result record 1.2.3")

    def test_asirls_closeness_verdict_has_to_be_pass(self):
        self.write_asirl(verdict="fail")
        self.assert_one_comparison_failure(f"{ASIRL} has to pass the closeness test", "verdict fail")
        self.write_measured(EMBEDDER, ASIRL, reason="the adapter returns no results")
        failures = self.comparison_failures()
        self.assertEqual(len(failures), 1, failures)
        self.assertIn(f"{ASIRL} has to pass the closeness test; the record is not_measurable", failures[0])
        self.assertIn("could not be measured: the adapter returns no results", failures[0])

    def test_asirls_closeness_record_has_to_exist(self):
        self.write_asirl()
        for path in (self.closeness / EMBEDDER).glob(f"*-{ASIRL}-default.json"):
            path.unlink()
        self.assert_one_comparison_failure("no closeness record")

    def test_asirls_closeness_record_has_to_be_measured_through_asirl_itself(self):
        self.write_asirl(through="llamacpp")
        self.assert_one_comparison_failure(f"measured through llamacpp, not through {ASIRL} itself")

    def test_asirls_closeness_record_must_not_carry_the_flag(self):
        self.write_asirl(flag=True)
        self.assert_one_comparison_failure("carries the flag that the verdict does not decide participation")
        # The same record under ONNX Runtime passes: the flag is that project's.
        self.write_measured(EMBEDDER, "ort", verdict="fail", flag=True)
        self.must_be_timed = ()
        self.projects = FOUR_PROJECTS
        self.assertEqual(self.failures(models=[self.models.model(EMBEDDER)]), [])

    # --- Records written under the old name (records.PROJECT_ALIASES) ----------------

    def test_an_asima_closeness_record_pairs_with_an_asirl_result(self):
        # The closeness pairing: the closeness record of the session's build
        # was written before the rename, the result record after it.
        self.write_selection(EMBEDDER, ASIRL, ["default"])
        self.write_closeness(self.closeness_record(EMBEDDER, OLD_NAME, model_files=ASIRL_FILES))
        self.write_result(self.session_record(EMBEDDER, ASIRL))
        self.assertEqual(self.comparison_failures(), [])
        self.assertIn(
            f"ok      {EMBEDDER}  {ASIRL}  default  timed  closeness measured pass",
            [finding.line() for finding in self.findings(models=[self.models.model(EMBEDDER)])],
        )
        with mock.patch.dict(records.PROJECT_ALIASES, clear=True):
            self.assert_one_comparison_failure("no closeness record")

    def test_an_asima_selection_and_closeness_record_pair_with_an_asirl_result(self):
        # The selection pairing: the selection in force names `fp16` and was
        # written under the old name, so `fp16` decides although a later
        # asirl record in `default`, which has no closeness record, is newer.
        self.write_selection(EMBEDDER, OLD_NAME, ["fp16"])
        self.write_closeness(self.closeness_record(EMBEDDER, OLD_NAME, "fp16", model_files=ASIRL_FILES))
        self.write_result(self.session_record(EMBEDDER, ASIRL, "fp16"))
        self.write_result(self.session_record(EMBEDDER, ASIRL, "default"))
        self.assertEqual(self.comparison_failures(), [])
        self.assertIn(
            f"ok      {EMBEDDER}  {ASIRL}  fp16  timed  closeness measured pass",
            [finding.line() for finding in self.findings(models=[self.models.model(EMBEDDER)])],
        )
        with mock.patch.dict(records.PROJECT_ALIASES, clear=True):
            self.assert_one_comparison_failure(f"{EMBEDDER}  {ASIRL}  default", "no closeness record")

    def test_a_comparison_written_entirely_under_asima_checks_green_under_asirl(self):
        # The comparison check: the session of record under compare-encoders
        # names the old name in every record, and the check runs with asirl as
        # the project that has to be timed.
        self.write_selection(EMBEDDER, OLD_NAME, ["default"])
        self.write_closeness(self.closeness_record(EMBEDDER, OLD_NAME))
        self.write_result(self.session_record(EMBEDDER, OLD_NAME))
        self.assertEqual(self.comparison_failures(), [])
        with mock.patch.dict(records.PROJECT_ALIASES, clear=True):
            self.assert_one_comparison_failure(f"{EMBEDDER}  {ASIRL}  -", "no result record")

    def test_the_session_runner_reads_an_asima_selection_as_asirls_until_a_newer_one(self):
        # The protocol runner's selection reader, which picks the
        # configurations a session times, follows the same table.
        model_dir = self.models.model(EMBEDDER)["dir"]
        self.write_selection(EMBEDDER, OLD_NAME, ["fp16"])
        self.assertEqual(protocol.read_selected(self.selection, model_dir, ASIRL).names, ("fp16",))
        self.write_selection(EMBEDDER, ASIRL, ["default"])
        self.assertEqual(protocol.read_selected(self.selection, model_dir, ASIRL).names, ("default",))
        with mock.patch.dict(records.PROJECT_ALIASES, clear=True):
            self.assertEqual(protocol.read_selected(self.selection, model_dir, OLD_NAME).names, ("fp16",))

    def test_a_closeness_record_measured_through_asima_counts_as_measured_through_asirl_itself(self):
        self.write_selection(EMBEDDER, ASIRL, ["default"])
        self.write_closeness(self.closeness_record(EMBEDDER, ASIRL, through=OLD_NAME, model_files=ASIRL_FILES))
        self.write_result(self.session_record(EMBEDDER, ASIRL))
        self.assertEqual(self.comparison_failures(), [])

    def test_a_selection_of_asirl_in_force_without_its_configuration_is_named(self):
        # A selection record written after asirl's session is not in force
        # for it; a later session that times only the older configuration ran
        # under it, and the configuration it names has no result record.
        self.write_asirl()
        self.write_selection(EMBEDDER, ASIRL, ["fp16"])
        self.assertEqual(self.comparison_failures(), [])
        self.write_measured(EMBEDDER, ASIRL)
        self.assert_one_comparison_failure("fp16", "has no result record")

    def test_an_interim_selection_leaves_the_parts_comparison_green(self):
        # The case of 2026-11-14 (issue 261114-1631): an interim run screens
        # an experiment configuration under the project name asirl, writes
        # its selection and closeness records into the shared directories and
        # its result record under bench/results/interim/, never into the
        # part's directory. The part's comparison keeps the selection its
        # session ran under, and the interim selection is a printed note.
        self.write_asirl()
        self.write_selection(EMBEDDER, ASIRL, ["mlx-f16"])
        self.write_closeness(self.closeness_record(EMBEDDER, ASIRL, "mlx-f16"))
        records.write(self.session_record(EMBEDDER, ASIRL, "mlx-f16"), self.root / "interim" / EMBEDDER)
        self.assertEqual(self.comparison_failures(), [])
        notes = self.notes(models=[self.models.model(EMBEDDER)])
        self.assertEqual(len(notes), 1, notes)
        self.assertIn(f"note    {EMBEDDER}  {ASIRL}  -", notes[0])
        self.assertIn("selects mlx-f16", notes[0])
        self.assertIn(
            f"ok      {EMBEDDER}  {ASIRL}  default  timed  closeness measured pass",
            [finding.line() for finding in self.findings(models=[self.models.model(EMBEDDER)])],
        )
        # The command line prints the note and counts only the pairs.
        projects = [argument for project in COMPARISON_PROJECTS for argument in ("--project", project)]
        code, output, errors = self.run_cli("--model", EMBEDDER, *projects, "--must-be-timed", ASIRL)
        self.assertEqual((code, errors), (0, ""), output)
        self.assertIn(f"note    {EMBEDDER}  {ASIRL}  -", output)
        self.assertIn("5 passed, 0 failed", output)

    # --- Per machine (companion plan 261116-2028, step 30) --------------------------

    def write_asirl_on_the_m3_max(self, configuration: str = "default") -> None:
        """asirl's records for the embedder as a comparison run on the M3 Max
        writes them, each naming the M3 Max."""
        self.write_selection(EMBEDDER, ASIRL, [configuration], machine=ready_machine_of(M3_MAX)().as_record())
        self.write_closeness(self.closeness_record(EMBEDDER, ASIRL, configuration, machine=M3_MAX.as_record()))
        self.write_result(self.session_record(EMBEDDER, ASIRL, configuration, machine=ready_machine_of(M3_MAX)))

    def blocks(self, machine=None) -> dict:
        self.projects = COMPARISON_PROJECTS
        self.must_be_timed = (ASIRL,)
        inputs = baseline_check.Inputs(
            results=self.results,
            selection=self.selection,
            closeness=self.closeness,
            requests_frozen=self.requests_frozen,
            checksets_frozen=self.checksets_frozen,
            projects=self.projects,
            must_be_timed=self.must_be_timed,
            machine=machine,
            this_machine=lambda: "apple-m2-max-64gb",
        )
        found = baseline_check.check_by_machine([self.models.model(EMBEDDER)], inputs)
        return {block.machine: [finding.line() for finding in block.findings if not finding.passed] for block in found}

    def test_a_legacy_closeness_record_pairs_with_a_new_m2_max_result(self):
        result = records.read(sorted((self.results / EMBEDDER).glob("*-llamacpp.json"))[-1])
        close = closeness.read(sorted((self.closeness / EMBEDDER).glob("*-llamacpp-f16-whole.json"))[-1])
        self.assertEqual(result["machine"]["id"], "apple-m2-max-64gb")
        self.assertNotIn("machine", close)
        self.assertIn(
            f"ok      {EMBEDDER}  llamacpp  f16-whole  timed  closeness measured pass",
            [finding.line() for finding in self.findings()],
        )

    def test_an_m3_max_closeness_record_does_not_pair_with_an_m2_max_result(self):
        for path in (self.closeness / EMBEDDER).glob("*-llamacpp-f16-whole.json"):
            path.unlink()
        self.write_closeness(self.closeness_record(EMBEDDER, "llamacpp", "f16-whole", machine=M3_MAX.as_record()))
        self.write_result(self.session_record(EMBEDDER, "llamacpp", "f16-whole"))
        self.assert_one_failure(f"{EMBEDDER}  llamacpp  f16-whole", "no closeness record", "on apple-m2-max-64gb")

    def test_a_result_without_a_machine_id_naming_another_chip_fails(self):
        path = sorted((self.results / EMBEDDER).glob("*-llamacpp.json"))[-1]
        record = records.read(path)
        del record["machine"]["id"]
        record["machine"]["chip"] = "Apple M3 Max"
        path.write_text(json.dumps(record), encoding="utf-8")
        failures = self.failures()
        self.assertTrue(any("not a result record" in line and "Apple M3 Max" in line for line in failures), failures)

    def test_each_machine_is_checked_apart_and_one_failing_leaves_the_other_green(self):
        self.write_asirl()
        self.write_asirl_on_the_m3_max()
        blocks = self.blocks()
        self.assertEqual(list(blocks), ["apple-m2-max-64gb", "apple-m3-max-128gb"])
        # The M2 Max's comparison is complete; asirl's newer selection of the
        # M3 Max is no note of the M2 Max's, because it is not of that machine.
        self.assertEqual(blocks["apple-m2-max-64gb"], [])
        self.assertEqual(self.notes(models=[self.models.model(EMBEDDER)]), [])
        # On the M3 Max asirl passes on its own records, and the four
        # comparison projects have none there yet.
        m3 = blocks["apple-m3-max-128gb"]
        self.assertEqual(len(m3), 4, m3)
        self.assertTrue(all("no result record" in line for line in m3), m3)
        self.assertFalse(any(f"  {ASIRL}  " in line for line in m3), m3)
        # One machine alone, by its id.
        self.assertEqual(self.blocks("apple-m2-max-64gb"), {"apple-m2-max-64gb": []})
        self.assertEqual(list(self.blocks("apple-m3-max-128gb")), ["apple-m3-max-128gb"])

    def test_the_m3_max_reads_its_own_closeness_and_selection_and_not_the_m2_maxs(self):
        # asirl on the M3 Max has a result record and no closeness record of
        # its own; the M2 Max's passing one does not stand for it.
        self.write_asirl()
        self.write_selection(EMBEDDER, ASIRL, ["default"], machine=ready_machine_of(M3_MAX)().as_record())
        self.write_result(self.session_record(EMBEDDER, ASIRL, machine=ready_machine_of(M3_MAX)))
        m3 = self.blocks("apple-m3-max-128gb")["apple-m3-max-128gb"]
        self.assertTrue(any(f"{ASIRL}  default: no closeness record" in line and "apple-m3-max-128gb" in line for line in m3), m3)
        # The session runner reads the selection of its own machine.
        directory = self.models.model(EMBEDDER)["dir"]
        self.write_selection(EMBEDDER, ASIRL, ["fp16"])
        self.assertEqual(protocol.read_selected(self.selection, directory, ASIRL, "apple-m2-max-64gb").names, ("fp16",))
        self.assertEqual(protocol.read_selected(self.selection, directory, ASIRL, "apple-m3-max-128gb").names, ("default",))
        self.assertEqual(protocol.read_selected(self.selection, directory, ASIRL, "apple-m4-pro-24gb").names, (None,))

    def test_the_command_line_prints_one_block_per_machine_and_takes_one_machine(self):
        self.write_asirl()
        self.write_asirl_on_the_m3_max()
        projects = [argument for project in COMPARISON_PROJECTS for argument in ("--project", project)]
        code, output, errors = self.run_cli("--model", EMBEDDER, *projects, "--must-be-timed", ASIRL)
        self.assertEqual(code, 1)
        self.assertIn("machine apple-m2-max-64gb\n", output)
        self.assertIn("machine apple-m2-max-64gb: 5 passed, 0 failed", output)
        self.assertIn("machine apple-m3-max-128gb: 1 passed, 4 failed", output)
        self.assertEqual(errors.count("no result record"), 4)
        self.assertTrue(output.endswith("6 passed, 4 failed\n"), output)
        code, output, errors = self.run_cli("--model", EMBEDDER, *projects, "--must-be-timed", ASIRL, "--machine", "apple-m2-max-64gb")
        self.assertEqual((code, errors), (0, ""), output)
        self.assertNotIn("apple-m3-max-128gb", output)

    def test_a_directory_without_records_is_checked_as_this_machine(self):
        empty = self.root / "empty"
        empty.mkdir()
        self.results = empty
        self.assertEqual(list(self.blocks()), ["apple-m2-max-64gb"])

    def test_the_four_comparison_projects_are_held_to_the_baseline_clauses_in_a_comparison(self):
        self.write_asirl()
        self.write_measured(EMBEDDER, "llamacpp", "f16-whole", verdict="fail")
        failures = self.comparison_failures()
        self.assertEqual(len(failures), 1, failures)
        self.assertIn(f"{EMBEDDER}  llamacpp  f16-whole: the closeness verdict is fail", failures[0])

    # --- The command line --------------------------------------------------------------

    def run_cli(self, *arguments) -> tuple[int, str, str]:
        requests_frozen = self.root / "requests-frozen"
        requests_frozen.write_text("".join(f"{sha}  {name}\n" for name, sha in self.requests_frozen.items()), encoding="utf-8")
        checksets_frozen = self.root / "checksets-frozen"
        checksets_frozen.write_text("".join(f"{sha}  {name}\n" for name, sha in self.checksets_frozen.items()), encoding="utf-8")
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = baseline_check.main(
                this_machine=lambda: "apple-m2-max-64gb",
                arguments=[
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
            self.run_cli("--project", "ort", "--must-be-timed", "asirl")

    def test_the_command_line_checks_a_comparison_with_asirl_timed(self):
        projects = [argument for project in COMPARISON_PROJECTS for argument in ("--project", project)]
        code, output, errors = self.run_cli("--model", EMBEDDER, *projects, "--must-be-timed", ASIRL)
        self.assertEqual(code, 1)
        self.assertIn(f"FAILED  {EMBEDDER}  {ASIRL}  -: no result record", errors)
        self.assertIn("4 passed, 1 failed", output)
        self.write_asirl()
        code, output, errors = self.run_cli("--model", EMBEDDER, *projects, "--must-be-timed", ASIRL)
        self.assertEqual((code, errors), (0, ""), output)
        self.assertIn("5 passed, 0 failed", output)


if __name__ == "__main__":
    unittest.main()
