"""The asirl-only session over a fake adapter: two configurations timed
against each other, the closeness records they rest on per machine, the
record with its lead tests, and its check. No test runs a model."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from bench.harness import asirl_session, closeness, protocol, records
from bench.harness.requests import KIND_EMBED
from bench.harness.tests.fakes import (
    EMBED_LINES,
    M3_MAX,
    VALID_MANIFEST,
    FakeAdapter,
    FakeReaders,
    busy_machine,
    embed_set,
    fake_module,
    ready_machine,
    ready_machine_of,
    request_bytes,
)
from bench.harness.tests.test_variant_selection import Workspace

STARTED = datetime(2026, 11, 17, 12, 0, 0, tzinfo=timezone.utc)
SESSION = "20261117T120000Z"
EMBEDDER = "tiny-embedder"
FILES = [{"path": "models/asirl.bin", "sha256": "ab" * 32}]
FIGURES = {
    "texts_compared": 3, "texts_unanswered": 0, "cosine_minimum": 0.9995, "cosine_first_percentile": 0.9995,
    "cosine_mean": 0.9999, "texts_below_threshold": 0, "every_text_reaches_threshold": True,
}


class AsirlSessionTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "models.toml").write_text(VALID_MANIFEST, encoding="utf-8")
        (self.root / "requests" / EMBEDDER).mkdir(parents=True)
        (self.root / "requests" / EMBEDDER / "requests.jsonl").write_bytes(request_bytes(EMBED_LINES))
        self.frozen = self.root / "requests" / "FROZEN.sha256"
        self.frozen.write_text(f"{embed_set().sha256}  {EMBEDDER}/requests.jsonl\n", encoding="utf-8")
        self.closeness = self.root / "closeness"
        self.out = self.root / "sessions"
        self.log: list = []
        self.readers = FakeReaders()
        self.seconds = {"default": 1.0, "fast": 0.5}
        self.closeness_sessions = 0
        self.output = self.errors = ""

    # --- Records the session rests on ----------------------------------------------

    def write_closeness(self, configuration, *, machine=None, version="1.2.3", verdict="pass", through="asirl"):
        self.closeness_sessions += 1
        figures = FIGURES if verdict == "pass" else {**FIGURES, "texts_below_threshold": 1, "every_text_reaches_threshold": False}
        record = closeness.closeness_record(
            model=EMBEDDER,
            project="asirl",
            configuration=configuration,
            measured_through_project=through,
            measured_through_candidate=configuration,
            kind=KIND_EMBED,
            session_id=f"20261117T10000{self.closeness_sessions}Z",
            date="2026-11-17T10:00:00Z",
            check_set={"path": f"checksets/closeness/{EMBEDDER}.jsonl", "sha256": "aa" * 32},
            verdict_does_not_decide_participation=False,
            project_version=version,
            settings={"threads": "default"},
            model_files=FILES,
            reference={"path": "reference.json", "sha256": "ee" * 32},
            raw_results={"path": "raw.json", "sha256": "ff" * 32},
            measurement=closeness.Measurement(KIND_EMBED, figures, (), (), closeness.THRESHOLDS[KIND_EMBED], verdict),
            machine=machine if machine is not None else ready_machine().identity.as_record(),
        )
        return closeness.write(record, self.closeness / EMBEDDER)

    def module(self):
        def create(context):
            adapter = FakeAdapter("asirl", self.log, configuration=context.configuration, base_seconds=self.seconds[context.configuration])
            self.readers.adapters.append(adapter)
            return adapter

        return fake_module(create)

    def run_cli(self, *arguments, machine_check=ready_machine):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = asirl_session.main(
                [
                    "--manifest", str(self.root / "models.toml"),
                    "--requests", str(self.root / "requests"),
                    "--closeness", str(self.closeness),
                    "--out", str(self.out),
                    *arguments,
                ],
                find_module=lambda project, part: self.module(),
                readers=self.readers,
                machine_check=machine_check,
                now=lambda: STARTED,
            )
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def check_cli(self, *paths):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = asirl_session.main(["--check", *map(str, paths), "--requests-frozen", str(self.frozen)])
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def record_path(self) -> Path:
        return self.out / EMBEDDER / f"{SESSION}.json"

    # --- The session ------------------------------------------------------------------

    def test_two_configurations_alternate_in_one_session_and_the_faster_leads(self):
        self.write_closeness("default")
        self.write_closeness("fast")
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 0, self.errors)
        record = asirl_session.read(self.record_path())
        self.assertEqual((record["kind"], record["project"], record["model"]), ("asirl_session", "asirl", EMBEDDER))
        self.assertEqual(record["machine"]["id"], "apple-m2-max-64gb")
        self.assertTrue(record["machine"]["checked"])
        self.assertEqual(record["session"]["mode"], records.MODE_ALL_LOADED)
        self.assertEqual([entry["name"] for entry in record["configurations"]], ["default", "fast"])
        for entry in record["configurations"]:
            self.assertEqual(entry["status"], "timed")
            self.assertEqual(len(entry["run_seconds"]), records.TIMED_RUNS)
            self.assertEqual(entry["closeness"]["verdict"], "pass")
        # The rounds alternate and the starting configuration rotates.
        default, fast = record["configurations"]
        self.assertEqual([run["position"] for run in default["runs"]][:2], [1, 2])
        self.assertEqual([run["position"] for run in fast["runs"]][:2], [2, 1])
        # The lead test in both directions.
        tests = {(test["candidate"], test["competitor"]): test["leads"] for test in record["lead_tests"]}
        self.assertEqual(tests, {("default", "fast"): False, ("fast", "default"): True})
        self.assertIn("fast leads default", self.output)
        self.assertEqual(self.check_cli(self.out), 0, self.errors)
        self.assertIn("apple-m2-max-64gb", self.output)

    def test_a_configuration_without_a_closeness_record_of_this_machine_stops_before_any_load(self):
        self.write_closeness("default")
        self.write_closeness("fast", machine=M3_MAX.as_record())
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 1)
        self.assertIn("asirl fast has no closeness record on apple-m2-max-64gb", self.errors)
        self.assertIn("make configurations PROJECT=asirl MODEL=tiny-embedder", self.errors)
        self.assertEqual(self.log, [])
        self.assertFalse(self.out.exists())
        # The same records are a complete set on the M3 Max for fast alone.
        self.write_closeness("default", machine=M3_MAX.as_record())
        self.assertEqual(
            self.run_cli("--model", EMBEDDER, "--configurations", "default,fast", machine_check=ready_machine_of(M3_MAX)), 0, self.errors
        )
        self.assertEqual(asirl_session.read(self.record_path())["machine"]["id"], "apple-m3-max-128gb")

    def test_a_legacy_closeness_record_is_the_m2_maxs(self):
        self.write_closeness("default")
        path = self.write_closeness("fast")
        legacy = json.loads(path.read_text(encoding="utf-8"))
        del legacy["machine"]
        path.write_text(json.dumps(legacy), encoding="utf-8")
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 0, self.errors)

    def test_a_closeness_record_of_another_build_stops_the_session_before_its_rounds(self):
        self.write_closeness("default")
        self.write_closeness("fast", version="1.2.4")
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 1)
        self.assertIn("asirl fast is not the build its closeness record", self.errors)
        self.assertIn("1.2.4", self.errors)
        self.assertNotIn((("asirl", "run", 1)), self.log)
        self.assertFalse(self.out.exists())
        # Everything loaded was unloaded again.
        self.assertTrue(all(not adapter.loaded for adapter in self.readers.adapters))

    def test_a_failing_or_foreign_closeness_record_does_not_stand(self):
        self.write_closeness("default")
        self.write_closeness("fast", verdict="fail")
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 1)
        self.assertIn("not pass", self.errors)
        self.write_closeness("fast", through="ollama")
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 1)
        self.assertIn("not through asirl itself", self.errors)

    def test_a_session_needs_two_distinct_configurations_and_a_ready_machine(self):
        self.write_closeness("default")
        self.write_closeness("fast")
        for given in ("default", "default,default"):
            self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", given), 1)
            self.assertIn("two or more distinct configurations", self.errors)
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast", machine_check=busy_machine), 1)
        self.assertIn("not ready", self.errors)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            self.run_cli("--model", EMBEDDER)

    # --- The check ----------------------------------------------------------------------

    def written(self) -> dict:
        self.write_closeness("default")
        self.write_closeness("fast")
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 0, self.errors)
        return asirl_session.read(self.record_path())

    def test_the_check_holds_the_record_to_its_arithmetic(self):
        record = self.written()
        self.assertEqual(asirl_session.problems(record), [])
        cases = {
            "median": lambda r: r["configurations"][0].update(median_seconds=0.0),
            "lead": lambda r: r["lead_tests"][0].update(leads=True),
            "pairs": lambda r: r["lead_tests"].pop(),
            "machine": lambda r: r["machine"].pop("id"),
            "counted": lambda r: r["configurations"][1]["run_seconds"].pop(),
        }
        for name, change in cases.items():
            changed = copy.deepcopy(record)
            change(changed)
            with self.subTest(name):
                self.assertNotEqual(asirl_session.problems(changed), [])

    def test_the_check_compares_the_request_set_with_the_frozen_one(self):
        self.written()
        self.assertEqual(self.check_cli(self.record_path()), 0, self.errors)
        self.frozen.write_text(f"{'00' * 32}  {EMBEDDER}/requests.jsonl\n", encoding="utf-8")
        self.assertEqual(self.check_cli(self.record_path()), 1)
        self.assertIn("frozen", self.errors)

    def test_a_record_is_never_overwritten(self):
        self.written()
        self.assertEqual(self.run_cli("--model", EMBEDDER, "--configurations", "default,fast"), 1)
        self.assertIn("File exists", self.errors)

    def test_the_lead_tests_of_a_session_join_one_machine(self):
        record = self.written()
        # A session record names one machine; its lead tests cannot be read
        # against a record of another (records.lead_test).
        adapter = FakeAdapter("asirl", [], base_seconds=2.0)
        elsewhere = (
            protocol.Session(
                model=EMBEDDER,
                request_set=embed_set(),
                adapters=[adapter],
                started=STARTED,
                readers=FakeReaders([adapter]),
                machine_check=ready_machine_of(M3_MAX),
            )
            .run()
            .records[0]
        )
        mine = asirl_session._as_lead_record(record, record["configurations"][1])
        with self.assertRaises(records.RecordError) as caught:
            records.lead_test(mine, elsewhere)
        self.assertIn("apple-m3-max-128gb", str(caught.exception))
        self.assertIn("apple-m2-max-64gb", str(caught.exception))


class MeasureClosenessTest(Workspace):
    """`--measure-closeness` (issue 261117-1311): the closeness of each
    configuration, the routed one or not, measured through the adapter and
    written without a selection record, then the session over them."""

    def run_session(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        places = [
            "--manifest", str(self.root / "models.toml"),
            "--requests", str(self.root / "requests"),
            "--checksets", str(self.root / "checksets"),
            "--reference", str(self.root / "reference"),
            "--raw", str(self.root / "raw"),
            "--closeness", str(self.root / "closeness"),
            "--out", str(self.root / "sessions"),
        ]
        # Run from the workspace, so that a selection record written to the
        # default place would land in it and not in the repository.
        with contextlib.chdir(self.root), contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = asirl_session.main(
                [*places, "--model", EMBEDDER, *arguments],
                find_module=lambda project, part: self.module(),
                readers=self.readers,
                machine_check=ready_machine,
                now=self.now,
            )
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def closeness_records(self) -> list[Path]:
        directory = self.root / "closeness" / EMBEDDER
        return sorted(directory.glob("*.json")) if directory.is_dir() else []

    def test_without_it_a_configuration_without_a_record_stops_the_session(self):
        self.assertEqual(self.run_session("--configurations", "own-f16,mlx-f16"), 1)
        self.assertIn("asirl own-f16 has no closeness record on apple-m2-max-64gb", self.errors)
        self.assertIn("--measure-closeness", self.errors)
        self.assertEqual(self.closeness_records(), [])

    def test_it_writes_a_closeness_record_per_configuration_and_no_selection_record(self):
        self.assertEqual(self.run_session("--configurations", "own-f16,mlx-f16", "--measure-closeness"), 0, self.errors)
        written = self.closeness_records()
        self.assertEqual([closeness.read(path)["configuration"] for path in written], ["own-f16", "mlx-f16"])
        for path in written:
            record = closeness.read(path)
            self.assertEqual((record["verdict"], record["machine"]["id"]), ("pass", "apple-m2-max-64gb"))
            self.assertIn(f"closeness {path}", self.output)
        self.assertFalse((self.root / protocol.SELECTION_ROOT).exists())
        [session_path] = sorted((self.root / "sessions" / EMBEDDER).glob("*.json"))
        session = asirl_session.read(session_path)
        self.assertEqual([entry["name"] for entry in session["configurations"]], ["own-f16", "mlx-f16"])
        self.assertEqual([entry["closeness"]["path"] for entry in session["configurations"]], [str(path) for path in written])
        tests = {(test["candidate"], test["competitor"]): test["leads"] for test in session["lead_tests"]}
        self.assertEqual(tests, {("own-f16", "mlx-f16"): False, ("mlx-f16", "own-f16"): True})

    def test_a_configuration_whose_new_record_fails_stops_the_session(self):
        self.failing = {"mlx-f16"}
        self.assertEqual(self.run_session("--configurations", "own-f16,mlx-f16", "--measure-closeness"), 1)
        self.assertEqual(len(self.closeness_records()), 2)
        self.assertIn("asirl mlx-f16", self.errors)
        self.assertIn("not pass", self.errors)
        self.assertFalse((self.root / "sessions").exists())


if __name__ == "__main__":
    unittest.main()
