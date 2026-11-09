"""The command line of the protocol runner, with a fake adapter handed in."""

from __future__ import annotations

import contextlib
import importlib.machinery
import io
import json
import sys
import tempfile
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

from bench.harness import protocol, records
from bench.harness.adapters.base import CannotRun, DoesNotTakePart
from bench.harness.tests.fakes import (
    EMBED_LINES,
    GENERATE_LINES,
    VALID_MANIFEST,
    FakeAdapter,
    FakeReaders,
    ready_machine,
    request_bytes,
)

STARTED = datetime(2026, 11, 9, 20, 15, 0, tzinfo=timezone.utc)
SESSION = "20261109T201500Z"


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "models.toml").write_text(VALID_MANIFEST, encoding="utf-8")
        for directory, lines in (("tiny-embedder", EMBED_LINES), ("tiny-1b", GENERATE_LINES)):
            (self.root / "requests" / directory).mkdir(parents=True)
            (self.root / "requests" / directory / "requests.jsonl").write_bytes(request_bytes(lines))
        self.facts = self.root / "requests" / "tiny-1b" / "facts.json"
        self.facts.write_text(
            json.dumps({"requests": [{"id": "g-001", "tokens": 98}, {"id": "g-002", "tokens": 101}]}),
            encoding="utf-8",
        )
        self.out = self.root / "results"
        self.readers = FakeReaders()
        self.log = []
        self.contexts = []
        self.errors = ""

    def find_factory(self, project, part):
        def create(context):
            self.contexts.append((project, part, context))
            if project == "absent":
                raise DoesNotTakePart("ax-k2-1 does not run this model through it")
            if project == "broken":
                raise CannotRun("no route for the architecture")
            adapter = FakeAdapter(project, self.log)
            self.readers.adapters.append(adapter)
            return adapter

        return create

    def run_cli(self, *arguments):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = protocol.main(
                [
                    "--manifest", str(self.root / "models.toml"),
                    "--requests", str(self.root / "requests"),
                    "--out", str(self.out),
                    *arguments,
                ],
                find_factory=self.find_factory,
                readers=self.readers,
                machine_check=ready_machine,
                now=lambda: STARTED,
            )
        self.errors = errors.getvalue()
        return code

    def record(self, directory, project):
        return json.loads((self.out / directory / f"{SESSION}-{project}.json").read_text("utf-8"))

    def test_a_dry_run_writes_one_record_per_model_and_project(self):
        code = self.run_cli(
            "--model", "tiny-embedder", "--project", "fake", "--project", "absent",
            "--project", "broken", "--dry",
        )
        self.assertEqual((code, self.errors), (0, ""))
        dry = self.record("tiny-embedder", "fake")
        self.assertEqual((dry["status"], dry["dry"], dry["model"]), ("dry", True, "tiny-embedder"))
        absent = self.record("tiny-embedder", "absent")
        self.assertEqual(absent["status"], "does_not_take_part")
        self.assertEqual(absent["reason"], "ax-k2-1 does not run this model through it")
        broken = self.record("tiny-embedder", "broken")
        self.assertEqual((broken["status"], broken["reason"]), ("cannot_run", "no route for the architecture"))
        self.assertEqual(sorted(path.name for path in self.out.iterdir()), ["tiny-embedder"])
        # Every file written passes the record check of the command line.
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(records.main(["--check", str(self.out)]), 0)

    def test_a_part_selects_its_models_and_generation_reads_the_facts_file(self):
        self.assertEqual(self.run_cli("--part", "generation", "--project", "fake"), 0)
        self.assertEqual(sorted(path.name for path in self.out.iterdir()), ["tiny-1b"])
        record = self.record("tiny-1b", "fake")
        self.assertEqual((record["status"], record["model"]), ("timed", "tiny:1b"))
        first = record["runs"][0]["requests"][0]
        self.assertEqual((first["reference_prompt_tokens"], first["prompt_token_difference"]), (98, 2))
        project, part, context = self.contexts[0]
        self.assertEqual((project, part), ("fake", "generation"))
        self.assertEqual(context.model["ollama"]["runner"], "llamacpp")
        self.assertEqual(context.request_set.kind, "generate")

    def test_a_model_is_found_by_name_and_by_directory(self):
        self.assertEqual(self.run_cli("--model", "tiny:1b", "--project", "fake", "--dry"), 0)
        self.assertTrue((self.out / "tiny-1b" / f"{SESSION}-fake.json").is_file())
        self.assertEqual(self.run_cli("--model", "no-such-model", "--project", "fake"), 1)
        self.assertIn("no model named no-such-model", self.errors)

    def test_the_encoder_part_is_handed_to_the_factory_as_encoders(self):
        self.assertEqual(self.run_cli("--model", "tiny-embedder", "--project", "fake", "--dry"), 0)
        self.assertEqual(self.contexts[0][1], "encoders")

    def test_a_record_is_never_overwritten(self):
        arguments = ("--model", "tiny-embedder", "--project", "fake", "--dry")
        self.assertEqual(self.run_cli(*arguments), 0)
        self.assertEqual(self.run_cli(*arguments), 1)
        self.assertIn("File exists", self.errors)

    def test_a_generation_set_without_its_facts_file_stops_before_any_load(self):
        self.facts.unlink()
        self.assertEqual(self.run_cli("--model", "tiny-1b", "--project", "fake"), 1)
        self.assertIn("facts.json", self.errors)
        self.assertEqual(self.log, [])
        self.assertFalse(self.out.exists())

    def test_a_facts_file_has_to_name_every_request(self):
        self.facts.write_text(json.dumps({"requests": [{"id": "g-001", "tokens": 98}]}), "utf-8")
        self.assertEqual(self.run_cli("--model", "tiny-1b", "--project", "fake"), 1)
        self.assertIn("g-002", self.errors)

    def test_the_request_set_has_to_be_of_the_kind_the_manifest_names(self):
        path = self.root / "requests" / "tiny-embedder" / "requests.jsonl"
        path.write_bytes(request_bytes(GENERATE_LINES))
        self.assertEqual(self.run_cli("--model", "tiny-embedder", "--project", "fake"), 1)
        self.assertIn("kind", self.errors)

    def test_a_model_without_a_request_set_is_an_error(self):
        self.assertEqual(self.run_cli("--model", "tiny-labels", "--project", "fake"), 1)
        self.assertIn("requests.jsonl", self.errors)


class FindAdapterFactoryTest(unittest.TestCase):
    def module(self, name):
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(name, None)
        module.create = lambda context: name
        return module

    def test_a_project_without_a_module_is_an_error(self):
        with self.assertRaises(protocol.ProtocolError):
            protocol.find_adapter_factory("nosuchproject", "encoders")
        with self.assertRaises(protocol.ProtocolError):
            protocol.find_adapter_factory("Not-A-Name", "encoders")

    def test_a_module_without_create_is_an_error(self):
        with self.assertRaises(protocol.ProtocolError) as raised:
            protocol.find_adapter_factory("base", "encoders")
        self.assertIn("create", str(raised.exception))

    def test_the_module_split_by_part_is_preferred(self):
        prefix = "bench.harness.adapters."
        modules = {
            prefix + name: self.module(prefix + name) for name in ("zz", "zz_gen", "yy")
        }
        with mock.patch.dict(sys.modules, modules):
            self.assertEqual(protocol.find_adapter_factory("zz", "generation")(None), prefix + "zz_gen")
            self.assertEqual(protocol.find_adapter_factory("zz", "encoders")(None), prefix + "zz")
            self.assertEqual(protocol.find_adapter_factory("yy", "generation")(None), prefix + "yy")


if __name__ == "__main__":
    unittest.main()
