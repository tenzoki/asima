"""The asima adapter without the runtime: the one candidate, the `create` paths (a kind the
runner does not serve, a configuration other than default, a missing or
altered model file under either hash, an architecture the runtime has no
path for, a missing runner), the runner's flags, and the child protocol
against a fake child, a script that answers scripted replies and echoes
what it was started with."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path

from bench.harness import manifest, raw
from bench.harness.adapters import asima
from bench.harness.adapters.base import AdapterContext, AdapterError, CannotRun
from bench.harness.tests.fakes import embed_set

# The files of the fake model, with their content; `files` of the manifest
# entry is built from them with sizes and one hash each, as bench/models.toml
# carries them.
MODEL_CONTENT = {
    "config.json": b'{"model_type": "bert", "hidden_size": 4}\n',
    "tokenizer.json": b'{"version": "1.0"}\n',
    "model.safetensors": b"\x08\x00\x00\x00\x00\x00\x00\x00{}      ",
}


def git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def model_entry(**overrides) -> dict:
    files = [
        {"path": "config.json", "size": len(MODEL_CONTENT["config.json"]), "git_oid": git_blob_id(MODEL_CONTENT["config.json"])},
        {"path": "tokenizer.json", "size": len(MODEL_CONTENT["tokenizer.json"]), "sha256": hashlib.sha256(MODEL_CONTENT["tokenizer.json"]).hexdigest()},
        {
            "path": "model.safetensors",
            "size": len(MODEL_CONTENT["model.safetensors"]),
            "sha256": hashlib.sha256(MODEL_CONTENT["model.safetensors"]).hexdigest(),
            "git_oid": git_blob_id(MODEL_CONTENT["model.safetensors"]),
        },
    ]
    entry = {
        "name": "tiny-embedder",
        "dir": "tiny-embedder",
        "kind": "embed",
        "repository": "tiny/embedder",
        "revision": "0" * 40,
        "pooling": "mean",
        "dimension": 4,
        "token_limit": 256,
        "query_prefix": "query: ",
        "passage_prefix": "",
        "tokenizer": {"family": "wordpiece", "file": "tokenizer.json"},
        "files": files,
    }
    entry.update(overrides)
    return entry


def write_model(root: Path, model: dict, content: dict[str, bytes] | None = None) -> Path:
    directory = root / "models" / model["dir"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in (content or MODEL_CONTENT).items():
        (directory / name).write_bytes(data)
    return directory


def write_runner(root: Path, script: str) -> Path:
    runner = root / asima.RUNNER
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("#!/usr/bin/env python3\n" + script, encoding="utf-8")
    runner.chmod(runner.stat().st_mode | stat.S_IXUSR)
    return runner


def context(model: dict, root: Path, configuration: str | None = None) -> AdapterContext:
    models = manifest.Manifest(path="test", data={"models": [model], "sources": {}})
    return AdapterContext(model=model, manifest=models, request_set=None, repository_root=root, configuration=configuration)


# The fake child: the ops of bench/asima-go, answered with scripted figures.
# "info" echoes the flags; "results" derives the vector from the text and
# marks a text over the limit as shortened, as the runner does.
FAKE_RUNNER = r'''
import json, sys
flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
limit = int(flags["--limit"])
loaded = False
for line in sys.stdin:
    command = json.loads(line)
    op = command["op"]
    if op == "load":
        loaded = True
        reply = {"ok": True, "seconds": 0.25}
    elif op == "exit":
        break
    elif not loaded:
        reply = {"ok": False, "error": f"{op} before load"}
    elif op == "info":
        reply = {"ok": True, "version": "0.1.0+abcdef012345.dirty", "settings": {"kind": "embed", "limit": limit, "flags": flags}, "details": {"program": "fake", "build": "commit abc"}}
    elif op == "run":
        reply = {"ok": True, "seconds": 1.5, "outcomes": [{"id": r["id"]} for r in command["requests"]]}
    elif op == "single":
        reply = {"ok": True, "seconds": [(i + 1) / 10 for i, _ in enumerate(command["requests"])]}
    elif op == "results":
        results = []
        for r in command["requests"]:
            for index, text in enumerate(r["texts"]):
                tokens = len(text) + 2
                entry = {"request": r["id"], "index": index, "state": "ok", "tokens": min(tokens, limit), "vector": [1.0, 0.0, float(len(text)), 0.5]}
                if tokens > limit:
                    entry["state"] = "shortened"
                    entry["note"] = f"over the limit of {limit}"
                results.append(entry)
        reply = {"ok": True, "results": results}
    else:
        reply = {"ok": False, "error": f"unknown op {op}"}
    sys.stdout.write(json.dumps(reply) + "\n")
    sys.stdout.flush()
'''


class CandidateTest(unittest.TestCase):
    def test_the_single_candidate_is_default_and_stands_in_for_nobody(self):
        found = asima.candidates(context(model_entry(), Path("/nowhere")))
        self.assertEqual([candidate.name for candidate in found], ["default"])
        self.assertIsNone(found[0].stands_in_for)

    def test_a_kind_the_runner_does_not_serve_has_no_candidate(self):
        with self.assertRaises(CannotRun) as caught:
            asima.candidates(context(model_entry(kind="label_pairs"), Path("/nowhere")))
        self.assertIn("step 37", str(caught.exception))


class CreateTest(unittest.TestCase):
    def test_a_kind_the_runner_does_not_serve_cannot_run_and_names_the_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for kind, step in (("label_tokens", "step 37"), ("label_pairs", "step 37"), ("generate", "step 53")):
                with self.subTest(kind=kind):
                    with self.assertRaises(CannotRun) as caught:
                        asima.create(context(model_entry(kind=kind), root))
                    self.assertIn(step, str(caught.exception))

    def test_a_configuration_other_than_default_cannot_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CannotRun):
                asima.create(context(model_entry(), Path(directory), "f16-whole"))

    def test_a_missing_or_altered_file_is_named_under_either_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(AdapterError) as caught:
                asima.create(context(model_entry(), root))
            self.assertIn("config.json", str(caught.exception))
            self.assertIn("make fetch-models", str(caught.exception))

            # Each file altered in turn: the size, then the content under the
            # hash its entry carries.
            altered = {**MODEL_CONTENT, "tokenizer.json": b'{"version": "1.0"}  '}
            write_model(root, model_entry(), altered)
            with self.assertRaises(AdapterError) as caught:
                asima.create(context(model_entry(), root))
            self.assertIn("bytes", str(caught.exception))
            altered = {**MODEL_CONTENT, "tokenizer.json": b'{"version": "1.1"}\n'}
            write_model(root, model_entry(), altered)
            with self.assertRaises(AdapterError) as caught:
                asima.create(context(model_entry(), root))
            self.assertIn("SHA-256", str(caught.exception))
            altered = {**MODEL_CONTENT, "config.json": b'{"model_type": "bert", "hidden_size": 8}\n'}
            write_model(root, model_entry(), altered)
            with self.assertRaises(AdapterError) as caught:
                asima.create(context(model_entry(), root))
            self.assertIn("git blob id", str(caught.exception))

    def test_an_architecture_the_runtime_has_no_path_for_cannot_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            content = {**MODEL_CONTENT, "config.json": b'{"model_type": "xlm-roberta"}\n'}
            model = model_entry()
            model["files"][0] = {"path": "config.json", "size": len(content["config.json"]), "git_oid": git_blob_id(content["config.json"])}
            write_model(root, model, content)
            with self.assertRaises(CannotRun) as caught:
                asima.create(context(model, root))
            self.assertIn("xlm-roberta", str(caught.exception))
            self.assertIn("Model::load", str(caught.exception))

    def test_a_missing_runner_names_the_build_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_model(root, model_entry())
            with self.assertRaises(AdapterError) as caught:
                asima.create(context(model_entry(), root))
            self.assertIn(asima.BUILD_TARGET, str(caught.exception))

    def test_the_adapter_names_its_project_configuration_and_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = write_model(root, model_entry())
            write_runner(root, FAKE_RUNNER)
            adapter = asima.create(context(model_entry(), root))
            self.assertEqual(adapter.project, "asima")
            self.assertEqual(adapter.configuration, "default")
            self.assertEqual([Path(file.path).name for file in adapter._model_files], ["config.json", "tokenizer.json", "model.safetensors"])
            self.assertEqual(adapter._model_files[1].sha256, hashlib.sha256(MODEL_CONTENT["tokenizer.json"]).hexdigest())
            self.assertEqual(adapter._model_dir, model_dir)


class ArgumentTest(unittest.TestCase):
    def test_the_flags_carry_limit_dimension_and_prefixes(self):
        flags = dict(zip(asima.arguments(model_entry())[::2], asima.arguments(model_entry())[1::2]))
        self.assertEqual(flags, {"--kind": "embed", "--limit": "256", "--dimension": "4", "--query-prefix": "query: ", "--passage-prefix": ""})

    def test_the_cap_of_ax_k2_1_is_the_limit_where_the_model_has_one(self):
        self.assertEqual(asima.token_limit(model_entry(token_limit=32768, token_cap=512)), 512)
        self.assertEqual(asima.token_limit(model_entry()), 256)

    def test_the_hashes_are_the_sha256_and_the_git_blob_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "f"
            path.write_bytes(b"hello\n")
            self.assertEqual(asima.file_hashes(path), (hashlib.sha256(b"hello\n").hexdigest(), "ce013625030ba8dba906f756967f9e9ca394464a"))


class FakeChildTest(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        write_model(self.root, model_entry())

    def tearDown(self):
        self._directory.cleanup()

    def test_the_child_protocol_from_load_to_exit(self):
        write_runner(self.root, FAKE_RUNNER)
        adapter = asima.create(context(model_entry(), self.root))
        self.assertEqual(adapter.load(), 0.25)
        self.assertGreater(adapter.process_id(), 0)

        info = adapter.info()
        self.assertEqual(info.version, "0.1.0+abcdef012345.dirty")
        self.assertEqual(info.settings["configuration"], "default")
        self.assertEqual(info.settings["limit"], 256)
        flags = info.settings["flags"]
        self.assertEqual(flags["--model"], str(self.root / "models" / "tiny-embedder"))
        self.assertEqual(flags["--kind"], "embed")
        self.assertEqual(flags["--query-prefix"], "query: ")
        self.assertEqual(info.details["program"], "fake")
        self.assertEqual(info.details["model_dir"], str(self.root / "models" / "tiny-embedder"))
        self.assertEqual(len(info.model_files), 3)

        requests = embed_set().requests
        run = adapter.run(requests)
        self.assertEqual(run.seconds, 1.5)
        self.assertEqual([outcome.request_id for outcome in run.outcomes], ["e-001", "e-002", "e-003"])
        self.assertEqual(list(adapter.single_text_times(requests)), [0.1, 0.2, 0.3])

        results = adapter.results(requests)
        self.assertEqual(len(results), 6)
        self.assertEqual(results[0], raw.EmbedResult("e-001", 0, "ok", tokens=5, vector=(1.0, 0.0, 3.0, 0.5)))
        self.assertTrue(all(result.state == "ok" for result in results))

        peak = adapter.unload()
        self.assertIsInstance(peak, int)
        self.assertGreater(peak, 0)
        # The adapter may be loaded again after an unload.
        adapter.load()
        adapter.unload()

    def test_a_shortened_text_arrives_with_its_state_and_note(self):
        write_runner(self.root, FAKE_RUNNER)
        adapter = asima.create(context(model_entry(token_limit=6), self.root))
        adapter.load()
        try:
            results = adapter.results(embed_set().requests)
        finally:
            adapter.unload()
        long = [result for result in results if result.state == "shortened"]
        self.assertEqual([(result.request, result.index) for result in long], [("e-001", 2)])
        self.assertEqual(long[0].tokens, 6)
        self.assertIn("over the limit of 6", long[0].note)
        self.assertEqual(len(long[0].vector), 4)

    def test_a_failure_of_the_child_is_an_adapter_error_with_its_message(self):
        write_runner(self.root, FAKE_RUNNER)
        adapter = asima.create(context(model_entry(), self.root))
        adapter.load()
        try:
            with self.assertRaises(AdapterError) as caught:
                adapter._call({"op": "frobnicate"})
            self.assertIn("unknown op frobnicate", str(caught.exception))
        finally:
            adapter.unload()

    def test_a_child_that_dies_before_answering_is_an_adapter_error_with_its_exit_code(self):
        write_runner(self.root, "import sys\nsys.exit(3)\n")
        adapter = asima.create(context(model_entry(), self.root))
        with self.assertRaises(AdapterError) as caught:
            adapter.load()
        self.assertIn("exit code 3", str(caught.exception))

    def test_a_version_without_a_build_id_is_refused(self):
        write_runner(self.root, FAKE_RUNNER.replace('"0.1.0+abcdef012345.dirty"', '"0.1.0"'))
        adapter = asima.create(context(model_entry(), self.root))
        adapter.load()
        try:
            with self.assertRaises(AdapterError) as caught:
                adapter.info()
            self.assertIn("build id", str(caught.exception))
        finally:
            adapter.unload()


if __name__ == "__main__":
    unittest.main()
