"""The asirl adapter without the runtime: the one candidate, the `create` paths (a kind the
runner does not serve, a configuration other than default, a missing or
altered model file under either hash, an architecture the runtime has no
path for, a missing runner), the runner's flags per kind, and the child
protocol against a fake child, a script that answers scripted replies for
the three encoder kinds and echoes what it was started with. The experiment
switch `ASIRL_BACKEND` (the MLX configurations in place of `default`, the
runner's environment, the record's settings) is tested with the variable
set and cleared."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from bench.harness import manifest, memory, raw
from bench.harness.adapters import asirl
from bench.harness.adapters.base import (
    AdapterContext,
    AdapterContractError,
    AdapterError,
    CannotRun,
    capped_token_limit,
    token_limit,
)
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import GIB, embed_set, request_bytes

# The BERT configuration of budget.rs's own test, as test_memory.py carries
# it, and multilingual-e5-base's in the fields the estimate reads.
BERT_CONFIG = {
    "architectures": ["BertModel"], "model_type": "bert", "hidden_size": 384, "num_hidden_layers": 6,
    "num_attention_heads": 12, "intermediate_size": 1536, "vocab_size": 30522, "max_position_embeddings": 512,
}
E5_CONFIG = {
    "model_type": "xlm-roberta", "hidden_size": 768, "num_hidden_layers": 12, "intermediate_size": 3072,
    "vocab_size": 250002, "max_position_embeddings": 514,
}

LABEL_TOKENS_LINES = [
    {"id": "t-001", "kind": "label_tokens", "texts": ["one two", "three"]},
    {"id": "t-002", "kind": "label_tokens", "texts": ["a much longer text"]},
]
LABEL_PAIRS_LINES = [
    {"id": "p-001", "kind": "label_pairs", "pairs": [["premise", "hypothesis"], ["another", "one"]]},
]


def label_tokens_set():
    return parse_request_bytes(request_bytes(LABEL_TOKENS_LINES), "tokens/requests.jsonl")


def label_pairs_set():
    return parse_request_bytes(request_bytes(LABEL_PAIRS_LINES), "pairs/requests.jsonl")

# The files of the fake model, with their content; `files` of the manifest
# entry is built from them with sizes and one hash each, as bench/models.toml
# carries them.
MODEL_CONTENT = {
    "config.json": b'{"model_type": "bert", "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1, "vocab_size": 10, "max_position_embeddings": 16}\n',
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


def token_model_entry(**overrides) -> dict:
    """The entry of a token-label model in the shape of sat-3l-sm's, under
    the name the window settings of ax-k2-1 are recorded for."""
    entry = model_entry(name="sat-3l-sm", dir="sat-3l-sm", kind="label_tokens", token_limit=512)
    for key in ("pooling", "dimension", "query_prefix", "passage_prefix"):
        del entry[key]
    entry["files"][0] = {"path": "config.json", "size": len(TOKEN_CONFIG), "git_oid": git_blob_id(TOKEN_CONFIG)}
    entry.update(overrides)
    return entry


def pair_model_entry(**overrides) -> dict:
    """The entry of the classifier, in the shape of bge-m3-zeroshot-v2.0-c's."""
    entry = token_model_entry(name="bge-m3-zeroshot-v2.0-c", dir="bge-m3-zeroshot-v2.0-c", kind="label_pairs")
    entry.update(overrides)
    return entry


TOKEN_CONFIG = b'{"model_type": "xlm-token", "hidden_size": 4}\n'
TOKEN_CONTENT = {**MODEL_CONTENT, "config.json": TOKEN_CONFIG}


def write_model(root: Path, model: dict, content: dict[str, bytes] | None = None) -> Path:
    directory = root / "models" / model["dir"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in (content or MODEL_CONTENT).items():
        (directory / name).write_bytes(data)
    return directory


def write_runner(root: Path, script: str) -> Path:
    runner = root / asirl.RUNNER
    runner.parent.mkdir(parents=True, exist_ok=True)
    runner.write_text("#!/usr/bin/env python3\n" + script, encoding="utf-8")
    runner.chmod(runner.stat().st_mode | stat.S_IXUSR)
    return runner


def context(model: dict, root: Path, configuration: str | None = None, limit: int | None = None) -> AdapterContext:
    models = manifest.Manifest(path="test", data={"models": [model], "sources": {}})
    return AdapterContext(
        model=model, manifest=models, request_set=None, repository_root=root, configuration=configuration, token_limit=limit
    )


# The fake child: the ops of bench/asirl-go, answered with scripted figures.
# "info" echoes the flags; "results" derives the vector, the ids and labels
# or the pair label from the text, by the kind of the flags, and marks a
# text or pair over the limit as shortened, as the runner does.
FAKE_RUNNER = r'''
import json, sys
flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
limit = int(flags["--limit"])
kind = flags["--kind"]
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
        import os
        backend = {"backend": "own", "mask_form": None, "cache_multiple": None, "memory_limit_bytes": None, "cache_limit_bytes": None}
        if os.environ.get("ASIRL_BACKEND") == "mlx":
            # The limits the runtime applies (runtime/src/weights/budget.rs,
            # Need::estimate_mlx), restated here as the runtime computes them:
            # the machine's 64 GiB, and the multiple of the environment, else
            # the rule FAKE_CACHE_RULE names, times the MLX activation term;
            # FAKE_CACHE_SKEW adds bytes to stand for a runtime that drifted.
            config = json.load(open(os.path.join(flags["--model"], "config.json")))
            rows = max(8192, config["max_position_embeddings"])
            activations = rows * ((8 * config["hidden_size"] + config["intermediate_size"]) * 2 + 4)
            memory_limit = 64 * 2**30
            override = os.environ.get("ASIRL_MLX_CACHE_MULTIPLE") or None
            multiple = override or os.environ["FAKE_CACHE_RULE"]
            cache = memory_limit if multiple == "none" else int(multiple) * activations
            cache += int(os.environ.get("FAKE_CACHE_SKEW", "0"))
            backend = {"backend": "mlx", "mask_form": os.environ.get("ASIRL_MLX_MASK_FORM") or "per-sequence", "cache_multiple": override, "memory_limit_bytes": memory_limit, "cache_limit_bytes": cache}
        cache = {"dir": None, "state": "unused", "build_seconds": None}
        if os.environ.get("ASIRL_BACKEND") == "llamacpp":
            backend["backend"] = "llamacpp"
            # The runner builds into the directory --cache-dir names on the
            # first load and hits it afterwards (bench/asirl-go, cacheDetails).
            directory = flags["--cache-dir"]
            os.makedirs(directory, exist_ok=True)
            marker = os.path.join(directory, "fake.gguf")
            built = not os.path.exists(marker)
            open(marker, "a").close()
            cache = {"dir": directory, "state": "built" if built else "hit", "build_seconds": 1.5 if built else None}
        reply = {"ok": True, "version": "0.1.0+abcdef012345.dirty", "chip_class": "m2", "settings": {"kind": kind, "limit": limit, "flags": flags}, "details": {"program": "fake", "build": "commit abc", "backend": backend, "cache": cache}}
    elif op == "run":
        reply = {"ok": True, "seconds": 1.5, "outcomes": [{"id": r["id"]} for r in command["requests"]]}
    elif op == "single":
        reply = {"ok": True, "seconds": [(i + 1) / 10 for i, _ in enumerate(command["requests"])]}
    elif op == "results":
        results = []
        for r in command["requests"]:
            if kind == "label_pairs":
                for index, pair in enumerate(r["pairs"]):
                    tokens = len(pair[0]) + len(pair[1]) + 4
                    entry = {"request": r["id"], "index": index, "state": "ok", "tokens": min(tokens, limit), "label": index % 2, "probabilities": [0.25, 0.75] if index % 2 else [0.75, 0.25]}
                    if tokens > limit:
                        entry["state"] = "shortened"
                        entry["note"] = f"over the limit of {limit}"
                    results.append(entry)
                continue
            for index, text in enumerate(r["texts"]):
                tokens = len(text) + 2
                entry = {"request": r["id"], "index": index, "state": "ok", "tokens": min(tokens, limit)}
                if kind == "embed":
                    entry["vector"] = [1.0, 0.0, float(len(text)), 0.5]
                else:
                    ids = [0] + [ord(c) for c in text] + [2]
                    entry["ids"] = ids
                    entry["labels"] = [1 if c == 32 else 0 for c in ids]
                if tokens > limit and kind != "label_tokens":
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
        found = asirl.candidates(context(model_entry(), Path("/nowhere")))
        self.assertEqual([candidate.name for candidate in found], ["default"])
        self.assertIsNone(found[0].stands_in_for)

    def test_a_kind_the_runner_does_not_serve_has_no_candidate(self):
        with self.assertRaises(CannotRun) as caught:
            asirl.candidates(context(model_entry(kind="generate"), Path("/nowhere")))
        self.assertIn("step 53", str(caught.exception))
        for entry in (token_model_entry(), pair_model_entry()):
            self.assertEqual([candidate.name for candidate in asirl.candidates(context(entry, Path("/nowhere")))], ["default"])


class BackendSwitchTest(unittest.TestCase):
    """The experiment switch (module header of the adapter): both candidate
    lists, the names `create` accepts, the runner's environment and the
    record's settings, with the variable set and cleared."""

    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        write_model(self.root, model_entry())
        write_runner(self.root, FAKE_RUNNER)
        records = self.root / asirl.MLXC_BUILD_RECORDS
        records.mkdir(parents=True)
        (records / "20261114T140400Z.json").write_text(json.dumps({"mlx_c": {"tag": "v0.8.0"}, "mlx": {"tag": "v0.32.4"}}), encoding="utf-8")
        # The rule the fake runner applies where no override is set: the
        # runtime's, as memory.py transcribes it.
        patcher = mock.patch.dict(os.environ, {"FAKE_CACHE_RULE": str(memory.MLX_CACHE_RULE)})
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self._directory.cleanup()

    def test_the_candidates_follow_the_variable(self):
        rule = memory.MLX_CACHE_RULE
        alternatives = [f"mlx-f16-cache{k}x" for k in asirl.MLX_CACHE_MULTIPLES if k != rule]
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx"}):
            found = asirl.candidates(context(model_entry(), self.root))
            self.assertEqual([candidate.name for candidate in found], ["mlx-f16", *alternatives, "mlx-f16-nocache"])
        # The experiment's retired variable changes nothing.
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx", "ASIRL_MLX_CACHE_LIMIT": "budget"}):
            self.assertEqual([candidate.name for candidate in asirl.candidates(context(model_entry(), self.root))][0], "mlx-f16")
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "", "ASIRL_MLX_CACHE_MULTIPLE": "2"}):
            self.assertEqual([candidate.name for candidate in asirl.candidates(context(model_entry(), self.root))], ["default"])
        with mock.patch.dict(os.environ):
            os.environ.pop("ASIRL_BACKEND", None)
            self.assertEqual([candidate.name for candidate in asirl.candidates(context(model_entry(), self.root))], ["default"])
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "metal"}):
            with self.assertRaises(AdapterError) as caught:
                asirl.candidates(context(model_entry(), self.root))
            self.assertIn("ASIRL_BACKEND", str(caught.exception))

    def test_the_mlx_configurations_name_each_multiple_once_and_the_rule_as_mlx_f16(self):
        configurations = asirl.mlx_configurations()
        self.assertEqual(configurations["mlx-f16"], memory.MLX_CACHE_RULE)
        self.assertIsNone(configurations["mlx-f16-nocache"])
        multiples = [multiple for multiple in configurations.values() if multiple is not None]
        self.assertEqual(sorted(multiples), sorted(asirl.MLX_CACHE_MULTIPLES), "every candidate multiple once, the rule's under mlx-f16")
        self.assertIn(memory.MLX_CACHE_RULE, asirl.MLX_CACHE_MULTIPLES)

    def test_create_accepts_the_names_of_the_environment_and_refuses_the_others(self):
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx"}):
            for name in asirl.MLX_CONFIGURATIONS:
                self.assertEqual(asirl.create(context(model_entry(), self.root, name)).configuration, name)
            self.assertEqual(asirl.create(context(model_entry(), self.root)).configuration, "mlx-f16")
            with self.assertRaises(CannotRun) as caught:
                asirl.create(context(model_entry(), self.root, "default"))
            self.assertIn("mlx-f16", str(caught.exception))
            # The experiment's cache configuration is retired.
            with self.assertRaises(CannotRun):
                asirl.create(context(model_entry(), self.root, "mlx-f16-cache"))
        with mock.patch.dict(os.environ):
            os.environ.pop("ASIRL_BACKEND", None)
            self.assertEqual(asirl.create(context(model_entry(), self.root)).configuration, "default")
            with self.assertRaises(CannotRun):
                asirl.create(context(model_entry(), self.root, "mlx-f16"))

    def test_the_runner_environment_carries_the_switch_and_the_rule_per_configuration(self):
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx", "ASIRL_MLX_CACHE_MULTIPLE": "4"}):
            # The rule in force carries no override, whatever the process holds.
            plain = asirl.runner_environment("mlx-f16")
            self.assertEqual(plain["ASIRL_BACKEND"], "mlx")
            self.assertNotIn("ASIRL_MLX_CACHE_MULTIPLE", plain)
            tight = asirl.runner_environment("mlx-f16-cache0x")
            self.assertEqual((tight["ASIRL_BACKEND"], tight["ASIRL_MLX_CACHE_MULTIPLE"]), ("mlx", "0"))
            self.assertEqual(asirl.runner_environment("mlx-f16-nocache")["ASIRL_MLX_CACHE_MULTIPLE"], "none")
            default = asirl.runner_environment("default")
            self.assertNotIn("ASIRL_BACKEND", default)
            self.assertNotIn("ASIRL_MLX_CACHE_MULTIPLE", default)
            self.assertEqual(default.get("PATH"), os.environ.get("PATH"))

    def test_the_cache_limit_is_the_multiple_of_the_mlx_activation_term(self):
        config = json.dumps(BERT_CONFIG).encode("ascii")
        content = {**MODEL_CONTENT, "config.json": config, "model.safetensors": b"w" * 1000}
        model_dir = write_model(self.root, model_entry(dir="estimated"), content)
        activations = memory.mlx_activation_bytes(BERT_CONFIG)
        self.assertEqual(activations, 8192 * ((8 * 384 + 1536) * 2 + 4))
        self.assertEqual(asirl.expected_cache_limit("mlx-f16", model_dir), memory.MLX_CACHE_RULE * activations)
        self.assertEqual(asirl.expected_cache_limit("mlx-f16-cache0x", model_dir), 0)
        self.assertIsNone(asirl.expected_cache_limit("mlx-f16-nocache", model_dir))
        (model_dir / "config.json").write_text(json.dumps({"model_type": "gte"}), encoding="utf-8")
        with self.assertRaises(AdapterError) as caught:
            asirl.expected_cache_limit("mlx-f16", model_dir)
        self.assertIn("cannot be computed", str(caught.exception))
        # multilingual-e5-base, the figure runtime/src/weights/budget.rs's
        # own test pins: 8 192 rows of 8 H + I fp16 values and an id each.
        self.assertEqual(memory.mlx_activation_bytes(E5_CONFIG), 151_027_712)

    def test_a_runtime_applying_another_cache_limit_than_the_transcription_is_refused(self):
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx", "FAKE_CACHE_SKEW": "7"}):
            adapter = asirl.create(context(model_entry(), self.root, "mlx-f16-cache2x" if memory.MLX_CACHE_RULE != 2 else "mlx-f16-cache4x"))
            adapter.load()
            try:
                with self.assertRaises(AdapterError) as caught:
                    adapter.info()
            finally:
                adapter.unload()
            self.assertIn("budget.rs", str(caught.exception))

    def test_a_runner_reporting_another_rule_than_the_one_set_is_refused(self):
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx"}):
            adapter = asirl.create(context(model_entry(), self.root, "mlx-f16-nocache"))
            adapter._environment["ASIRL_MLX_CACHE_MULTIPLE"] = "1"
            adapter.load()
            try:
                with self.assertRaises(AdapterError) as caught:
                    adapter.info()
            finally:
                adapter.unload()
            self.assertIn("ASIRL_MLX_CACHE_MULTIPLE", str(caught.exception))

    def test_default_wraps_the_weight_files_and_the_mlx_configurations_copy_them(self):
        self.assertTrue(asirl.wraps_weight_files("default"))
        for name in asirl.MLX_CONFIGURATIONS:
            self.assertFalse(asirl.wraps_weight_files(name), name)
        for name in ("mlx-f32", "mlx-f16-cache"):
            with self.assertRaises(AdapterContractError):
                asirl.wraps_weight_files(name)

    def info(self, configuration: str):
        adapter = asirl.create(context(model_entry(), self.root, configuration))
        adapter.load()
        try:
            return adapter.info()
        finally:
            adapter.unload()

    def test_the_record_settings_of_an_mlx_configuration_carry_the_backend_facts(self):
        activations = memory.mlx_activation_bytes(json.loads(MODEL_CONTENT["config.json"]))
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx"}):
            info = self.info("mlx-f16-cache0x")
            self.assertEqual(info.settings["configuration"], "mlx-f16-cache0x")
            self.assertEqual(info.settings["backend"], "mlx")
            self.assertEqual(info.settings["mask_form"], "per-sequence")
            self.assertEqual(info.settings["pooling"], "mean")
            self.assertEqual((info.settings["cache_rule"], info.settings["cache_multiple"]), ("0x", 0))
            self.assertEqual(info.settings["cache_limit_bytes"], 0)
            self.assertEqual(info.settings["cache_limit_source"], asirl.CACHE_LIMIT_SOURCE_MULTIPLE)
            self.assertEqual(info.settings["memory_limit_bytes"], 64 * GIB)
            self.assertEqual((info.settings["mlx_c_version"], info.settings["mlx_version"]), ("v0.8.0", "v0.32.4"))
            self.assertIn("fp16", info.settings["load"])
            self.assertIn("float32", info.settings["normalise"])
            self.assertEqual(info.details["backend"]["backend"], "mlx")
            # The rule in force, named mlx-f16, with no override.
            info = self.info("mlx-f16")
            rule = memory.MLX_CACHE_RULE
            self.assertEqual((info.settings["cache_rule"], info.settings["cache_multiple"]), (f"{rule}x", rule))
            self.assertEqual(info.settings["cache_limit_bytes"], rule * activations)
            self.assertEqual(info.settings["cache_limit_source"], asirl.CACHE_LIMIT_SOURCE_RULE)
            self.assertIsNone(info.details["backend"]["cache_multiple"])
            # No cache limit of its own: the cache limit is the memory limit.
            info = self.info("mlx-f16-nocache")
            self.assertEqual((info.settings["cache_rule"], info.settings["cache_multiple"]), ("none", None))
            self.assertEqual(info.settings["cache_limit_bytes"], 64 * GIB)
            self.assertEqual(info.settings["cache_limit_source"], asirl.CACHE_LIMIT_SOURCE_NONE)
        with mock.patch.dict(os.environ):
            os.environ.pop("ASIRL_BACKEND", None)
            info = self.info("default")
            self.assertNotIn("backend", info.settings)
            self.assertEqual(info.details["backend"]["backend"], "own")

    def test_the_llamacpp_switch_offers_one_configuration_with_the_cache_directory(self):
        # Layer plan step 11: one configuration, the runner given
        # build/asirl-cache/ and the variable, the screening override dropped.
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "llamacpp", "ASIRL_LLAMACPP_UBATCH": "rows"}):
            self.assertEqual([candidate.name for candidate in asirl.candidates(context(model_entry(), self.root))], ["llamacpp-f16"])
            adapter = asirl.create(context(model_entry(), self.root))
            self.assertEqual(adapter.configuration, "llamacpp-f16")
            environment = asirl.runner_environment("llamacpp-f16")
            self.assertEqual(environment["ASIRL_BACKEND"], "llamacpp")
            self.assertNotIn("ASIRL_LLAMACPP_UBATCH", environment)
            self.assertNotIn("ASIRL_LLAMACPP_UBATCH", asirl.runner_environment("default"))
            with self.assertRaises(CannotRun):
                asirl.create(context(model_entry(), self.root, "default"))
            first = self.info("llamacpp-f16")
            self.assertEqual(first.settings["flags"]["--cache-dir"], str(self.root / "build" / "asirl-cache"))
            self.assertEqual((first.details["cache"]["state"], first.details["cache"]["build_seconds"]), ("built", 1.5))
            self.assertEqual(first.settings["backend"], "llamacpp")
            self.assertEqual(first.settings["n_ubatch"], memory.LLAMA_UBATCH)
            self.assertIn("GGUF", first.settings["load"])
            self.assertNotIn("cache_state", first.settings)
            second = self.info("llamacpp-f16")
            self.assertEqual(second.details["cache"]["state"], "hit")
            # The memory run's build reading hands the adapter its own directory.
            adapter = asirl.create(context(model_entry(), self.root))
            scratch = self.root / "scratch-cache"
            adapter.use_cache_dir(scratch)
            adapter.load()
            try:
                info = adapter.info()
            finally:
                adapter.unload()
            self.assertEqual((info.details["cache"]["dir"], info.details["cache"]["state"]), (str(scratch), "built"))
        self.assertTrue(asirl.wraps_weight_files("llamacpp-f16"))
        self.assertTrue(asirl.builds_cached_file("llamacpp-f16"))
        for name in ("default", *asirl.MLX_CONFIGURATIONS):
            self.assertFalse(asirl.builds_cached_file(name), name)
        with self.assertRaises(AdapterContractError):
            asirl.builds_cached_file("llamacpp-q8")
        with mock.patch.dict(os.environ):
            os.environ.pop("ASIRL_BACKEND", None)
            with self.assertRaises(AdapterContractError):
                asirl.create(context(model_entry(), self.root)).use_cache_dir(self.root)

    def test_a_llamacpp_runner_that_did_not_take_the_switch_is_refused(self):
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "llamacpp"}):
            adapter = asirl.create(context(model_entry(), self.root))
            adapter._environment.pop("ASIRL_BACKEND")
            adapter.load()
            try:
                with self.assertRaises(AdapterError) as caught:
                    adapter.info()
            finally:
                adapter.unload()
            self.assertIn("llamacpp", str(caught.exception))

    def test_a_runner_that_did_not_take_the_switch_is_refused(self):
        with mock.patch.dict(os.environ, {"ASIRL_BACKEND": "mlx"}):
            adapter = asirl.create(context(model_entry(), self.root, "mlx-f16"))
            # The fake runner reads the variable from its environment; an
            # environment without it stands for a library built without the
            # feature, which ignores the variable.
            adapter._environment.pop("ASIRL_BACKEND")
            adapter.load()
            try:
                with self.assertRaises(AdapterError) as caught:
                    adapter.info()
            finally:
                adapter.unload()
            self.assertIn("ASIRL_BACKEND", str(caught.exception))


class CreateTest(unittest.TestCase):
    def test_a_kind_the_runner_does_not_serve_cannot_run_and_names_the_step(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CannotRun) as caught:
                asirl.create(context(model_entry(kind="generate"), root))
            self.assertIn("step 53", str(caught.exception))

    def test_a_token_label_model_without_window_settings_cannot_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entry = token_model_entry(name="some-other-token-model")
            write_model(root, entry, TOKEN_CONTENT)
            write_runner(root, FAKE_RUNNER)
            with self.assertRaises(CannotRun) as caught:
                asirl.create(context(entry, root))
            self.assertIn("window settings", str(caught.exception))

    def test_a_configuration_other_than_default_cannot_run(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(CannotRun):
                asirl.create(context(model_entry(), Path(directory), "f16-whole"))

    def test_a_missing_or_altered_file_is_named_under_either_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(AdapterError) as caught:
                asirl.create(context(model_entry(), root))
            self.assertIn("config.json", str(caught.exception))
            self.assertIn("make fetch-models", str(caught.exception))

            # Each file altered in turn: the size, then the content under the
            # hash its entry carries.
            altered = {**MODEL_CONTENT, "tokenizer.json": b'{"version": "1.0"}  '}
            write_model(root, model_entry(), altered)
            with self.assertRaises(AdapterError) as caught:
                asirl.create(context(model_entry(), root))
            self.assertIn("bytes", str(caught.exception))
            altered = {**MODEL_CONTENT, "tokenizer.json": b'{"version": "1.1"}\n'}
            write_model(root, model_entry(), altered)
            with self.assertRaises(AdapterError) as caught:
                asirl.create(context(model_entry(), root))
            self.assertIn("SHA-256", str(caught.exception))
            # The same length, one byte changed: only the blob id tells.
            altered = {**MODEL_CONTENT, "config.json": MODEL_CONTENT["config.json"].replace(b'"hidden_size": 4', b'"hidden_size": 8')}
            write_model(root, model_entry(), altered)
            with self.assertRaises(AdapterError) as caught:
                asirl.create(context(model_entry(), root))
            self.assertIn("git blob id", str(caught.exception))

    def test_an_architecture_the_runtime_has_no_path_for_cannot_run(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            content = {**MODEL_CONTENT, "config.json": b'{"model_type": "mistral3"}\n'}
            model = model_entry()
            model["files"][0] = {"path": "config.json", "size": len(content["config.json"]), "git_oid": git_blob_id(content["config.json"])}
            write_model(root, model, content)
            with self.assertRaises(CannotRun) as caught:
                asirl.create(context(model, root))
            self.assertIn("mistral3", str(caught.exception))
            self.assertIn("Model::load", str(caught.exception))

    def test_the_architectures_of_steps_38_and_41_pass_the_architecture_check(self):
        # The check after the architecture is the runner, so with no runner
        # on disk a built architecture reaches the build target's message and
        # an unbuilt one does not.
        for config in (b'{"model_type": "gte", "hidden_size": 768}\n', b'{"model_type": "qwen3", "hidden_size": 1024}\n'):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                content = {**MODEL_CONTENT, "config.json": config}
                model = model_entry()
                model["files"][0] = {"path": "config.json", "size": len(content["config.json"]), "git_oid": git_blob_id(content["config.json"])}
                write_model(root, model, content)
                with self.assertRaises(AdapterError) as caught:
                    asirl.create(context(model, root))
                self.assertIn(asirl.BUILD_TARGET, str(caught.exception))

    def test_a_missing_runner_names_the_build_target(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_model(root, model_entry())
            with self.assertRaises(AdapterError) as caught:
                asirl.create(context(model_entry(), root))
            self.assertIn(asirl.BUILD_TARGET, str(caught.exception))

    def test_the_adapter_names_its_project_configuration_and_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model_dir = write_model(root, model_entry())
            write_runner(root, FAKE_RUNNER)
            adapter = asirl.create(context(model_entry(), root))
            self.assertEqual(adapter.project, "asirl")
            self.assertEqual(adapter.configuration, "default")
            self.assertEqual([Path(file.path).name for file in adapter._model_files], ["config.json", "tokenizer.json", "model.safetensors"])
            self.assertEqual(adapter._model_files[1].sha256, hashlib.sha256(MODEL_CONTENT["tokenizer.json"]).hexdigest())
            self.assertEqual(adapter._model_dir, model_dir)


class ArgumentTest(unittest.TestCase):
    def test_the_flags_carry_limit_dimension_and_prefixes(self):
        arguments = asirl.arguments(model_entry(), 256)
        flags = dict(zip(arguments[::2], arguments[1::2]))
        self.assertEqual(flags, {"--kind": "embed", "--limit": "256", "--dimension": "4", "--query-prefix": "query: ", "--passage-prefix": ""})

    def test_the_flags_of_a_token_label_model_are_the_window_settings_of_ax_k2_1(self):
        # The window is the limit, whatever the run names.
        arguments = asirl.arguments(token_model_entry(), 8192)
        flags = dict(zip(arguments[::2], arguments[1::2]))
        self.assertEqual(
            flags,
            {"--kind": "label_tokens", "--limit": "512", "--stride": "256", "--last-window": "full", "--special-positions": "drop", "--threshold": "0.25"},
        )
        arguments = asirl.arguments(token_model_entry(name="xlm-roberta-base-mapa_coarse-ner"), 512)
        flags = dict(zip(arguments[::2], arguments[1::2]))
        self.assertEqual(
            flags,
            {"--kind": "label_tokens", "--limit": "512", "--stride": "128", "--last-window": "remainder", "--special-positions": "keep"},
        )
        with self.assertRaises(CannotRun):
            asirl.arguments(token_model_entry(name="unknown"), 512)

    def test_the_flags_of_the_classifier_are_the_kind_and_the_limit(self):
        self.assertEqual(asirl.arguments(pair_model_entry(), 512), ["--kind", "label_pairs", "--limit", "512"])
        self.assertEqual(asirl.arguments(pair_model_entry(), 128), ["--kind", "label_pairs", "--limit", "128"])

    def test_a_timed_run_holds_to_the_cap_of_ax_k2_1_and_a_run_that_names_a_limit_to_that(self):
        capped = model_entry(token_limit=32768, token_cap=512)
        self.assertEqual(capped_token_limit(capped), 512)
        self.assertEqual(capped_token_limit(model_entry()), 256)
        root = Path("/nowhere")
        # A timed run names no limit: the cap where the model has one.
        self.assertEqual(token_limit(context(capped, root)), 512)
        self.assertEqual(token_limit(context(model_entry(), root)), 256)
        # The closeness run names the reference's limit, above the cap.
        self.assertEqual(token_limit(context(capped, root, limit=32768)), 32768)

    def test_the_hashes_are_the_sha256_and_the_git_blob_id(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "f"
            path.write_bytes(b"hello\n")
            self.assertEqual(asirl.file_hashes(path), (hashlib.sha256(b"hello\n").hexdigest(), "ce013625030ba8dba906f756967f9e9ca394464a"))


class FakeChildTest(unittest.TestCase):
    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        write_model(self.root, model_entry())

    def tearDown(self):
        self._directory.cleanup()

    def test_the_child_protocol_from_load_to_exit(self):
        write_runner(self.root, FAKE_RUNNER)
        adapter = asirl.create(context(model_entry(), self.root))
        self.assertEqual(adapter.load(), 0.25)
        self.assertGreater(adapter.process_id(), 0)

        info = adapter.info()
        self.assertEqual(info.version, "0.1.0+abcdef012345.dirty")
        self.assertEqual(info.settings["configuration"], "default")
        self.assertEqual(info.settings["chip_class"], "m2")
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

    def test_the_runner_is_held_to_the_limit_the_run_names(self):
        """Issue 261113-1251: a capped model's closeness run is held to the
        reference's limit, so a text the reference answered in full is not
        shortened; the timed run keeps ax-k2-1's cap."""
        write_runner(self.root, FAKE_RUNNER)
        capped = model_entry(token_limit=8192, token_cap=6)
        for limit, states in ((None, {"shortened"}), (8192, set())):
            adapter = asirl.create(context(capped, self.root, limit=limit))
            adapter.load()
            try:
                info = adapter.info()
                results = adapter.results(embed_set().requests)
            finally:
                adapter.unload()
            self.assertEqual(info.settings["limit"], 6 if limit is None else limit)
            self.assertEqual({result.state for result in results if result.state != "ok"}, states)

    def test_a_shortened_text_arrives_with_its_state_and_note(self):
        write_runner(self.root, FAKE_RUNNER)
        adapter = asirl.create(context(model_entry(token_limit=6), self.root))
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

    def test_token_labels_arrive_as_ids_and_labels_in_the_raw_format(self):
        entry = token_model_entry()
        write_model(self.root, entry, TOKEN_CONTENT)
        write_runner(self.root, FAKE_RUNNER)
        adapter = asirl.create(context(entry, self.root))
        adapter.load()
        try:
            info = adapter.info()
            self.assertEqual(info.settings["kind"], "label_tokens")
            self.assertEqual(info.settings["flags"]["--stride"], "256")
            self.assertEqual(info.settings["flags"]["--special-positions"], "drop")
            requests = label_tokens_set().requests
            run = adapter.run(requests)
            self.assertEqual([outcome.request_id for outcome in run.outcomes], ["t-001", "t-002"])
            self.assertEqual(list(adapter.single_text_times(requests)), [0.1, 0.2])
            results = adapter.results(requests)
        finally:
            adapter.unload()
        self.assertEqual(len(results), 3)
        self.assertIsInstance(results[0], raw.TokenLabelsResult)
        self.assertEqual(results[0].request, "t-001")
        self.assertEqual(results[0].ids, (0, 111, 110, 101, 32, 116, 119, 111, 2))
        self.assertEqual(results[0].labels, (0, 0, 0, 0, 1, 0, 0, 0, 0))
        self.assertEqual(results[2].request, "t-002")
        self.assertTrue(all(result.state == "ok" for result in results))

    def test_pair_labels_arrive_with_the_label_and_the_probabilities(self):
        entry = pair_model_entry()
        write_model(self.root, entry, TOKEN_CONTENT)
        write_runner(self.root, FAKE_RUNNER)
        adapter = asirl.create(context(entry, self.root))
        adapter.load()
        try:
            self.assertEqual(adapter.info().settings["kind"], "label_pairs")
            requests = label_pairs_set().requests
            self.assertEqual([outcome.request_id for outcome in adapter.run(requests).outcomes], ["p-001"])
            results = adapter.results(requests)
        finally:
            adapter.unload()
        self.assertEqual(
            results,
            [
                raw.PairLabelsResult("p-001", 0, "ok", tokens=21, label=0, probabilities=(0.75, 0.25)),
                raw.PairLabelsResult("p-001", 1, "ok", tokens=14, label=1, probabilities=(0.25, 0.75)),
            ],
        )

    def test_a_failure_of_the_child_is_an_adapter_error_with_its_message(self):
        write_runner(self.root, FAKE_RUNNER)
        adapter = asirl.create(context(model_entry(), self.root))
        adapter.load()
        try:
            with self.assertRaises(AdapterError) as caught:
                adapter._call({"op": "frobnicate"})
            self.assertIn("unknown op frobnicate", str(caught.exception))
        finally:
            adapter.unload()

    def test_a_child_that_dies_before_answering_is_an_adapter_error_with_its_exit_code(self):
        write_runner(self.root, "import sys\nsys.exit(3)\n")
        adapter = asirl.create(context(model_entry(), self.root))
        with self.assertRaises(AdapterError) as caught:
            adapter.load()
        self.assertIn("exit code 3", str(caught.exception))

    def test_a_runner_without_the_chip_class_is_refused_naming_the_build_target(self):
        # A runner built before step 29 names no class; no runtime names m1.
        for replacement in ("", '"chip_class": "m1", '):
            write_runner(self.root, FAKE_RUNNER.replace('"chip_class": "m2", ', replacement))
            adapter = asirl.create(context(model_entry(), self.root))
            adapter.load()
            try:
                with self.assertRaises(AdapterError) as caught:
                    adapter.info()
            finally:
                adapter.unload()
            self.assertIn("chip class", str(caught.exception))
            self.assertIn("make asirl-go", str(caught.exception))

    def test_a_version_without_a_build_id_is_refused(self):
        write_runner(self.root, FAKE_RUNNER.replace('"0.1.0+abcdef012345.dirty"', '"0.1.0"'))
        adapter = asirl.create(context(model_entry(), self.root))
        adapter.load()
        try:
            with self.assertRaises(AdapterError) as caught:
                adapter.info()
            self.assertIn("build id", str(caught.exception))
        finally:
            adapter.unload()


if __name__ == "__main__":
    unittest.main()
