"""The asirl adapter without the runtime: the one candidate, the routing
entry of the class the runner reports, the `create` paths (a kind the
runner does not serve, an unknown configuration, a missing or altered model
file under either hash, an architecture the runtime has no path for, a
backend without model code for it, a missing runner), the runner's flags per
kind, and the child protocol against a fake child, a script that answers
scripted replies for the three encoder kinds and for generation (plan step
53: the outcomes with their token counts and stop cause, the first piece,
the most likely tokens) and echoes what it was started with. A generative
model's candidates are its routed configuration and, where it differs, its
16 GB evidence configuration. The configuration names `<backend>-<weights>` pick the backend through
the runner's `--backend` flag and never through the environment (issue
`261117-1311-…`); the cache-limit measurement configurations are reachable
by name and never candidates (issue `261117-2122-…`)."""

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
from bench.harness.tests.fakes import GIB, embed_set, generate_set, request_bytes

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


# The routing entries of the fake embedder: another backend on each class, so
# a test can tell which class's entry the adapter read.
ROUTING = {
    "m2": {"backend": "own", "weights": "f16", "machine": "apple-m2-max-64gb", "session": ""},
    "m3": {"backend": "mlx", "weights": "f16", "machine": "apple-m3-max-128gb", "session": ""},
}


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
        "routing": json.loads(json.dumps(ROUTING)),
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
    for chip_class in entry["routing"]:
        entry["routing"][chip_class]["backend"] = "mlx"
    entry.update(overrides)
    return entry


def pair_model_entry(**overrides) -> dict:
    """The entry of the classifier, in the shape of bge-m3-zeroshot-v2.0-c's."""
    entry = token_model_entry(name="bge-m3-zeroshot-v2.0-c", dir="bge-m3-zeroshot-v2.0-c", kind="label_pairs")
    entry.update(overrides)
    return entry


TOKEN_CONFIG = b'{"model_type": "xlm-token", "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1, "vocab_size": 10, "max_position_embeddings": 16}\n'
TOKEN_CONTENT = {**MODEL_CONTENT, "config.json": TOKEN_CONFIG}
QWEN_CONFIG = b'{"model_type": "qwen3", "hidden_size": 4}\n'
QWEN_CONTENT = {**MODEL_CONTENT, "config.json": QWEN_CONFIG}


def qwen_model_entry() -> dict:
    """An embedder in the shape of Qwen3-Embedding-0.6B's, routed to
    llama.cpp on both classes."""
    entry = model_entry(name="tiny-qwen", dir="tiny-qwen", pooling="last")
    entry["files"][0] = {"path": "config.json", "size": len(QWEN_CONFIG), "git_oid": git_blob_id(QWEN_CONFIG)}
    for chip_class in entry["routing"]:
        entry["routing"][chip_class]["backend"] = "llamacpp"
    return entry


MINISTRAL_CONFIG = b'{"model_type": "mistral3", "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1, "vocab_size": 10, "max_position_embeddings": 16}\n'
MINISTRAL_CONTENT = {**MODEL_CONTENT, "config.json": MINISTRAL_CONFIG}
QWEN35_CONFIG = b'{"model_type": "qwen3_5", "hidden_size": 4, "intermediate_size": 8, "num_hidden_layers": 1, "vocab_size": 10, "max_position_embeddings": 16}\n'
QWEN35_CONTENT = {**MODEL_CONTENT, "config.json": QWEN35_CONFIG}


def generative_model_entry(name: str = "ministral-3:14b") -> dict:
    """A generative model in the shape of the manifest's two: ministral-3:14b
    routed to llama.cpp q8_0 on the M2 class and MLX q8_g64 on the M3 class,
    qwen3.5:9b to MLX nvfp4mo_mxfp8 on both."""
    ministral = name == "ministral-3:14b"
    config = MINISTRAL_CONFIG if ministral else QWEN35_CONFIG
    entry = model_entry(name=name, dir=name.replace(":", "-"), kind="generate", token_limit=16)
    for key in ("pooling", "dimension", "query_prefix", "passage_prefix"):
        del entry[key]
    entry["files"][0] = {"path": "config.json", "size": len(config), "git_oid": git_blob_id(config)}
    if ministral:
        entry["routing"]["m2"].update(backend="llamacpp", weights="q8_0")
        entry["routing"]["m3"].update(backend="mlx", weights="q8_g64")
    else:
        for chip_class in entry["routing"]:
            entry["routing"][chip_class].update(backend="mlx", weights="nvfp4mo_mxfp8")
    return entry


def write_model(root: Path, model: dict, content: dict[str, bytes] | None = None) -> Path:
    directory = root / "models" / model["dir"]
    directory.mkdir(parents=True, exist_ok=True)
    for name, data in (content or MODEL_CONTENT).items():
        (directory / name).write_bytes(data)
    return directory


def write_runner(root: Path, script: str) -> Path:
    runner = root / asirl.RUNNER
    runner.parent.mkdir(parents=True, exist_ok=True)
    # The runtime's cache rule, which the fake runner applies over MLX where
    # FAKE_CACHE_RULE names none.
    runner.write_text(f"#!/usr/bin/env python3\nRULE = {str(memory.MLX_CACHE_RULE)!r}\n" + script, encoding="utf-8")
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
import json, os, sys
if sys.argv[1:] == ["--chip-class"]:
    # The device's class (bench/asirl-go, --chip-class); FAKE_CHIP_CLASS
    # stands for another device.
    print(os.environ.get("FAKE_CHIP_CLASS", "m2"))
    sys.exit(0)
flags = dict(zip(sys.argv[1::2], sys.argv[2::2]))
limit = int(flags.get("--limit", 0))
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
        # The backend the library took is the one --backend named (the
        # runner's load option); FAKE_REPORT_BACKEND stands for a runner
        # that took another.
        taken = os.environ.get("FAKE_REPORT_BACKEND") or flags.get("--backend")
        # The kernel variants the forward dispatches (bench/asirl-go,
        # backendDetails): the five of a BERT embedder, apple9 for the
        # kernels --kernel-variants names; "" without the flag, off the own
        # path. FAKE_REPORT_VARIANTS stands for a runner that took another set.
        requested = flags.get("--kernel-variants")
        variants = ""
        if requested is not None:
            apple9 = requested.split(":", 1)[1].split(",") if requested.startswith("apple9:") else []
            variants = ",".join(f"{k}={'apple9' if k in apple9 else 'm2'}" for k in ("attention", "embed", "linear", "norm", "pool"))
        variants = os.environ.get("FAKE_REPORT_VARIANTS", variants)
        backend = {"backend": taken, "route": "override", "weights": flags.get("--weights"), "kernel_variants": variants, "mask_form": None, "cache_multiple": None, "memory_limit_bytes": None, "cache_limit_bytes": None}
        if taken == "mlx":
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
            multiple = override or os.environ.get("FAKE_CACHE_RULE") or RULE
            cache = memory_limit if multiple == "none" else int(multiple) * activations
            cache += int(os.environ.get("FAKE_CACHE_SKEW", "0"))
            backend.update({"mask_form": os.environ.get("ASIRL_MLX_MASK_FORM") or "per-sequence", "cache_multiple": override, "memory_limit_bytes": memory_limit, "cache_limit_bytes": cache})
        cache = {"dir": None, "state": "unused", "build_seconds": None}
        if "--cache-dir" in flags:
            # The runner builds into the directory --cache-dir names on the
            # first load and hits it afterwards (bench/asirl-go, cacheDetails):
            # a llama.cpp configuration, or a quantised MLX one.
            directory = flags["--cache-dir"]
            os.makedirs(directory, exist_ok=True)
            marker = os.path.join(directory, "fake.gguf")
            built = not os.path.exists(marker)
            open(marker, "a").close()
            cache = {"dir": directory, "state": "built" if built else "hit", "build_seconds": 1.5 if built else None}
        reply = {"ok": True, "version": "0.1.0+abcdef012345.dirty", "chip_class": os.environ.get("FAKE_CHIP_CLASS", "m2"), "settings": {"kind": kind, "limit": limit, "flags": flags}, "details": {"program": "fake", "build": "commit abc", "backend": backend, "cache": cache}}
    elif op == "run" and kind == "generate":
        # Every request to exactly max_tokens, past the end token.
        reply = {"ok": True, "seconds": 2.5, "outcomes": [{"id": r["id"], "prompt_tokens": 10 + len(r["messages"]), "generated_tokens": r["max_tokens"], "stop_cause": "limit", "details": {"generated_bytes": 3 * r["max_tokens"]}} for r in command["requests"]]}
    elif op == "first_piece":
        reply = {"ok": True, "seconds": [(i + 1) / 100 for i, _ in enumerate(command["requests"])]}
    elif op == "scores":
        # The next token after each position: the id after it, 0 at the end.
        reply = {"ok": True, "tokens": [s[1:] + [0] for s in command["sequences"]]}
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


class FakeRootTest(unittest.TestCase):
    """A repository root with the fake embedder, the fake runner and an
    mlx-c build record."""

    def setUp(self):
        self._directory = tempfile.TemporaryDirectory()
        self.root = Path(self._directory.name)
        write_model(self.root, model_entry())
        write_runner(self.root, FAKE_RUNNER)
        records = self.root / asirl.MLXC_BUILD_RECORDS
        records.mkdir(parents=True)
        (records / "20261114T140400Z.json").write_text(json.dumps({"mlx_c": {"tag": "v0.8.0"}, "mlx": {"tag": "v0.32.4"}}), encoding="utf-8")
        # The llama.cpp build records: the newest failed, so the one before
        # names the linked archives.
        records = self.root / asirl.LLAMACPP_BUILD_RECORDS
        records.mkdir(parents=True)
        for name, status, commit in (("20261116T145239Z", "built", "cd959bae"), ("20261117T061432Z", "failed", "ffffffff")):
            (records / f"{name}.json").write_text(
                json.dumps({"status": status, "llama_cpp": {"tag": "v0.9.0", "commit": commit}}), encoding="utf-8"
            )
        # No override of the process reaches a test unasked.
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in ("FAKE_CHIP_CLASS", "FAKE_CACHE_RULE", "FAKE_REPORT_BACKEND", "FAKE_REPORT_VARIANTS", "ASIRL_MLX_CACHE_MULTIPLE", "ASIRL_LLAMACPP_UBATCH"):
            os.environ.pop(key, None)

    def tearDown(self):
        self._directory.cleanup()

    def names(self, entry: dict) -> list[str]:
        return [candidate.name for candidate in asirl.candidates(context(entry, self.root))]

    def info(self, configuration: str | None, entry: dict | None = None):
        adapter = asirl.create(context(entry or model_entry(), self.root, configuration))
        adapter.load()
        try:
            return adapter.info()
        finally:
            adapter.unload()


class CandidateTest(FakeRootTest):
    def test_the_one_candidate_is_the_routing_entry_of_the_class_the_runner_reports(self):
        found = asirl.candidates(context(model_entry(), self.root))
        self.assertEqual([candidate.name for candidate in found], ["own-f16"])
        self.assertIsNone(found[0].stands_in_for)
        # Another device: the same model's m3 entry, which names MLX.
        os.environ["FAKE_CHIP_CLASS"] = "m3"
        self.assertEqual(self.names(model_entry()), ["mlx-f16"])
        del os.environ["FAKE_CHIP_CLASS"]
        for entry in (token_model_entry(), pair_model_entry()):
            self.assertEqual(self.names(entry), ["mlx-f16"])
        self.assertEqual(self.names(qwen_model_entry()), ["llamacpp-f16"])

    def test_selection_is_never_offered_a_measurement_configuration(self):
        # Issue 261117-2122: whatever the environment holds, the candidates
        # are the routed configuration alone, never a cache-limit candidate.
        for environment in ({}, {"ASIRL_MLX_CACHE_MULTIPLE": "none"}, {"ASIRL_BACKEND": "mlx"}, {"FAKE_CHIP_CLASS": "m3"}):
            with mock.patch.dict(os.environ, environment):
                found = self.names(model_entry())
                self.assertEqual(len(found), 1, environment)
                self.assertIn(found[0], asirl.ROUTING_CONFIGURATIONS, environment)
                self.assertFalse(set(found) & set(asirl.MEASUREMENT_CONFIGURATIONS), environment)
        self.assertEqual(
            sorted(asirl.MEASUREMENT_CONFIGURATIONS),
            sorted(name for name in asirl.MLX_CONFIGURATIONS if name != "mlx-f16"),
        )
        self.assertIn("mlx-f16-nocache", asirl.MEASUREMENT_CONFIGURATIONS)
        self.assertFalse(set(asirl.MEASUREMENT_CONFIGURATIONS) & set(asirl.ROUTING_CONFIGURATIONS))

    def test_the_routing_configurations_are_backend_and_weights(self):
        self.assertEqual(
            sorted(asirl.ROUTING_CONFIGURATIONS),
            ["llamacpp-f16", "llamacpp-q5_k_m", "llamacpp-q8_0", "mlx-f16", "mlx-nvfp4mo_mxfp8", "mlx-q8_g64", "own-f16"]
        )
        # Layer step 22: Ministral's two file types on llama.cpp.
        self.assertEqual(asirl.backend_and_weights("llamacpp-q5_k_m"), ("llamacpp", "q5_k_m"))
        self.assertEqual(asirl.backend_and_weights("own-f16"), ("own", "f16"))
        self.assertEqual(asirl.backend_and_weights("mlx-f16-cache0x"), ("mlx", "f16"))
        for retired in ("default", "mlx-f16-cache"):
            with self.assertRaises(AdapterContractError):
                asirl.backend_and_weights(retired)

    def test_a_kind_the_runner_does_not_serve_has_no_candidate(self):
        with self.assertRaises(CannotRun) as caught:
            asirl.candidates(context(model_entry(kind="summarise"), Path("/nowhere")))
        self.assertIn("generate", str(caught.exception))
        self.assertIn("summarise", str(caught.exception))

    def test_a_generative_model_has_its_routed_and_its_16_gb_evidence_configuration(self):
        # Plan step 53: the 14B's evidence, llama.cpp q5_k_m, differs from
        # the routed configuration on both classes; the 9B's is its routed one.
        self.assertEqual(self.names(generative_model_entry()), ["llamacpp-q8_0", "llamacpp-q5_k_m"])
        self.assertEqual(self.names(generative_model_entry("qwen3.5:9b")), ["mlx-nvfp4mo_mxfp8"])
        os.environ["FAKE_CHIP_CLASS"] = "m3"
        self.assertEqual(self.names(generative_model_entry()), ["mlx-q8_g64", "llamacpp-q5_k_m"])
        self.assertEqual(self.names(generative_model_entry("qwen3.5:9b")), ["mlx-nvfp4mo_mxfp8"])
        # An encoder never has an evidence configuration of its own.
        self.assertEqual(asirl.EVIDENCE_CONFIGURATIONS, {"ministral-3:14b": "llamacpp-q5_k_m"})

    def test_a_model_without_the_classs_entry_has_no_candidate(self):
        entry = model_entry()
        del entry["routing"]["m2"]
        with self.assertRaises(CannotRun) as caught:
            asirl.candidates(context(entry, self.root))
        self.assertIn("chip class m2", str(caught.exception))

    def test_a_runner_that_names_no_class_or_is_missing_is_refused_naming_the_build_target(self):
        write_runner(self.root, FAKE_RUNNER.replace('print(os.environ.get("FAKE_CHIP_CLASS", "m2"))', 'print("m1")'))
        with self.assertRaises(AdapterError) as caught:
            asirl.candidates(context(model_entry(), self.root))
        self.assertIn("make asirl-go", str(caught.exception))
        (self.root / asirl.RUNNER).unlink()
        with self.assertRaises(AdapterError) as caught:
            asirl.candidates(context(model_entry(), self.root))
        self.assertIn("make asirl-go", str(caught.exception))


class ConfigurationTest(FakeRootTest):
    """The configuration names the backend (issue `261117-1311-…`): the
    runner's flags, the names `create` takes, the runner's environment and
    the record's settings."""

    def test_create_takes_every_routing_and_measurement_name_and_refuses_the_retired_ones(self):
        for name in ("own-f16", "mlx-f16", *asirl.MEASUREMENT_CONFIGURATIONS):
            self.assertEqual(asirl.create(context(model_entry(), self.root, name)).configuration, name)
        # Unnamed: the routed configuration of the runner's class.
        self.assertEqual(asirl.create(context(model_entry(), self.root)).configuration, "own-f16")
        os.environ["FAKE_CHIP_CLASS"] = "m3"
        self.assertEqual(asirl.create(context(model_entry(), self.root)).configuration, "mlx-f16")
        for retired in ("default", "mlx-f16-cache"):
            with self.assertRaises(CannotRun) as caught:
                asirl.create(context(model_entry(), self.root, retired))
            self.assertIn("own-f16", str(caught.exception))

    def test_a_backend_without_model_code_for_the_model_cannot_run(self):
        with self.assertRaises(CannotRun) as caught:
            asirl.create(context(model_entry(), self.root, "llamacpp-f16"))
        self.assertIn("llamacpp", str(caught.exception))
        self.assertIn("bert", str(caught.exception))

    def test_the_configuration_and_not_the_environment_picks_the_backend(self):
        # Issue 261117-1311: one process creates and runs adapters of two
        # backends, with an environment that names neither or the other.
        for environment in ({}, {"ASIRL_BACKEND": "mlx"}, {"ASIRL_BACKEND": "own"}):
            with mock.patch.dict(os.environ, environment):
                own = asirl.create(context(model_entry(), self.root, "own-f16"))
                mlx = asirl.create(context(model_entry(), self.root, "mlx-f16"))
                for adapter, backend in ((own, "own"), (mlx, "mlx")):
                    flags = dict(zip(adapter._arguments[::2], adapter._arguments[1::2]))
                    self.assertEqual((flags["--backend"], flags["--weights"]), (backend, "f16"), environment)
                    adapter.load()
                    try:
                        info = adapter.info()
                    finally:
                        adapter.unload()
                    self.assertEqual(info.settings["backend"], backend, environment)
                    self.assertEqual(info.settings["weights"], "f16")
                    self.assertEqual(info.details["backend"]["backend"], backend)
                    self.assertEqual(info.settings["configuration"], f"{backend}-f16")

    def test_an_a9_configuration_names_its_apple9_kernels_sorted(self):
        # Plan step 32 (261116-2028): own-f16, or own-f16-a9.<k>.<k>.
        self.assertEqual(asirl.apple9_configuration([]), "own-f16")
        self.assertEqual(asirl.apple9_configuration(["norm", "attention"]), "own-f16-a9.attention.norm")
        with self.assertRaises(AdapterContractError):
            asirl.apple9_configuration(["mlp"])
        self.assertEqual(asirl.apple9_kernels("own-f16-a9.attention.norm"), ("attention", "norm"))
        for name in ("own-f16-a9.norm.attention", "own-f16-a9.norm.norm", "own-f16-a9.mlp", "own-f16-a9.", "own-f16"):
            self.assertIsNone(asirl.apple9_kernels(name), name)
        self.assertEqual(asirl.backend_and_weights("own-f16-a9.norm"), ("own", "f16"))
        self.assertEqual(asirl.kernel_variants_flag("own-f16"), "m2")
        self.assertEqual(asirl.kernel_variants_flag("own-f16-a9.attention.norm"), "apple9:attention,norm")
        self.assertIsNone(asirl.kernel_variants_flag("mlx-f16"))
        with self.assertRaises(CannotRun):
            asirl.create(context(model_entry(), self.root, "own-f16-a9.norm.attention"))

    def test_a_kernel_without_an_apple9_set_names_no_configuration(self):
        # Issue 261122-1530: gate and linear have no Apple9 set in
        # runtime/src/gpu/variants.rs, so the runtime refuses them at load
        # and the adapter refuses them before it: no a9 name, no create.
        self.assertEqual(asirl.KERNELS, ("attention", "embed", "norm", "pool"))
        for kernel in ("gate", "linear"):
            with self.assertRaises(AdapterContractError):
                asirl.apple9_configuration([kernel])
            with self.assertRaises(AdapterContractError):
                asirl.apple9_configuration(["norm", kernel])
            for name in (f"own-f16-a9.{kernel}", f"own-f16-a9.{kernel}.norm"):
                self.assertIsNone(asirl.apple9_kernels(name), name)
                self.assertIsNone(asirl.kernel_variants_flag(name), name)
                with self.assertRaises(CannotRun):
                    asirl.create(context(model_entry(), self.root, name))

    def test_the_routed_configuration_of_an_own_entry_carries_its_apple9_kernels(self):
        entry = model_entry()
        entry["routing"]["m3"] = {"backend": "own", "weights": "f16", "machine": "apple-m3-max-128gb", "session": "", "apple9_kernels": ["norm"], "variant_sessions": {"norm": ""}}
        os.environ["FAKE_CHIP_CLASS"] = "m3"
        self.assertEqual(self.names(entry), ["own-f16-a9.norm"])
        del os.environ["FAKE_CHIP_CLASS"]
        self.assertEqual(self.names(entry), ["own-f16"])

    def test_every_record_carries_the_kernel_variants_the_runner_reports(self):
        cases = {
            "own-f16": ("m2", "attention=m2,embed=m2,linear=m2,norm=m2,pool=m2"),
            "own-f16-a9.pool": ("apple9:pool", "attention=m2,embed=m2,linear=m2,norm=m2,pool=apple9"),
            "own-f16-a9.attention.norm": ("apple9:attention,norm", "attention=apple9,embed=m2,linear=m2,norm=apple9,pool=m2"),
            "mlx-f16": (None, ""),
        }
        for configuration, (flag, reported) in cases.items():
            adapter = asirl.create(context(model_entry(), self.root, configuration))
            flags = dict(zip(adapter._arguments[::2], adapter._arguments[1::2]))
            self.assertEqual(flags.get("--kernel-variants"), flag, configuration)
            info = self.info(configuration)
            self.assertEqual(info.settings["kernel_variants"], reported, configuration)
            self.assertEqual(info.settings["configuration"], configuration)
            self.assertEqual(info.settings["backend"], "mlx" if flag is None else "own")

    def test_a_runner_reporting_another_kernel_variant_set_is_refused(self):
        os.environ["FAKE_REPORT_VARIANTS"] = "attention=m2,embed=m2,linear=m2,norm=m2,pool=m2"
        with self.assertRaises(AdapterError) as caught:
            self.info("own-f16-a9.pool")
        self.assertIn("own-f16-a9.pool", str(caught.exception))
        os.environ["FAKE_REPORT_VARIANTS"] = "linear=m2"
        with self.assertRaises(AdapterError):
            self.info("mlx-f16")

    def test_a_runner_reporting_another_backend_than_the_configuration_is_refused(self):
        os.environ["FAKE_REPORT_BACKEND"] = "own"
        with self.assertRaises(AdapterError) as caught:
            self.info("mlx-f16")
        self.assertIn("asks for the backend mlx", str(caught.exception))

    def test_a_routed_configuration_is_held_to_the_class_the_loaded_model_reports(self):
        adapter = asirl.create(context(model_entry(), self.root))
        adapter._environment["FAKE_CHIP_CLASS"] = "m3"
        adapter.load()
        try:
            with self.assertRaises(AdapterError) as caught:
                adapter.info()
        finally:
            adapter.unload()
        self.assertIn("chip class m2", str(caught.exception))
        # A named configuration is the caller's, on any class.
        os.environ["FAKE_CHIP_CLASS"] = "m3"
        self.assertEqual(self.info("own-f16").settings["chip_class"], "m3")

    def test_the_mlx_configurations_name_each_multiple_once_and_the_rule_as_mlx_f16(self):
        configurations = asirl.mlx_configurations()
        self.assertEqual(configurations["mlx-f16"], memory.MLX_CACHE_RULE)
        self.assertIsNone(configurations["mlx-f16-nocache"])
        multiples = [multiple for multiple in configurations.values() if multiple is not None]
        self.assertEqual(sorted(multiples), sorted(asirl.MLX_CACHE_MULTIPLES), "every candidate multiple once, the rule's under mlx-f16")
        self.assertIn(memory.MLX_CACHE_RULE, asirl.MLX_CACHE_MULTIPLES)

    def test_the_runner_environment_carries_the_rule_of_a_measurement_alone(self):
        with mock.patch.dict(os.environ, {"ASIRL_MLX_CACHE_MULTIPLE": "4", "ASIRL_LLAMACPP_UBATCH": "rows"}):
            # The rule in force carries no override, whatever the process holds.
            plain = asirl.runner_environment("mlx-f16")
            self.assertNotIn("ASIRL_MLX_CACHE_MULTIPLE", plain)
            self.assertEqual(asirl.runner_environment("mlx-f16-cache0x")["ASIRL_MLX_CACHE_MULTIPLE"], "0")
            self.assertEqual(asirl.runner_environment("mlx-f16-nocache")["ASIRL_MLX_CACHE_MULTIPLE"], "none")
            for name in asirl.ROUTING_CONFIGURATIONS:
                environment = asirl.runner_environment(name)
                self.assertNotIn("ASIRL_MLX_CACHE_MULTIPLE", environment, name)
                self.assertNotIn("ASIRL_LLAMACPP_UBATCH", environment, name)
                self.assertEqual(environment.get("PATH"), os.environ.get("PATH"))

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
        os.environ["FAKE_CACHE_SKEW"] = "7"
        with self.assertRaises(AdapterError) as caught:
            self.info("mlx-f16-cache2x" if memory.MLX_CACHE_RULE != 2 else "mlx-f16-cache4x")
        self.assertIn("budget.rs", str(caught.exception))

    def test_a_runner_reporting_another_rule_than_the_one_set_is_refused(self):
        adapter = asirl.create(context(model_entry(), self.root, "mlx-f16-nocache"))
        adapter._environment["ASIRL_MLX_CACHE_MULTIPLE"] = "1"
        adapter.load()
        try:
            with self.assertRaises(AdapterError) as caught:
                adapter.info()
        finally:
            adapter.unload()
        self.assertIn("ASIRL_MLX_CACHE_MULTIPLE", str(caught.exception))

    def test_the_own_configuration_wraps_the_weight_files_and_the_mlx_configurations_copy_them(self):
        self.assertTrue(asirl.wraps_weight_files("own-f16"))
        for name in asirl.MLX_CONFIGURATIONS:
            self.assertFalse(asirl.wraps_weight_files(name), name)
        for name in ("mlx-f32", "mlx-f16-cache", "default"):
            with self.assertRaises(AdapterContractError):
                asirl.wraps_weight_files(name)

    def test_the_record_settings_of_an_mlx_configuration_carry_the_backend_facts(self):
        activations = memory.mlx_activation_bytes(json.loads(MODEL_CONTENT["config.json"]))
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
        info = self.info("own-f16")
        self.assertEqual((info.settings["backend"], info.settings["weights"]), ("own", "f16"))
        self.assertNotIn("cache_rule", info.settings)
        self.assertEqual(info.details["backend"]["backend"], "own")

    def test_the_llamacpp_versions_come_from_the_newest_record_that_built(self):
        records = self.root / asirl.LLAMACPP_BUILD_RECORDS
        self.assertEqual(asirl.llamacpp_versions(self.root), {"llama_cpp_version": "v0.9.0", "llama_cpp_commit": "cd959bae"})
        (records / "20261116T145239Z.json").write_text(json.dumps({"status": "built", "llama_cpp": {}}), encoding="utf-8")
        with self.assertRaises(AdapterError):
            asirl.llamacpp_versions(self.root)
        for path in records.glob("*.json"):
            path.unlink()
        with self.assertRaises(AdapterError) as missing:
            asirl.llamacpp_versions(self.root)
        self.assertIn("make llamacpp", str(missing.exception))

    def test_the_llamacpp_configuration_runs_with_the_cache_directory(self):
        # Layer plan step 11: the runner given build/asirl-cache/, the
        # screening override dropped.
        entry = qwen_model_entry()
        write_model(self.root, entry, QWEN_CONTENT)
        self.assertEqual(self.names(entry), ["llamacpp-f16"])
        adapter = asirl.create(context(entry, self.root))
        self.assertEqual(adapter.configuration, "llamacpp-f16")
        with mock.patch.dict(os.environ, {"ASIRL_LLAMACPP_UBATCH": "rows"}):
            self.assertNotIn("ASIRL_LLAMACPP_UBATCH", asirl.runner_environment("llamacpp-f16"))
            first = self.info("llamacpp-f16", entry)
        self.assertEqual(first.settings["flags"]["--cache-dir"], str(self.root / "build" / "asirl-cache"))
        self.assertEqual(first.settings["flags"]["--backend"], "llamacpp")
        self.assertEqual((first.details["cache"]["state"], first.details["cache"]["build_seconds"]), ("built", 1.5))
        self.assertEqual(first.settings["backend"], "llamacpp")
        self.assertEqual(first.settings["n_ubatch"], memory.LLAMA_UBATCH)
        # Spec C2.4: the record names the backend's release and commit, from
        # the newest build record that built.
        self.assertEqual((first.settings["llama_cpp_version"], first.settings["llama_cpp_commit"]), ("v0.9.0", "cd959bae"))
        self.assertIn("GGUF", first.settings["load"])
        self.assertNotIn("cache_state", first.settings)
        second = self.info("llamacpp-f16", entry)
        self.assertEqual(second.details["cache"]["state"], "hit")
        # The memory run's build reading hands the adapter its own directory.
        adapter = asirl.create(context(entry, self.root))
        scratch = self.root / "scratch-cache"
        adapter.use_cache_dir(scratch)
        adapter.load()
        try:
            info = adapter.info()
        finally:
            adapter.unload()
        self.assertEqual((info.details["cache"]["dir"], info.details["cache"]["state"]), (str(scratch), "built"))
        # The own path no longer runs the model (layer plan step 15).
        with self.assertRaises(CannotRun) as refused:
            self.info("own-f16", entry)
        self.assertIn("model_type qwen3", str(refused.exception))
        self.assertTrue(asirl.wraps_weight_files("llamacpp-f16"))
        self.assertTrue(asirl.builds_cached_file("llamacpp-f16"))
        for name in ("own-f16", *asirl.MLX_CONFIGURATIONS):
            self.assertFalse(asirl.builds_cached_file(name), name)
        # Every quantised configuration of a generative model runs from a
        # file the runtime builds into the cache (plan step 53).
        for name in ("llamacpp-q8_0", "llamacpp-q5_k_m", "mlx-nvfp4mo_mxfp8", "mlx-q8_g64"):
            self.assertTrue(asirl.builds_cached_file(name), name)
        self.assertFalse(asirl.wraps_weight_files("mlx-nvfp4mo_mxfp8"))
        with self.assertRaises(AdapterContractError):
            asirl.builds_cached_file("llamacpp-q8")
        with self.assertRaises(AdapterContractError):
            asirl.create(context(model_entry(), self.root, "own-f16")).use_cache_dir(self.root)


class CreateTest(unittest.TestCase):
    def test_a_kind_the_runner_does_not_serve_cannot_run_and_names_the_kinds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with self.assertRaises(CannotRun) as caught:
                asirl.create(context(model_entry(kind="summarise"), root))
            self.assertIn("label_pairs, generate", str(caught.exception))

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
            content = {**MODEL_CONTENT, "config.json": b'{"model_type": "llama4"}\n'}
            model = model_entry()
            model["files"][0] = {"path": "config.json", "size": len(content["config.json"]), "git_oid": git_blob_id(content["config.json"])}
            write_model(root, model, content)
            with self.assertRaises(CannotRun) as caught:
                asirl.create(context(model, root))
            self.assertIn("llama4", str(caught.exception))
            self.assertIn("Model::load", str(caught.exception))

    def test_the_architectures_of_steps_38_and_41_pass_the_architecture_check(self):
        # The check after the architecture is the runner, so with no runner
        # on disk a built architecture reaches the build target's message and
        # an unbuilt one does not.
        for config in (
            b'{"model_type": "gte", "hidden_size": 768}\n',
            b'{"model_type": "qwen3", "hidden_size": 1024}\n',
            b'{"model_type": "qwen3_5"}\n',
            b'{"model_type": "mistral3"}\n',
        ):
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
            self.assertEqual(adapter.configuration, "own-f16")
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
        # The label models route to MLX, whose settings name the build.
        records = self.root / asirl.MLXC_BUILD_RECORDS
        records.mkdir(parents=True)
        (records / "20261114T140400Z.json").write_text(json.dumps({"mlx_c": {"tag": "v0.8.0"}, "mlx": {"tag": "v0.32.4"}}), encoding="utf-8")

    def tearDown(self):
        self._directory.cleanup()

    def test_the_child_protocol_from_load_to_exit(self):
        write_runner(self.root, FAKE_RUNNER)
        adapter = asirl.create(context(model_entry(), self.root))
        self.assertEqual(adapter.load(), 0.25)
        self.assertGreater(adapter.process_id(), 0)

        info = adapter.info()
        self.assertEqual(info.version, "0.1.0+abcdef012345.dirty")
        self.assertEqual(info.settings["configuration"], "own-f16")
        self.assertEqual(info.settings["chip_class"], "m2")
        self.assertEqual((info.settings["backend"], info.settings["weights"]), ("own", "f16"))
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
        adapter = asirl.create(context(model_entry(), self.root, "own-f16"))
        with self.assertRaises(AdapterError) as caught:
            adapter.load()
        self.assertIn("exit code 3", str(caught.exception))

    def test_a_runner_without_the_chip_class_is_refused_naming_the_build_target(self):
        # A runner built before step 29 names no class; no runtime names m1.
        for replacement in ("", '"chip_class": "m1", '):
            write_runner(self.root, FAKE_RUNNER.replace('"chip_class": os.environ.get("FAKE_CHIP_CLASS", "m2"), ', replacement))
            adapter = asirl.create(context(model_entry(), self.root, "own-f16"))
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


class GenerationTest(FakeRootTest):
    def test_the_generation_protocol_from_load_to_exit(self):
        # Plan step 53: the kind alone as the flags, the cache directory
        # given, every request generated to max_tokens with its counts and
        # stop cause, the first piece streamed, the most likely tokens scored.
        write_runner(self.root, FAKE_RUNNER)
        for name, content, configuration, backend in (
            ("ministral-3:14b", MINISTRAL_CONTENT, "llamacpp-q8_0", "llamacpp"),
            ("qwen3.5:9b", QWEN35_CONTENT, "mlx-nvfp4mo_mxfp8", "mlx"),
        ):
            entry = generative_model_entry(name)
            write_model(self.root, entry, content)
            adapter = asirl.create(context(entry, self.root))
            self.assertEqual(adapter.configuration, configuration)
            adapter.load()
            try:
                info = adapter.info()
                flags = info.settings["flags"]
                self.assertEqual(flags["--kind"], "generate")
                self.assertNotIn("--limit", flags)
                self.assertEqual(flags["--cache-dir"], str(self.root / "build" / "asirl-cache"))
                self.assertEqual((info.settings["backend"], info.settings["weights"]), (backend, configuration.split("-", 1)[1]))
                versions = ("mlx_c_version", "mlx_version") if backend == "mlx" else ("llama_cpp_version", "llama_cpp_commit")
                self.assertTrue(all(key in info.settings for key in versions), info.settings)
                self.assertIn(info.details["cache"]["state"], ("built", "hit"))
                requests = generate_set().requests
                run = adapter.run(requests)
                self.assertEqual(run.seconds, 2.5)
                for request, outcome in zip(requests, run.outcomes):
                    self.assertEqual((outcome.request_id, outcome.generated_tokens, outcome.stop_cause), (request.id, request.max_tokens, "limit"))
                    self.assertGreater(outcome.prompt_tokens, 0)
                self.assertEqual(len(adapter.first_piece_times(requests)), len(requests))
                self.assertEqual(adapter.most_likely_tokens([[5, 6, 7], [1]]), [[6, 7, 0], [0]])
                with self.assertRaises(NotImplementedError):
                    adapter.single_text_times(requests)
                with self.assertRaises(NotImplementedError):
                    adapter.results(requests)
            finally:
                adapter.unload()
        # A runner reporting no cache for a generative configuration is refused.
        write_runner(self.root, FAKE_RUNNER.replace('if "--cache-dir" in flags:', 'if False:'))
        adapter = asirl.create(context(generative_model_entry(), self.root))
        adapter.load()
        try:
            with self.assertRaises(AdapterError) as refused:
                adapter.info()
            self.assertIn("cache state", str(refused.exception))
        finally:
            adapter.unload()


if __name__ == "__main__":
    unittest.main()
