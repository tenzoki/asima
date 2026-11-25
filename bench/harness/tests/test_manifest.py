"""The manifest check on a manifest that passes and on single departures from it."""

from __future__ import annotations

import contextlib
import copy
import io
import tempfile
import tomllib
import unittest
from unittest import mock
from pathlib import Path

from bench.harness import manifest
from bench.harness.tests import routing_fixture
from bench.harness.tests.fakes import VALID_MANIFEST

EMBEDDER, LABELS, GENERATIVE = 0, 1, 2


class ValidManifestTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "models.toml"
        self.path.write_text(VALID_MANIFEST, encoding="utf-8")

    def test_it_loads(self):
        loaded = manifest.load(self.path)
        self.assertEqual([model["name"] for model in loaded.models], ["tiny-embedder", "tiny-labels", "tiny:1b"])
        self.assertEqual(loaded.roots, {"ax_models": "/somewhere/else/models"})
        self.assertEqual(len(loaded.sources["documents"]), 2)

    def test_a_model_is_found_by_name_and_by_directory(self):
        loaded = manifest.load(self.path)
        self.assertIs(loaded.model("tiny:1b"), loaded.model("tiny-1b"))
        with self.assertRaises(manifest.ManifestError):
            loaded.model("tiny")

    def test_the_part_follows_from_the_kind(self):
        loaded = manifest.load(self.path)
        self.assertEqual(
            [manifest.part_of(model) for model in loaded.models],
            [manifest.PART_ENCODERS, manifest.PART_ENCODERS, manifest.PART_GENERATION],
        )

    def test_where_each_file_lies(self):
        loaded = manifest.load(self.path)
        embedder, labels = loaded.model("tiny-embedder"), loaded.model("tiny-labels")
        entries = {entry.role + ":" + entry.path: entry for entry in manifest.file_entries(embedder)}
        self.assertEqual(
            sorted(entries),
            [
                "model:model.safetensors",
                "model:tokenizer.json",
                "ort.model_file:tiny.onnx",
                "ort.tokenizer_file:tokenizer.json",
            ],
        )
        # A file of `files` lies under the model's directory.
        self.assertEqual(
            loaded.location(entries["model:model.safetensors"]), Path("models/tiny-embedder/model.safetensors")
        )
        self.assertEqual(
            loaded.location(entries["model:tokenizer.json"], models_root="/elsewhere"),
            Path("/elsewhere/tiny-embedder/tokenizer.json"),
        )
        # A comparison file read in place lies under its root, never under models/.
        in_place = entries["ort.model_file:tiny.onnx"]
        self.assertTrue(in_place.in_place)
        self.assertEqual(loaded.location(in_place), Path("/somewhere/else/models/tiny.onnx"))
        # A fetched comparison file lies in ort/, apart from the model's own tokenizer.json.
        fetched = entries["ort.tokenizer_file:tokenizer.json"]
        self.assertFalse(fetched.in_place)
        self.assertEqual(loaded.location(fetched), Path("models/tiny-embedder/ort/tokenizer.json"))
        self.assertEqual((fetched.repository, fetched.revision), ("owner/other", "89abcdef0123456789abcdef0123456789abcdef"))
        self.assertIsNone(fetched.size)
        # A file with its own repository is fetched from there and lies with the model's files.
        tokenizer = manifest.tokenizer_entry(labels)
        self.assertEqual((tokenizer.repository, tokenizer.revision), ("owner/base-model", "2123456789abcdef0123456789abcdef01234567"))
        self.assertEqual(loaded.location(tokenizer), Path("models/tiny-labels/tokenizer.json"))
        # A file without its own repository takes the model's.
        weights = manifest.file_entries(labels)[0]
        self.assertEqual((weights.repository, weights.revision), ("owner/tiny-labels", "1123456789abcdef0123456789abcdef01234567"))
        self.assertEqual((weights.sha256, weights.git_oid, weights.size), ("ee" * 32, None, 2000))
        # A model without a comparison file names its files only.
        self.assertEqual([entry.role for entry in manifest.file_entries(loaded.model("tiny:1b"))], ["model", "model"])

    def run_check(self) -> tuple[int, str, str]:
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = manifest.main(["--check", str(self.path)])
        return code, output.getvalue(), errors.getvalue()

    def test_the_command_line_accepts_it(self):
        code, output, errors = self.run_check()
        self.assertEqual((code, errors), (0, ""))
        self.assertIn("ok, 3 models, 2 source documents", output)

    def test_the_command_line_names_every_problem(self):
        text = VALID_MANIFEST.replace('precision = "fp32"', 'precision = "int8"').replace(
            "token_limit = 32768", "token_limit = 0"
        )
        self.path.write_text(text, encoding="utf-8")
        code, _, errors = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("2 problem(s)", errors)
        self.assertIn('model "tiny-embedder": precision must be one of fp32, fp16, bf16', errors)
        self.assertIn('model "tiny:1b": token_limit must be an integer of at least 1', errors)

    def test_the_command_line_fails_on_a_missing_file_and_on_no_toml(self):
        self.path.write_text("schema = ", encoding="utf-8")
        code, _, errors = self.run_check()
        self.assertEqual(code, 1)
        self.assertIn("not a TOML file", errors)
        self.path.unlink()
        self.assertEqual(self.run_check()[0], 1)


class ProblemsTest(unittest.TestCase):
    def setUp(self):
        self.data = tomllib.loads(VALID_MANIFEST)

    def changed(self, change) -> list[str]:
        data = copy.deepcopy(self.data)
        change(data)
        return manifest.problems(data)

    def one(self, change) -> str:
        found = self.changed(change)
        self.assertEqual(len(found), 1, found)
        return found[0]

    def test_the_valid_manifest_has_no_problem(self):
        self.assertEqual(manifest.problems(self.data), [])

    def test_the_schema_number(self):
        self.assertEqual(self.one(lambda data: data.update(schema=2)), "schema must be 1")
        self.assertEqual(self.one(lambda data: data.pop("schema")), "schema must be 1")

    def test_an_unknown_key_is_refused_on_every_level(self):
        self.assertIn("the manifest carries unknown key(s) extra", self.one(lambda data: data.update(extra=1)))
        self.assertIn("unknown key(s) passage_prefx", self.one(lambda data: data["models"][LABELS].update(passage_prefx="")))
        self.assertIn("unknown key(s) url", self.one(lambda data: data["models"][EMBEDDER]["files"][0].update(url="x")))
        self.assertIn("unknown key(s) vocab", self.one(lambda data: data["models"][EMBEDDER]["tokenizer"].update(vocab="x")))
        self.assertIn("unknown key(s) use", self.one(lambda data: data["sources"]["documents"][0].update(use="x")))
        self.assertIn("unknown key(s) threads", self.one(lambda data: data["models"][EMBEDDER]["ort"].update(threads=1)))
        self.assertIn("unknown key(s) digest", self.one(lambda data: data["models"][GENERATIVE]["ollama"].update(digest="x")))

    def test_embedder_keys_stand_on_embedders_only(self):
        message = self.one(lambda data: data["models"][LABELS].update(pooling="cls"))
        self.assertEqual(message, 'model "tiny-labels": pooling stands on models of kind embed only')

    def test_an_embedder_needs_its_keys(self):
        for key in ("pooling", "dimension", "query_prefix", "passage_prefix"):
            with self.subTest(key=key):
                self.assertIn(key, self.one(lambda data: data["models"][EMBEDDER].pop(key)))

    def test_a_prefix_may_be_empty_but_not_absent(self):
        self.assertEqual(self.changed(lambda data: data["models"][EMBEDDER].update(query_prefix="")), [])

    def test_cut_dimensions_lie_below_the_dimension(self):
        self.assertIn("cut_dimensions", self.one(lambda data: data["models"][EMBEDDER].update(cut_dimensions=[384])))
        self.assertIn("cut_dimensions", self.one(lambda data: data["models"][EMBEDDER].update(cut_dimensions=[])))
        self.assertEqual(self.changed(lambda data: data["models"][EMBEDDER].pop("cut_dimensions")), [])

    def test_required_model_keys(self):
        for key in ("name", "dir", "kind", "repository", "revision", "precision", "architecture", "token_limit"):
            with self.subTest(key=key):
                found = self.changed(lambda data: data["models"][LABELS].pop(key))
                self.assertTrue(any(f"{key} must be" in problem for problem in found), found)

    def test_names_and_directories_are_unique(self):
        self.assertIn('the name "tiny:1b" stands on more than one model', self.changed(lambda data: data["models"][LABELS].update(name="tiny:1b")))
        self.assertEqual(self.one(lambda data: data["models"][LABELS].update(dir="tiny-1b")), 'the dir "tiny-1b" stands on more than one model')

    def test_the_directory_name_is_safe(self):
        for value in ("tiny:1b", "a/b", "", ".."):
            with self.subTest(value=value):
                self.assertIn("dir must be", self.one(lambda data: data["models"][LABELS].update(dir=value)))

    def test_the_revision_is_a_full_commit(self):
        self.assertIn("revision must be a commit of 40 hexadecimal digits", self.one(lambda data: data["models"][LABELS].update(revision="137da054")))

    def test_the_cap_is_not_above_the_limit(self):
        self.assertIn("token_cap is above token_limit", self.one(lambda data: data["models"][EMBEDDER].update(token_cap=513)))
        self.assertEqual(self.changed(lambda data: data["models"][EMBEDDER].pop("token_cap")), [])

    def test_a_file_needs_a_hash(self):
        self.assertIn("files[1] needs sha256 or git_oid", self.one(lambda data: data["models"][EMBEDDER]["files"][1].pop("git_oid")))
        self.assertIn("sha256 must be 64 lower-case hexadecimal digits", self.one(lambda data: data["models"][EMBEDDER]["files"][0].update(sha256="AA" * 32)))
        both = lambda data: data["models"][EMBEDDER]["files"][1].update(sha256="12" * 32)
        self.assertEqual(self.changed(both), [])

    def test_a_file_needs_size_and_a_relative_path(self):
        self.assertIn("size must be", self.one(lambda data: data["models"][EMBEDDER]["files"][0].pop("size")))
        for value in ("/abs/model.safetensors", "../model.safetensors", ""):
            with self.subTest(value=value):
                found = self.changed(lambda data: data["models"][LABELS]["files"][0].update(path=value))
                self.assertTrue(any("path must be a relative path" in problem for problem in found), found)

    def test_a_file_from_another_repository_names_repository_and_revision(self):
        message = self.one(lambda data: data["models"][LABELS]["files"][1].pop("revision"))
        self.assertIn("repository and revision stand together or not at all", message)

    def test_a_path_stands_once_among_the_files(self):
        self.assertIn("stands twice", self.one(lambda data: data["models"][GENERATIVE]["files"][0].update(path="tokenizer.json")))

    def test_the_tokenizer_file_is_one_of_the_files(self):
        message = self.one(lambda data: data["models"][EMBEDDER]["tokenizer"].update(file="vocab.txt"))
        self.assertIn("tokenizer.file must be the path of one entry of files", message)
        self.assertIn("family must be one of", self.one(lambda data: data["models"][EMBEDDER]["tokenizer"].update(family="sentencepiece")))

    def test_a_comparison_file_is_named_in_exactly_one_way(self):
        ort = lambda data: data["models"][EMBEDDER]["ort"]
        self.assertIn("root 'elsewhere' is not a name of [roots]", self.one(lambda data: ort(data)["model_file"].update(root="elsewhere")))
        self.assertIn("either by root or by repository and revision", self.one(lambda data: ort(data)["model_file"].update(repository="owner/x")))
        self.assertIn("either by root or by repository and revision", self.one(lambda data: ort(data)["model_file"].pop("root")))
        self.assertIn("revision must be", self.one(lambda data: ort(data)["tokenizer_file"].pop("revision")))

    def test_a_comparison_model_file_needs_size_and_hash(self):
        ort = lambda data: data["models"][EMBEDDER]["ort"]
        self.assertIn("ort.model_file: size must be", self.one(lambda data: ort(data)["model_file"].pop("size")))
        self.assertIn("ort.model_file: sha256 must be", self.one(lambda data: ort(data)["model_file"].pop("sha256")))
        self.assertIn("ort.tokenizer_file: sha256 must be", self.one(lambda data: ort(data)["tokenizer_file"].pop("sha256")))
        self.assertIn("ort.tokenizer_file must be a table", self.one(lambda data: ort(data).pop("tokenizer_file")))

    def test_the_ollama_table(self):
        ollama = lambda data: data["models"][GENERATIVE]["ollama"]
        self.assertIn("id must be 12 hexadecimal digits", self.one(lambda data: ollama(data).update(id="129e04c0")))
        self.assertIn("runner must be", self.one(lambda data: ollama(data).pop("runner")))
        self.assertIn("variant_digest must be sha256:", self.one(lambda data: ollama(data).update(variant_digest="129e04c05b56")))
        self.assertIn("stand together or not at all", self.one(lambda data: ollama(data).pop("model_blob_size")))

        def without_the_optional_keys(data):
            for key in ("variant_digest", "model_blob_digest", "model_blob_size"):
                ollama(data).pop(key)

        self.assertEqual(self.changed(without_the_optional_keys), [])

    def test_the_sources_table(self):
        sources = lambda data: data["sources"]
        self.assertIn("{language} and {celex}", self.one(lambda data: sources(data).update(url_pattern="https://example.invalid/{celex}")))
        self.assertIn("placeholder other than", self.one(lambda data: sources(data).update(url_pattern="{language}{celex}{number}")))
        self.assertIn("languages must be", self.one(lambda data: sources(data)["documents"][0].update(languages=["en", "de"])))
        self.assertIn('the source key "D1" stands on more than one document', self.one(lambda data: sources(data)["documents"][1].update(key="D1")))
        self.assertIn("celex must be", self.one(lambda data: sources(data)["documents"][0].pop("celex")))
        self.assertIn("sources must be a table", self.one(lambda data: data.pop("sources")))

    def test_roots_are_absolute_paths(self):
        self.assertIn("roots.ax_models must be an absolute path", self.changed(lambda data: data["roots"].update(ax_models="models"))[0])

    def test_a_manifest_needs_models(self):
        self.assertEqual(self.one(lambda data: data.update(models=[])), "models must be a non-empty array of tables")

    def test_a_model_without_routing_entries_is_admitted(self):
        # VALID_MANIFEST carries none.
        self.assertTrue(all("routing" not in model for model in self.data["models"]))
        self.assertEqual(manifest.problems(self.data), [])


PINS = {"mlx-c": ("0.8.0", "a" * 40), "llama.cpp": ("0.9.0", "b" * 40)}


class RoutingEntryTest(unittest.TestCase):
    """The routing entries of the module header, "Routing entries", over the
    fixture of `routing_fixture.py`."""

    def setUp(self):
        self.data = tomllib.loads(routing_fixture.manifest_text(PINS))

    def changed(self, change) -> list[str]:
        data = copy.deepcopy(self.data)
        change(data)
        return manifest.problems(data, PINS)

    def one(self, change) -> str:
        found = self.changed(change)
        self.assertEqual(len(found), 1, found)
        return found[0]

    @staticmethod
    def entry(data, name, chip_class):
        return next(model for model in data["models"] if model["name"] == name)["routing"][chip_class]

    @staticmethod
    def model(data, name):
        return next(model for model in data["models"] if model["name"] == name)

    def test_the_fixture_has_no_problem(self):
        self.assertEqual(manifest.problems(self.data, PINS), [])

    def test_a_mismatched_machine_is_refused(self):
        message = self.one(lambda data: self.entry(data, "tiny-bert", "m2").update(machine="apple-m3-max-128gb"))
        self.assertEqual(
            message,
            'model "tiny-bert": routing.m2: machine must be apple-m2-max-64gb, the machine that measures chip class m2, '
            "not 'apple-m3-max-128gb'",
        )
        self.assertIn("machine must be apple-m3-max-128gb", self.one(lambda data: self.entry(data, "tiny-gte", "m3").pop("machine")))

    def test_a_model_with_one_class_entry_missing_is_refused(self):
        message = self.one(lambda data: self.model(data, "tiny-gte")["routing"].pop("m3"))
        self.assertIn('model "tiny-gte": routing lacks the entry of chip class m3', message)
        self.assertIn("unknown key(s) m4", self.one(lambda data: self.model(data, "tiny-gte")["routing"].update(m4={})))

    def test_an_unknown_backend_and_weights_it_does_not_offer_are_refused(self):
        found = self.changed(lambda data: self.entry(data, "tiny-bert", "m2").update(backend="onnx"))
        self.assertIn('model "tiny-bert": routing.m2: backend must be one of own, mlx, llamacpp', found)
        message = self.one(lambda data: self.entry(data, "tiny-bert", "m2").update(weights="q4_0"))
        self.assertIn("weights must be one the backend own offers for model_type bert: f16", message)

    def test_an_entry_on_a_kind_or_a_family_the_backend_cannot_answer_is_refused(self):
        def labels_on_llamacpp(data):
            self.entry(data, "tiny-sat", "m2").update(backend="llamacpp", versions={"project": "llama.cpp", "version": "0.9.0", "commit": "b" * 40})

        found = self.changed(labels_on_llamacpp)
        self.assertIn('model "tiny-sat": routing.m2: the backend llamacpp cannot answer a model of kind label_tokens; it answers embed, generate', found)
        self.assertIn(
            'model "tiny-sat": routing.m2: the backend llamacpp has no model code for model_type xlm-token; it has for qwen3, mistral3',
            found,
        )
        message = self.one(lambda data: self.entry(data, "tiny-gte", "m2").update(backend="mlx", versions={"project": "mlx-c", "version": "0.8.0", "commit": "a" * 40}))
        self.assertIn("the backend mlx has no model code for model_type gte", message)

    def test_the_family_key_is_model_type_where_it_stands(self):
        self.assertEqual(manifest.family_of(self.model(self.data, "tiny-sat")), "xlm-token")
        self.assertEqual(manifest.family_of(self.model(self.data, "tiny-bert")), "bert")

    def test_versions_are_the_pins_of_the_foreign_libraries(self):
        message = self.one(lambda data: self.entry(data, "tiny-xlmr", "m2")["versions"].update(version="0.7.0"))
        self.assertIn("versions name mlx-c 0.7.0 at " + "a" * 40 + ", runtime/foreign-libraries.json pins 0.8.0 at " + "a" * 40, message)
        message = self.one(lambda data: self.entry(data, "tiny-xlmr", "m2")["versions"].update(project="llama.cpp"))
        self.assertIn("versions.project must be mlx-c", message)
        self.assertIn("versions must be a table", self.one(lambda data: self.entry(data, "tiny-qwen3", "m2").pop("versions")))
        message = self.one(lambda data: self.entry(data, "tiny-bert", "m2").update(versions={"project": "mlx-c"}))
        self.assertIn("versions stands on an entry of a foreign backend only", message)

    def test_the_apple9_keys_stand_on_an_m3_entry_of_the_own_backend_only(self):
        apple9 = {"apple9_kernels": ["linear"], "variant_sessions": {"linear": ""}}
        message = self.one(lambda data: self.entry(data, "tiny-bert", "m2").update(apple9))
        self.assertIn("apple9_kernels and variant_sessions stand on an m3 entry whose backend is own", message)
        message = self.one(lambda data: self.entry(data, "tiny-sat", "m3").update(apple9))
        self.assertIn("stand on an m3 entry whose backend is own", message)
        message = self.one(lambda data: self.entry(data, "tiny-bert", "m3")["variant_sessions"].update(softmax=""))
        self.assertIn("variant_sessions must name the step-11 session of each kernel of apple9_kernels", message)
        self.assertIn("apple9_kernels must be a list", self.one(lambda data: self.entry(data, "tiny-bert", "m3").update(apple9_kernels=["Linear"])))

    def test_a_session_is_an_id_or_empty(self):
        self.assertIn("session must be a session id", self.one(lambda data: self.entry(data, "tiny-bert", "m2").update(session="yesterday")))
        self.assertEqual(self.changed(lambda data: self.entry(data, "tiny-bert", "m2").update(session="")), [])

    def test_a_routed_model_names_the_sha256_of_its_config(self):
        def git_oid_only(data):
            for table in self.model(data, "tiny-bert")["files"]:
                if table["path"] == "config.json":
                    table.pop("sha256")

        self.assertIn("a routed model names config.json among files with a sha256", self.one(git_oid_only))
        self.assertEqual(manifest.config_sha256(self.model(self.data, "tiny-bert")), routing_fixture.CONFIG_SHA256["tiny-bert"])

    def test_an_unknown_key_of_an_entry_is_refused(self):
        self.assertIn("unknown key(s) speed", self.one(lambda data: self.entry(data, "tiny-bert", "m2").update(speed=1)))

    # The pending list (module header, "The two lists of a backend").

    def routed_generative(self, family: str, backend: str, weights: str):
        """A change that routes the fixture's generative model, as `family`,
        to `backend` with `weights` on both classes."""

        def change(data):
            generative = self.model(data, "tiny-1b")
            generative["architecture"] = family
            generative["files"].append({"path": "config.json", "size": 600, "sha256": "a6" * 32})
            project = manifest.FOREIGN_PROJECTS.get(backend)
            generative["routing"] = {}
            for chip_class in manifest.ROUTING_CLASSES:
                entry = {"backend": backend, "weights": weights, "machine": manifest.CLASS_MACHINES[chip_class], "session": ""}
                if project is not None:
                    version, commit = PINS[project]
                    entry["versions"] = {"project": project, "version": version, "commit": commit}
                generative["routing"][chip_class] = entry

        return change

    def test_the_pending_list_is_empty_once_layer_step_22_lifted_its_last_entry(self):
        # Step 39 filed three entries; layer step 21 moved the two of mlx into
        # the loadable list, and L22 the last, Ministral on llama.cpp.
        self.assertEqual(dict(manifest.BACKEND_PENDING), {})
        self.assertEqual(
            dict(manifest.model_code("llamacpp", "mistral3")),
            {"model_types": ("mistral3",), "kinds": ("generate",), "weights": ("q8_0", "q5_k_m")},
        )

    def test_an_entry_a_pending_list_names_passes_and_its_other_weights_are_refused(self):
        # The list is empty after L22; an entry filed later is admitted ahead
        # of its model code as one kind with its weights only.
        pending = {"llamacpp": {"qwen3_5": {"kind": "generate", "weights": ("q4_k_m",), "lifted_by": "L99"}}}
        with mock.patch.object(manifest, "BACKEND_PENDING", pending):
            self.assertEqual(self.changed(self.routed_generative("qwen3_5", "llamacpp", "q4_k_m")), [])
            found = self.changed(self.routed_generative("qwen3_5", "llamacpp", "q8_0"))
            self.assertIn(
                'model "tiny-1b": routing.m2: the backend llamacpp admits model_type qwen3_5 ahead of its model code '
                "(until plan step L99) as kind generate with weights q4_k_m only, not kind generate with weights 'q8_0'; "
                "its model code serves model_type qwen3, mistral3 with weights f16, q8_0, q5_k_m",
                found,
            )
            found = self.changed(self.routed_generative("gte", "llamacpp", "f16"))
            self.assertTrue(any("ahead of its model code it admits model_type qwen3_5" in problem for problem in found), found)

    def test_the_pending_list_is_disjoint_from_the_loadable_list(self):
        for backend, families in manifest.BACKEND_PENDING.items():
            for family in families:
                self.assertNotIn(family, manifest.BACKEND_CAPABILITIES[backend]["model_types"], f"{backend}: {family}")

    def test_a_family_stands_in_one_group_of_a_backend_and_the_capability_list_is_their_union(self):
        for backend, groups in manifest.BACKEND_MODEL_CODE.items():
            families = [family for group in groups for family in group["model_types"]]
            self.assertEqual(len(families), len(set(families)), backend)
            for key in ("model_types", "kinds", "weights"):
                union = {value for group in groups for value in group[key]}
                self.assertEqual(set(manifest.BACKEND_CAPABILITIES[backend][key]), union, f"{backend}: {key}")
        self.assertEqual(
            dict(manifest.BACKEND_CAPABILITIES["mlx"]),
            {
                "model_types": ("bert", "xlm-roberta", "xlm-token", "qwen3_5", "mistral3"),
                "kinds": ("embed", "label_tokens", "label_pairs", "generate"),
                "weights": ("f16", "nvfp4mo_mxfp8", "q8_g64"),
            },
        )

    def test_a_generative_entry_the_loadable_or_the_pending_list_names_passes(self):
        self.assertEqual(self.changed(self.routed_generative("qwen3_5", "mlx", "nvfp4mo_mxfp8")), [])
        self.assertEqual(self.changed(self.routed_generative("mistral3", "mlx", "q8_g64")), [])
        self.assertEqual(self.changed(self.routed_generative("mistral3", "llamacpp", "q8_0")), [])
        self.assertEqual(self.changed(self.routed_generative("mistral3", "llamacpp", "q5_k_m")), [])

    def test_weights_a_family_is_not_offered_in_are_refused(self):
        found = self.changed(self.routed_generative("qwen3_5", "mlx", "f16"))
        self.assertEqual(
            found,
            [
                f'model "tiny-1b": routing.{chip_class}: weights must be one the backend mlx offers for model_type qwen3_5: nvfp4mo_mxfp8'
                for chip_class in manifest.ROUTING_CLASSES
            ],
        )
        # A weights name is admitted for its own family alone.
        def bert_on_mlx(data):
            mlx = {"project": "mlx-c", "version": PINS["mlx-c"][0], "commit": PINS["mlx-c"][1]}
            self.entry(data, "tiny-bert", "m2").update(backend="mlx", weights="nvfp4mo_mxfp8", versions=mlx)

        self.assertEqual(
            self.one(bert_on_mlx),
            'model "tiny-bert": routing.m2: weights must be one the backend mlx offers for model_type bert: f16',
        )
        found = self.changed(self.routed_generative("mistral3", "mlx", "nvfp4mo_mxfp8"))
        self.assertTrue(found and all("offers for model_type mistral3: q8_g64" in problem for problem in found), found)
        # The llama.cpp path's weights of the family, likewise for it alone.
        found = self.changed(self.routed_generative("mistral3", "llamacpp", "q8_g64"))
        self.assertEqual(
            found,
            [
                f'model "tiny-1b": routing.{chip_class}: weights must be one the backend llamacpp offers for model_type mistral3: q8_0, q5_k_m'
                for chip_class in manifest.ROUTING_CLASSES
            ],
        )

    def test_a_kind_a_family_does_not_answer_is_refused(self):
        def embedder_qwen3_5(data):
            change = self.routed_generative("qwen3_5", "mlx", "nvfp4mo_mxfp8")
            change(data)
            self.model(data, "tiny-1b")["kind"] = "embed"

        found = [problem for problem in self.changed(embedder_qwen3_5) if "routing." in problem]
        self.assertIn(
            'model "tiny-1b": routing.m2: the backend mlx cannot answer model_type qwen3_5 as kind embed; it answers it as generate',
            found,
        )

    def test_a_family_the_backend_admits_under_neither_list_is_refused(self):
        found = self.changed(self.routed_generative("qwen3_5", "llamacpp", "q8_g64"))
        self.assertIn('model "tiny-1b": routing.m2: weights must be one the backend llamacpp offers: f16, q8_0, q5_k_m', found)
        self.assertIn(
            'model "tiny-1b": routing.m2: the backend llamacpp has no model code for model_type qwen3_5; it has for qwen3, mistral3',
            found,
        )
        found = self.changed(self.routed_generative("qwen3_5", "own", "nvfp4mo_mxfp8"))
        self.assertIn('model "tiny-1b": routing.m2: the backend own has no model code for model_type qwen3_5; it has for bert, xlm-roberta, xlm-token, gte', found)


if __name__ == "__main__":
    unittest.main()
