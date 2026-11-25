"""The routing table generator over the fixture manifest and single departures
from it (layer plan `261115-1524-…`, step 12)."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import tomllib
import unittest
from pathlib import Path

from bench.harness import manifest, routing
from bench.harness.tests import routing_fixture

PINS = {"mlx-c": ("0.8.0", "a" * 40), "llama.cpp": ("0.9.0", "b" * 40)}


def checked(data) -> manifest.Manifest:
    found = manifest.problems(data, PINS)
    if found:
        raise manifest.ManifestError("fixture", found)
    return manifest.Manifest(path="fixture.toml", data=data)


def model(data, name):
    return next(entry for entry in data["models"] if entry["name"] == name)


class TableTest(unittest.TestCase):
    def setUp(self):
        self.data = tomllib.loads(routing_fixture.manifest_text(PINS))

    def generate(self, change=None):
        data = copy.deepcopy(self.data)
        if change is not None:
            change(data)
        return routing.table(checked(data))

    def test_one_table_per_chip_class_with_its_machine(self):
        table = self.generate()
        self.assertEqual(sorted(table["classes"]), ["m2", "m3"])
        self.assertEqual(table["classes"]["m2"]["machine"], "apple-m2-max-64gb")
        self.assertEqual(table["classes"]["m3"]["machine"], "apple-m3-max-128gb")
        self.assertEqual(table["schema"], 1)
        self.assertEqual(table["source"], "fixture.toml")

    def test_members_are_keyed_by_the_config_hash_and_carry_their_class_entry(self):
        table = self.generate()
        for chip_class in ("m2", "m3"):
            members = table["classes"][chip_class]["members"]
            self.assertEqual(sorted(members), sorted(routing_fixture.CONFIG_SHA256.values()), chip_class)
        bert = routing_fixture.CONFIG_SHA256["tiny-bert"]
        self.assertEqual(
            table["classes"]["m2"]["members"][bert],
            {"name": "tiny-bert", "model_type": "bert", "backend": "own", "weights": "f16", "apple9_kernels": []},
        )
        # The m3 entry carries the Apple9 kernels that ship for the model.
        self.assertEqual(table["classes"]["m3"]["members"][bert]["apple9_kernels"], ["linear"])
        # A model whose two entries name different backends keeps both.
        xlmr = routing_fixture.CONFIG_SHA256["tiny-xlmr"]
        self.assertEqual(
            (table["classes"]["m2"]["members"][xlmr]["backend"], table["classes"]["m3"]["members"][xlmr]["backend"]),
            ("mlx", "own"),
        )
        # The model without routing entries is no member.
        self.assertNotIn("tiny-1b", [member["name"] for member in table["classes"]["m2"]["members"].values()])

    def test_the_family_key_is_model_type_where_it_stands(self):
        sat = routing_fixture.CONFIG_SHA256["tiny-sat"]
        table = self.generate()
        self.assertEqual(table["classes"]["m2"]["members"][sat]["model_type"], "xlm-token")
        self.assertIn("xlm-token", table["classes"]["m2"]["families"])

    def test_the_family_order_is_the_members_backend_then_every_capable_one(self):
        families = self.generate()["classes"]
        self.assertEqual(families["m2"]["families"]["bert"], ["own", "mlx"])
        self.assertEqual(families["m2"]["families"]["xlm-roberta"], ["mlx", "own"])
        self.assertEqual(families["m3"]["families"]["xlm-roberta"], ["own", "mlx"])
        self.assertEqual(families["m2"]["families"]["gte"], ["own"])
        self.assertEqual(families["m2"]["families"]["qwen3"], ["llamacpp"])

    def test_the_capability_list_travels_in_the_table(self):
        capabilities = self.generate()["capabilities"]
        self.assertEqual(sorted(capabilities), sorted(manifest.BACKENDS))
        self.assertEqual(
            capabilities["llamacpp"],
            {"model_types": ["qwen3", "mistral3"], "kinds": ["embed", "generate"], "weights": ["f16", "q8_0", "q5_k_m"]},
        )
        self.assertEqual(capabilities["mlx"]["model_types"], ["bert", "xlm-roberta", "xlm-token", "qwen3_5", "mistral3"])
        self.assertEqual(capabilities["mlx"]["weights"], ["f16", "nvfp4mo_mxfp8", "q8_g64"])

    def test_the_pending_list_travels_in_the_table(self):
        pending = self.generate()["pending"]
        self.assertEqual(sorted(pending), sorted(manifest.BACKENDS))
        self.assertEqual(pending["own"], {})
        # Layer steps 21 and 22 moved every entry into the capability list.
        self.assertEqual(pending["mlx"], {})
        self.assertEqual(pending["llamacpp"], {})

    def test_a_pending_familys_order_names_its_backends(self):
        def generative(family, backends):
            def change(data):
                entry = model(data, "tiny-1b")
                entry["architecture"] = family
                entry["files"].append({"path": "config.json", "size": 600, "sha256": "a6" * 32})
                entry["routing"] = {}
                for chip_class, (backend, weights) in backends.items():
                    project = manifest.FOREIGN_PROJECTS[backend]
                    entry["routing"][chip_class] = {
                        "backend": backend,
                        "weights": weights,
                        "machine": manifest.CLASS_MACHINES[chip_class],
                        "session": "",
                        "versions": {"project": project, "version": PINS[project][0], "commit": PINS[project][1]},
                    }

            return change

        qwen = self.generate(generative("qwen3_5", {"m2": ("mlx", "nvfp4mo_mxfp8"), "m3": ("mlx", "nvfp4mo_mxfp8")}))
        self.assertEqual(qwen["classes"]["m2"]["families"]["qwen3_5"], ["mlx"])
        self.assertEqual(qwen["classes"]["m3"]["members"]["a6" * 32]["weights"], "nvfp4mo_mxfp8")
        mistral = self.generate(generative("mistral3", {"m2": ("llamacpp", "q8_0"), "m3": ("mlx", "q8_g64")}))
        self.assertEqual(mistral["classes"]["m2"]["families"]["mistral3"], ["llamacpp", "mlx"])
        self.assertEqual(mistral["classes"]["m3"]["families"]["mistral3"], ["mlx", "llamacpp"])

    def test_a_family_split_across_backends_is_refused_naming_the_members(self):
        def split(data):
            # A second bert member on the M3 class that routes to MLX.
            twin = copy.deepcopy(model(data, "tiny-bert"))
            twin["name"] = twin["dir"] = "tiny-bert-two"
            for table in twin["files"]:
                if table["path"] == "config.json":
                    table["sha256"] = "a9" * 32
            twin["routing"]["m3"] = {**model(data, "tiny-sat")["routing"]["m3"]}
            data["models"].append(twin)

        with self.assertRaises(routing.RoutingError) as caught:
            self.generate(split)
        (problem,) = caught.exception.problems
        self.assertIn("chip class m3: the family bert is split across backends", problem)
        self.assertIn("tiny-bert-two to mlx", problem)
        self.assertIn("tiny-bert to own", problem)

    def test_two_members_sharing_a_config_hash_are_refused(self):
        def same(data):
            for table in model(data, "tiny-gte")["files"]:
                if table["path"] == "config.json":
                    table["sha256"] = routing_fixture.CONFIG_SHA256["tiny-bert"]

        with self.assertRaises(routing.RoutingError) as caught:
            self.generate(same)
        self.assertIn("the members tiny-bert, tiny-gte share the config.json hash", caught.exception.problems[0])

    def test_the_text_is_one_per_table(self):
        table = self.generate()
        text = routing.render(table)
        self.assertTrue(text.endswith("}\n"))
        self.assertEqual(json.loads(text), table)
        self.assertEqual(routing.render(json.loads(text)), text)


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        self.data = tomllib.loads(routing_fixture.manifest_text(PINS))

    def problems(self, change=None):
        data = copy.deepcopy(self.data)
        if change is not None:
            change(data)
        return routing.release_problems(checked(data))

    def measured(self, data):
        """Every entry measured and the generative model routed: a manifest a release can name."""
        data["models"] = [entry for entry in data["models"] if "routing" in entry]
        for entry in data["models"]:
            for chip_class in ("m2", "m3"):
                entry["routing"][chip_class]["session"] = "20261120T090000Z"

    def test_a_measured_manifest_passes(self):
        self.assertEqual(self.problems(self.measured), [])

    def test_an_entry_without_a_session_is_refused(self):
        found = self.problems()
        self.assertIn('model "tiny-xlmr": routing.m3 names no session; it is measured on apple-m3-max-128gb before a release', found)

    def test_a_model_without_routing_entries_is_refused(self):
        self.assertIn('model "tiny-1b": no routing entry; a release names both class entries of every model of the set', self.problems())

    def test_an_apple9_variant_without_its_session_is_refused(self):
        def unmeasured(data):
            self.measured(data)
            model(data, "tiny-bert")["routing"]["m3"]["variant_sessions"]["linear"] = ""

        self.assertEqual(self.problems(unmeasured), ['model "tiny-bert": routing.m3: the Apple9 variant linear names no step-11 session'])

    def test_a_version_bump_fails_until_the_entries_name_the_new_pin(self):
        bumped = {**PINS, "mlx-c": ("0.9.0", "c" * 40)}
        data = copy.deepcopy(self.data)
        self.measured(data)
        found = manifest.problems(data, bumped)
        self.assertIn(
            'model "tiny-xlmr": routing.m2: versions name mlx-c 0.8.0 at ' + "a" * 40 + ", runtime/foreign-libraries.json pins 0.9.0 at " + "c" * 40,
            found,
        )


class CommandLineTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest = self.root / "fixture.toml"
        # The command line reads runtime/foreign-libraries.json, so the
        # fixture names the pins in force.
        self.manifest.write_text(routing_fixture.manifest_text(), encoding="utf-8")
        self.table = self.root / "routing.json"

    def run_main(self, *arguments) -> tuple[int, str, str]:
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = routing.main(["--manifest", str(self.manifest), *arguments])
        return code, output.getvalue(), errors.getvalue()

    def test_write_then_check_agree_and_a_changed_file_is_refused(self):
        self.assertEqual(self.run_main("--write", str(self.table))[0], 0)
        code, output, _ = self.run_main("--check", str(self.table))
        self.assertEqual(code, 0)
        self.assertIn("ok, the table of", output)
        self.table.write_text(self.table.read_text(encoding="utf-8").replace('"own"', '"mlx"', 1), encoding="utf-8")
        code, _, errors = self.run_main("--check", str(self.table))
        self.assertEqual(code, 1)
        self.assertIn("differs from the table", errors)

    def test_a_missing_table_is_refused_by_the_check(self):
        code, _, errors = self.run_main("--check", str(self.root / "absent.json"))
        self.assertEqual(code, 1)
        self.assertIn("make routing writes it", errors)

    def test_the_release_refuses_the_fixture_naming_each_entry(self):
        code, _, errors = self.run_main("--release")
        self.assertEqual(code, 1)
        self.assertIn("5 routing problem(s)", errors)

    def test_a_manifest_the_check_refuses_is_refused(self):
        self.manifest.write_text(
            routing_fixture.manifest_text().replace('machine = "apple-m3-max-128gb"', 'machine = "apple-m2-max-64gb"', 1),
            encoding="utf-8",
        )
        code, _, errors = self.run_main("--write", str(self.table))
        self.assertEqual(code, 1)
        self.assertIn("machine must be apple-m3-max-128gb", errors)
        self.assertFalse(self.table.exists())


class CommittedTableTest(unittest.TestCase):
    def test_the_committed_table_is_the_one_bench_models_toml_generates(self):
        """runtime/routing.json is what bench/models.toml generates (the
        Makefile's ROUTING_MANIFEST, layer step 13), and names it as its
        source; `make routing-check` holds the same byte for byte."""
        root = Path(__file__).resolve().parents[3]
        generated = routing.table(manifest.load(root / routing.DEFAULT_MANIFEST))
        committed = json.loads((root / "runtime" / "routing.json").read_text(encoding="utf-8"))
        self.assertEqual(committed.pop("source"), routing.DEFAULT_MANIFEST)
        generated.pop("source")
        self.assertEqual(committed, generated)


if __name__ == "__main__":
    unittest.main()
