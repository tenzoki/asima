"""The reference runners without a model: the offline setting, the
completeness record, the choice of texts, the tokenizer record on a tokenizer
the test builds, the tokenizer handover to wtpsplit on a stand-in, the
request-lengths record and the hidden-states layout."""

from __future__ import annotations

import json
import os
import struct
import tempfile
import types
import unittest
from pathlib import Path

from bench.harness import checksets, manifest as manifests, raw
from bench.harness.requests import parse_request_bytes
from bench.tools import reference
from bench.tools.reference import encoders, tokenizers

MANIFEST = Path("bench/models.toml")


class OfflineTest(unittest.TestCase):
    def test_importing_the_package_switches_the_network_off_inside_the_tree(self):
        self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
        self.assertEqual(os.environ["TRANSFORMERS_OFFLINE"], "1")
        home = Path(os.environ["HF_HOME"])
        self.assertEqual(home, reference.HF_HOME)
        self.assertEqual(home.parts[-3:], ("bench", "vendor", "hf-home"))
        self.assertTrue(home.is_relative_to(reference.REPOSITORY_ROOT))


class RecordTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        (self.directory / "a.json").write_text("a\n", encoding="utf-8")
        (self.directory / "b.bin").write_bytes(b"\x00\x01")

    def write(self, *names: str) -> reference.Record:
        record = reference.Record(model="m", runner="encoders", producer={"x": 1})
        for name in names:
            record.add_file(self.directory, name)
        record.timings["total_seconds"] = 1.23456
        reference.write_record(self.directory, record)
        return record

    def test_a_record_names_its_files_with_size_and_hash(self):
        self.write("a.json", "b.bin")
        data = json.loads(reference.record_path(self.directory, "encoders").read_text(encoding="utf-8"))
        self.assertEqual(data["files"]["a.json"]["size"], 2)
        self.assertEqual(data["files"]["b.bin"]["sha256"], reference.sha256_of(self.directory / "b.bin"))
        self.assertEqual(data["timings"], {"total_seconds": 1.235})
        self.assertEqual(data["runner"], "encoders")
        self.assertEqual(reference.record_path(self.directory, "encoders").name, "encoders-record.json")

    def test_completeness(self):
        self.assertFalse(reference.is_complete(self.directory, "encoders", ["a.json"]))
        self.write("a.json", "b.bin")
        self.assertTrue(reference.is_complete(self.directory, "encoders", ["a.json", "b.bin"]))
        self.assertFalse(reference.is_complete(self.directory, "encoders", ["a.json", "c.json"]))
        self.assertFalse(reference.is_complete(self.directory, "tokenizers", ["a.json"]))
        (self.directory / "b.bin").write_bytes(b"\x00\x02")
        self.assertFalse(reference.is_complete(self.directory, "encoders", ["a.json", "b.bin"]))
        (self.directory / "b.bin").unlink()
        self.assertFalse(reference.is_complete(self.directory, "encoders", ["a.json"]))

    def test_entries_json_puts_one_entry_per_line(self):
        path = self.directory / "r.json"
        reference.write_entries_json(path, {"schema": 1, "texts": [{"id": "a", "ids": [1, 2]}, {"id": "b", "ids": []}]}, "texts")
        lines = path.read_text(encoding="utf-8").split("\n")
        self.assertEqual(lines[:3], ["{", '  "schema": 1,', '  "texts": ['])
        self.assertEqual(lines[3], '    {"id": "a", "ids": [1, 2]},')
        self.assertEqual(lines[4], '    {"id": "b", "ids": []}')
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["texts"][0]["ids"], [1, 2])
        with self.assertRaises(ValueError):
            reference.write_entries_json(path, {"texts": [], "schema": 1}, "texts")


class ManifestSelectionTest(unittest.TestCase):
    def test_models_are_selected_by_name_directory_or_part(self):
        manifest = reference.load_manifest(MANIFEST)
        self.assertEqual(len(reference.select_models(manifest, None, None)), 11)
        encoders_ = reference.select_models(manifest, None, manifests.PART_ENCODERS)
        self.assertEqual(len(encoders_), 9)
        self.assertEqual(len(reference.select_models(manifest, None, manifests.PART_GENERATION)), 2)
        self.assertEqual(reference.select_models(manifest, "qwen3.5-9b", None)[0]["name"], "qwen3.5:9b")
        self.assertEqual(reference.select_models(manifest, "bge-m3", None)[0]["dir"], "bge-m3")
        with self.assertRaises(reference.ReferenceError):
            reference.select_models(manifest, None, "decoders")

    def test_the_model_directory_and_the_file_check(self):
        manifest = reference.load_manifest(MANIFEST)
        sat = manifest.model("sat-3l-sm")
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(reference.model_directory(manifest, sat, root), Path(root) / "sat-3l-sm")
            with self.assertRaises(reference.ReferenceError) as caught:
                reference.check_model_files(manifest, sat, root)
            self.assertIn("model.safetensors", str(caught.exception))
            self.assertIn("make fetch-models", str(caught.exception))
            directory = Path(root) / "sat-3l-sm"
            directory.mkdir()
            for entry in sat["files"]:
                (directory / entry["path"]).write_bytes(b"\x00" * entry["size"])
            listed = reference.check_model_files(manifest, sat, root)
            self.assertEqual([entry["path"] for entry in listed], ["model.safetensors", "config.json", "tokenizer.json"])
            (directory / "config.json").write_bytes(b"\x00")
            with self.assertRaises(reference.ReferenceError) as caught:
                reference.check_model_files(manifest, sat, root)
            self.assertIn("1 bytes, the manifest states 965", str(caught.exception))

    def test_the_record_files_of_the_tokenizer_runner(self):
        manifest = reference.load_manifest(MANIFEST)
        self.assertEqual(tokenizers.expected_files(manifest.model("bge-m3")), ["tokenizer.json"])
        self.assertEqual(tokenizers.expected_files(manifest.model("ministral-3:14b")), ["tokenizer.json", "tekken-agreement.json"])


def small_tokenizer():
    """A WordPiece tokenizer with a lower-casing normaliser and the BERT
    template, built in memory."""
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2, "[SEP]": 3, "having": 4, "regard": 5, "##s": 6, "to": 7}
    tokenizer = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)]
    )
    return tokenizer


class TokenizerRecordTest(unittest.TestCase):
    def test_the_record_carries_text_normalised_string_ids_and_tokens(self):
        tokenizer = small_tokenizer()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(str(path))
            loaded = tokenizers.load_tokenizer(path)
            lines = [
                {"id": "k-001", "group": "script:Latin", "source": "s", "text": "Having Regards to"},
                {"id": "k-002", "group": "empty", "source": "s", "text": ""},
                {"id": "k-003", "group": "unassigned", "source": "s", "text": "zzz"},
            ]
            data = "".join(json.dumps(line) + "\n" for line in lines).encode("utf-8")
            check_set = checksets.parse_tokenizer_bytes(data, "texts.jsonl")
            record = tokenizers.tokenizer_record({"name": "small"}, loaded, path, check_set)
        self.assertEqual(record["model"], "small")
        self.assertEqual(record["check_set"]["sha256"], check_set.sha256)
        self.assertTrue(record["producer"]["special_tokens"])
        first, empty, unknown = record["texts"]
        self.assertEqual(first["text"], "Having Regards to")
        self.assertEqual(first["normalized"], "having regards to")
        self.assertEqual(first["ids"], [2, 4, 5, 6, 7, 3])
        self.assertEqual(first["tokens"], ["[CLS]", "having", "regard", "##s", "to", "[SEP]"])
        self.assertEqual(empty["ids"], [2, 3])
        self.assertEqual(unknown["ids"], [2, 1, 3])

    def test_a_file_without_a_normaliser_gives_the_text_itself(self):
        tokenizer = small_tokenizer()
        tokenizer.normalizer = None
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            tokenizer.save(str(path))
            loaded = tokenizers.load_tokenizer(path)
            check_set = checksets.parse_tokenizer_bytes(
                json.dumps({"id": "k-001", "group": "g", "source": "s", "text": "Having"}).encode() + b"\n", "t"
            )
            record = tokenizers.tokenizer_record({"name": "small"}, loaded, path, check_set)
        self.assertEqual(record["texts"][0]["normalized"], "Having")
        self.assertEqual(record["texts"][0]["tokens"], ["[CLS]", "[UNK]", "[SEP]"])

    def test_a_file_that_is_no_tokenizer_is_refused_by_path(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tokenizer.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(reference.ReferenceError) as caught:
                tokenizers.load_tokenizer(path)
            self.assertIn(str(path), str(caught.exception))


class FakeTokenizer:
    cls_token, sep_token, pad_token = "<s>", "</s>", "<pad>"
    cls_token_id, sep_token_id, pad_token_id = 0, 2, 1


class FakeSaT:
    """Stands in for wtpsplit.SaT: loads its tokenizer through the module's
    AutoTokenizer name, as the real class does."""

    module = None

    def __init__(self, path, tokenizer_name_or_path="facebookAI/xlm-roberta-base", from_pretrained_kwargs=None):
        self.asked = tokenizer_name_or_path
        self.kwargs = from_pretrained_kwargs
        self.tokenizer = FakeSaT.module.AutoTokenizer.from_pretrained(tokenizer_name_or_path)
        self.special_tokens = [self.tokenizer.cls_token, self.tokenizer.sep_token, self.tokenizer.pad_token]


class SatHandoverTest(unittest.TestCase):
    def test_the_tokenizer_is_handed_over_and_the_name_restored(self):
        original_loader = object()
        module = types.SimpleNamespace(AutoTokenizer=original_loader, SaT=FakeSaT)
        FakeSaT.module = module
        tokenizer = FakeTokenizer()
        torch = types.SimpleNamespace(float32="float32")
        sat = encoders._construct_sat(module, Path("models/sat-3l-sm"), tokenizer, torch)
        self.assertIs(sat.tokenizer, tokenizer)
        self.assertEqual(sat.special_tokens, ["<s>", "</s>", "<pad>"])
        self.assertEqual(sat.asked, "facebookAI/xlm-roberta-base")
        self.assertEqual(sat.kwargs, {"dtype": "float32"})
        self.assertIs(module.AutoTokenizer, original_loader)

    def test_a_tokenizer_without_special_tokens_is_refused(self):
        module = types.SimpleNamespace(AutoTokenizer=None, SaT=FakeSaT)
        FakeSaT.module = module
        tokenizer = FakeTokenizer()
        tokenizer.pad_token = None
        with self.assertRaises(reference.ReferenceError) as caught:
            encoders._construct_sat(module, Path("x"), tokenizer, types.SimpleNamespace(float32=None))
        self.assertIn("special tokens", str(caught.exception))
        self.assertIsNone(module.AutoTokenizer)


class CountingReference(encoders.Reference):
    """Counts words; stands in for a loaded model."""

    def __init__(self, kind: str, prefixes=None):
        self.kind = kind
        self.model = {"token_limit": 8, "query_prefix": "q ", "passage_prefix": "", **(prefixes or {})}

    def count(self, item):
        if isinstance(item.value, tuple):
            return len(item.value[0].split()) + len(item.value[1].split())
        prefix = self.model.get(f"{item.role}_prefix", "") if item.role else ""
        return len((prefix + item.value).split())


class ItemsAndChoiceTest(unittest.TestCase):
    def test_items_follow_the_check_set_in_order(self):
        lines = [
            {"id": "e-001", "kind": "embed", "role": "query", "texts": ["a", "b c"]},
            {"id": "e-002", "kind": "embed", "role": "passage", "texts": ["d e f"]},
        ]
        request_set = parse_request_bytes("".join(json.dumps(l) + "\n" for l in lines).encode(), "x")
        items = encoders.items_of(request_set)
        self.assertEqual([(i.request, i.index, i.value, i.role) for i in items], [
            ("e-001", 0, "a", "query"), ("e-001", 1, "b c", "query"), ("e-002", 0, "d e f", "passage"),
        ])
        self.assertEqual([(i.request, i.index) for i in items], raw.positions(request_set))
        pairs = parse_request_bytes(json.dumps({"id": "p-001", "kind": "label_pairs", "pairs": [["p", "h"], ["p", "i"]]}).encode() + b"\n", "x")
        self.assertEqual([i.value for i in encoders.items_of(pairs)], [("p", "h"), ("p", "i")])

    def test_the_three_hidden_state_texts(self):
        counts = [40, 4, 30, 33, 128, 129, 9000, 5]
        self.assertEqual(encoders.choose_hidden_items([None] * 8, counts, 8192), [1, 3, 4])
        # The shortest is never chosen twice; the nearest to a target is the earliest on a tie.
        self.assertEqual(encoders.choose_hidden_items([None] * 2, [32, 32], 8192), [0, 1])
        self.assertEqual(encoders.choose_hidden_items([None] * 1, [7], 8192), [0])


class RequestLengthsTest(unittest.TestCase):
    def test_lengths_are_counted_per_item_and_held_against_the_facts_file(self):
        lines = [
            {"id": "e-001", "kind": "embed", "role": "query", "texts": ["a b", "c"]},
            {"id": "e-002", "kind": "embed", "role": "passage", "texts": ["d e f"]},
        ]
        facts = {"requests": [{"id": "e-001", "tokens": 5}, {"id": "e-002", "tokens": 4}]}
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "model-a"
            directory.mkdir()
            (directory / "requests.jsonl").write_bytes("".join(json.dumps(l) + "\n" for l in lines).encode())
            (directory / "facts.json").write_text(json.dumps(facts), encoding="utf-8")
            record = encoders.request_lengths(CountingReference("embed"), Path(root), {"name": "model-a", "dir": "model-a"})
        self.assertEqual(record["counting_rule"], "the role's prefix and the text, special tokens included")
        self.assertEqual(record["requests_total"], 2)
        self.assertEqual(record["requests_agreeing_with_facts"], 1)
        self.assertEqual(record["total_tokens"], 8)
        self.assertEqual(record["requests"][0], {"id": "e-001", "tokens": 5, "facts_tokens": 5, "agree": True, "per_item": [3, 2]})
        self.assertEqual(record["requests"][1]["agree"], False)


class HiddenStatesLayoutTest(unittest.TestCase):
    def test_blocks_are_little_endian_float32_in_layer_order(self):
        import numpy

        layers = [numpy.array([[1.0, 2.0], [3.0, 4.0]], dtype=numpy.float64), numpy.array([[5.0, 6.0], [7.0, 8.0]], dtype=numpy.float32)]
        block = encoders.pack_block(layers)
        self.assertEqual(len(block), 2 * 2 * 2 * 4)
        self.assertEqual(struct.unpack("<8f", block), (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0))

    def test_the_header_names_offsets_and_shapes(self):
        lines = [{"id": "e-001", "kind": "embed", "role": "passage", "texts": ["a"]}]
        check_set = parse_request_bytes(json.dumps(lines[0]).encode() + b"\n", "closeness/m.jsonl")
        entries = [
            {"request": "e-001", "index": 0, "tokens": 2, "ids": [0, 2], "offset": 0, "shape": [1, 2, 2]},
            {"request": "e-001", "index": 0, "tokens": 1, "ids": [0], "offset": 16, "shape": [1, 1, 2]},
        ]
        with tempfile.TemporaryDirectory() as directory:
            encoders.write_hidden_states(Path(directory), {"name": "m"}, check_set, entries, [b"\x00" * 16, b"\x00" * 8])
            header = json.loads((Path(directory) / encoders.HIDDEN_HEADER).read_text(encoding="utf-8"))
            self.assertEqual((Path(directory) / encoders.HIDDEN_DATA).stat().st_size, 24)
        self.assertEqual(header["dtype"], "float32")
        self.assertEqual(header["byte_order"], "little")
        self.assertEqual(header["check_set"]["sha256"], check_set.sha256)
        self.assertEqual(header["texts"][1]["offset"], 16)
        self.assertEqual(len(header["data_sha256"]), 64)


class PoolingModeTest(unittest.TestCase):
    def test_the_publishers_pooling_must_be_single_and_match_the_manifest(self):
        model = {"name": "m", "pooling": "cls"}
        self.assertEqual(encoders._pooling_mode({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False}, model), "cls")
        with self.assertRaises(reference.ReferenceError):
            encoders._pooling_mode({"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": True}, model)
        with self.assertRaises(reference.ReferenceError):
            encoders._pooling_mode({"pooling_mode_mean_tokens": True}, model)
        with self.assertRaises(reference.ReferenceError):
            encoders._pooling_mode({"pooling_mode_cls_token": True, "pooling_mode_max_tokens": True}, model)
        self.assertEqual(encoders._pooling_mode({"pooling_mode_lasttoken": True}, {"name": "m", "pooling": "last_token"}), "last_token")


if __name__ == "__main__":
    unittest.main()
