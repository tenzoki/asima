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
from bench.tools.reference import chat, encoders, generation, tokenizers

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


def write_small_generative_model(directory: Path, template: str) -> dict:
    """A model directory with the files the chat and generation runners read
    without weights: tokenizer.json, tokenizer_config.json and the template."""
    from tokenizers import decoders

    tokenizer = small_tokenizer()
    tokenizer.post_processor = None
    tokenizer.decoder = decoders.WordPiece()
    tokenizer.add_special_tokens(["<s>", "</s>"])
    tokenizer.save(str(directory / "tokenizer.json"))
    (directory / "tokenizer_config.json").write_text(
        json.dumps({"bos_token": "<s>", "eos_token": {"content": "</s>"}, "tokenizer_class": "LlamaTokenizerFast"}),
        encoding="utf-8",
    )
    (directory / chat.TEMPLATE_FILE).write_text(template, encoding="utf-8")
    return {"name": "small-gen", "dir": "small-gen", "tokenizer": {"family": "bpe", "file": "tokenizer.json"}}


SMALL_TEMPLATE = (
    "{{ bos_token }}{% if messages[0]['role'] != 'system' %}[SYSTEM_PROMPT]default text[/SYSTEM_PROMPT]{% endif %}"
    "{% for m in messages %}{% if m['role'] == 'system' %}[SYSTEM_PROMPT]{{ m['content'] }}[/SYSTEM_PROMPT]"
    "{% elif m['role'] == 'user' %}[INST]{{ m['content'] }}[/INST]{% else %}{{ m['content'] }}{{ eos_token }}{% endif %}{% endfor %}"
    "{% if add_generation_prompt and enable_thinking is defined and enable_thinking %}<think>{% endif %}"
    "{% if messages[-1]['role'] == 'assistant' and add_generation_prompt %}{{ raise_exception('no prompt after an assistant turn') }}{% endif %}"
)


def conversations_bytes(*lines: dict) -> bytes:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")


class ChatTemplateTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.model = write_small_generative_model(self.directory, SMALL_TEMPLATE)
        self.chat = chat.ChatTemplate(self.model, self.directory)

    def test_the_tokenizer_comes_from_the_file_with_the_configs_special_tokens(self):
        self.assertEqual(self.chat.special_tokens, {"bos_token": "<s>", "eos_token": "</s>"})
        self.assertEqual(self.chat.tokenizer.bos_token_id, 8)
        self.assertEqual(self.chat.encode("<s>having to"), [8, 4, 7])

    def test_rendering_uses_the_file_and_the_template_variables(self):
        rendered = self.chat.render([{"role": "user", "content": "hi"}], {}, True)
        self.assertEqual(rendered, "<s>[SYSTEM_PROMPT]default text[/SYSTEM_PROMPT][INST]hi[/INST]")
        rendered = self.chat.render([{"role": "system", "content": "s"}, {"role": "user", "content": "hi"}], {"enable_thinking": True}, True)
        self.assertEqual(rendered, "<s>[SYSTEM_PROMPT]s[/SYSTEM_PROMPT][INST]hi[/INST]<think>")
        rendered = self.chat.render([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a"}], {}, False)
        self.assertEqual(rendered, "<s>[SYSTEM_PROMPT]default text[/SYSTEM_PROMPT][INST]hi[/INST]a</s>")

    def test_the_default_system_message_is_read_from_a_rendering(self):
        default = self.chat.default_system_message()
        self.assertEqual(default["text"], "default text")
        self.assertEqual(default["markers"], ["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"])
        self.assertEqual(len(default["sha256"]), 64)
        (self.directory / chat.TEMPLATE_FILE).write_text("{% for m in messages %}{{ m['content'] }}{% endfor %}", encoding="utf-8")
        self.assertIsNone(chat.ChatTemplate(self.model, self.directory).default_system_message())

    def test_the_templates_comparison_reads_the_config_and_auto_tokenizer(self):
        comparison = self.chat.templates_comparison()
        self.assertEqual(comparison["file"]["path"], str(self.directory / chat.TEMPLATE_FILE))
        self.assertEqual(comparison["tokenizer_config"], {"present": False, "identical_to_file": None})
        self.assertIn("auto_tokenizer", comparison)
        config = json.loads((self.directory / chat.TOKENIZER_CONFIG_FILE).read_text(encoding="utf-8"))
        config["chat_template"] = SMALL_TEMPLATE + " "
        (self.directory / chat.TOKENIZER_CONFIG_FILE).write_text(json.dumps(config), encoding="utf-8")
        comparison = chat.ChatTemplate(self.model, self.directory).templates_comparison()
        self.assertEqual(comparison["tokenizer_config"], {"present": True, "identical_to_file": False})

    def test_a_template_error_is_the_conversations_result(self):
        check_set = checksets.parse_chat_bytes(conversations_bytes(
            {"id": "c-001", "messages": [{"role": "user", "content": "hi"}], "template_vars": {}, "add_generation_prompt": True, "note": "n"},
            {"id": "c-002", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "reasoning_content": "r", "content": "a"}], "template_vars": {}, "add_generation_prompt": True, "note": "n"},
        ), "conversations.jsonl")
        entries = chat.render_conversations(self.chat, check_set)
        self.assertEqual(entries[0]["rendered"], "<s>[SYSTEM_PROMPT]default text[/SYSTEM_PROMPT][INST]hi[/INST]")
        self.assertIsNone(entries[0]["error"])
        self.assertIsNone(entries[1]["rendered"])
        self.assertIn("no prompt after an assistant turn", entries[1]["error"])
        self.assertEqual(entries[1]["messages"][1], {"role": "assistant", "reasoning_content": "r", "content": "a"})
        record = chat.chat_record(self.chat, check_set, entries)
        self.assertEqual(list(record)[-1], "conversations")
        self.assertEqual(record["default_system_message"]["conversations_carrying_it"], ["c-001"])
        self.assertFalse(record["system_prompt_file"]["present"])
        self.assertIsNone(record["system_prompt_file"]["agrees_with_template_default"])

    def test_the_system_prompt_file_is_compared_when_present(self):
        default = {"text": "default text"}
        absent = chat.system_prompt_comparison(self.directory, default)
        self.assertFalse(absent["present"])
        self.assertIn("not listed in the manifest", absent["note"])
        self.assertIn("nothing to compare", chat.system_prompt_comparison(self.directory, None)["note"])
        (self.directory / chat.SYSTEM_PROMPT_FILE).write_text("default text\n", encoding="utf-8")
        present = chat.system_prompt_comparison(self.directory, default)
        self.assertTrue(present["present"])
        self.assertFalse(present["agrees_with_template_default"])
        self.assertTrue(present["agrees_after_stripping_whitespace"])

    def test_a_special_token_is_a_string_or_an_object_with_content(self):
        self.assertEqual(chat._token_string("<s>"), "<s>")
        self.assertEqual(chat._token_string({"content": "</s>", "lstrip": False}), "</s>")
        with self.assertRaises(reference.ReferenceError):
            chat._token_string(7)


class FakeOriginal:
    """Stands in for a loaded model in the record functions."""

    def __init__(self, directory: Path):
        self.model = {"name": "small-gen", "dir": "small-gen", "architecture": "x"}
        self.chat = chat.ChatTemplate(write_small_generative_model(directory, SMALL_TEMPLATE), directory)
        self.settings = {"class": "C", "dtype": "bfloat16", "device": "cpu", "prefill_chunk": None, "head_precision": "float32"}


class GenerationRecordTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def request_set(self):
        line = {"id": "g-001", "messages": [{"role": "user", "content": "having regards"}], "template_vars": {}, "max_tokens": 3, "temperature": 0}
        return parse_request_bytes(json.dumps(line).encode() + b"\n", "generation/small-gen.jsonl")

    def test_a_prompt_entry_carries_input_and_output_with_32_bit_scores(self):
        request = self.request_set().requests[0]
        generated = {
            "continuation_ids": [4, 5, 6], "top_ids": [[4, 1, 2, 3, 5]] * 3,
            "top_scores": [[1.23456789012, 1.0, 0.5, 0.25, 0.1]] * 3, "end_token_positions": [2], "bf16_top_ties": 1, "bf16_tie_positions": [1],
        }
        entry = generation.prompt_entry(request, [8, 4], generated, "text")
        self.assertEqual(list(entry), ["id", "prompt_tokens", "continuation_tokens", "end_token_positions", "bf16_top_ties", "bf16_tie_positions", "prompt_ids", "continuation_ids", "top_ids", "top_scores", "text"])
        self.assertEqual(entry["bf16_tie_positions"], [1])
        self.assertEqual(entry["prompt_tokens"], 2)
        self.assertEqual(entry["continuation_tokens"], 3)
        self.assertEqual(entry["top_scores"][0][0], raw.float32(1.23456789012))
        self.assertEqual(entry["top_ids"][0][0], entry["continuation_ids"][0])

    def test_the_record_puts_the_prompts_last_and_names_the_settings(self):
        original = FakeOriginal(self.directory)
        check_set = self.request_set()
        entry = generation.prompt_entry(check_set.requests[0], [8, 4], {"continuation_ids": [4], "top_ids": [[4, 1, 2, 3, 5]], "top_scores": [[1.0, 0.5, 0.25, 0.125, 0.0]], "end_token_positions": [], "bf16_top_ties": 0, "bf16_tie_positions": []}, "t")
        record = generation.generation_record(original, check_set, [entry], {"torch": "x"}, [{"path": "a"}], {"auto_tokenizer": {"class": None}})
        self.assertEqual(list(record)[-1], "prompts")
        self.assertEqual(record["kind"], "generate")
        self.assertEqual(record["check_set"]["sha256"], check_set.sha256)
        self.assertEqual(record["producer"]["max_tokens"], [1])
        self.assertEqual(record["producer"]["head_precision"], "float32")
        self.assertEqual(record["producer"]["libraries"], {"torch": "x"})
        path = self.directory / "generation.json"
        reference.write_entries_json(path, record, "prompts")
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["prompts"][0]["continuation_ids"], [4])

    def test_the_partial_file_resumes_under_the_same_header_only(self):
        original = FakeOriginal(self.directory)
        check_set = self.request_set()
        header = generation.partial_header(original.settings, check_set, original.chat)
        self.assertEqual(set(header), {"layout", "check_set_sha256", "template_sha256", "tokenizer_sha256", "settings"})
        path = self.directory / generation.PARTIAL_RECORD
        self.assertEqual(generation.read_partial(path, header), {})
        generation.append_partial(path, header, {"id": "g-001", "continuation_ids": [4]})
        generation.append_partial(path, header, {"id": "g-002", "continuation_ids": [5]})
        self.assertEqual(sorted(generation.read_partial(path, header)), ["g-001", "g-002"])
        # A line the run stopped inside is dropped, the complete ones kept.
        with open(path, "a", encoding="utf-8") as file:
            file.write('{"id": "g-003", "continuation')
        self.assertEqual(sorted(generation.read_partial(path, header)), ["g-001", "g-002"])
        # Another header discards the file.
        other = dict(header, settings=dict(header["settings"], device="mps"))
        self.assertEqual(generation.read_partial(path, other), {})
        self.assertFalse(path.exists())

    def test_the_decoded_record_round_trips_through_the_tokenizer_file(self):
        write_small_generative_model(self.directory, SMALL_TEMPLATE)
        check_set = checksets.parse_tokenizer_bytes(conversations_bytes(
            {"id": "k-001", "group": "g", "source": "s", "text": "having regards to"},
            {"id": "k-002", "group": "g", "source": "s", "text": "zzz"},
        ), "texts.jsonl")
        record = generation.decoded_record({"name": "small-gen"}, self.directory / "tokenizer.json", check_set)
        self.assertEqual(list(record)[-1], "texts")
        self.assertEqual(record["texts_total"], 2)
        self.assertEqual(record["texts"][0]["ids"], [4, 5, 6, 7])
        self.assertEqual(record["texts"][0]["decoded"], "having regards to")
        self.assertTrue(record["texts"][0]["round_trip"])
        self.assertEqual(record["texts"][1]["decoded"], "[UNK]")
        self.assertFalse(record["texts"][1]["round_trip"])
        self.assertEqual(record["texts_round_tripping"], 1)

    def test_the_memory_guard_stops_a_load_without_headroom(self):
        files = [{"path": "a.safetensors", "size": 26 * 2**30}, {"path": "config.json", "size": 10}]
        saved = generation.free_memory_bytes
        try:
            generation.free_memory_bytes = lambda: 60 * 2**30
            note = generation.check_memory_headroom({"name": "m"}, files, lambda message: None)
            self.assertIn("26.0 GiB", note)
            generation.free_memory_bytes = lambda: 36 * 2**30
            with self.assertRaises(reference.ReferenceError) as caught:
                generation.check_memory_headroom({"name": "m"}, files, lambda message: None)
            self.assertIn("under the headroom", str(caught.exception))
            generation.free_memory_bytes = lambda: None
            self.assertIn("not readable", generation.check_memory_headroom({"name": "m"}, files, lambda message: None))
        finally:
            generation.free_memory_bytes = saved

    def test_the_record_files_of_the_generation_runners(self):
        self.assertEqual(generation.EXPECTED_FILES, ("generation.json", "decoded.json"))
        self.assertEqual(chat.EXPECTED_FILES, ("chat.json",))
        self.assertEqual(reference.record_path(Path("x"), generation.RUNNER).name, "generation-record.json")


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
