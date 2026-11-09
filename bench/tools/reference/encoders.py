"""Reference records of the encoder models: the publishers' implementations
on the weights as published, in 32-bit floats on the CPU.

    bench/.venv/bin/python -B -m bench.tools.reference.encoders [--model NAME | --part encoders] [--force]
    bench/.venv/bin/python -B -m bench.tools.reference.encoders --check [--model NAME | --part encoders]

For every model of the three encoder kinds the runner writes, under
`bench/reference/<dir>/`:

    closeness.json         the results of the closeness check set, one per
                           text or pair in file order, in the raw-results
                           format of `bench/harness/raw.py`
    hidden-states.json     header: which three texts, their token ids, and
    hidden-states.bin      where each lies in the binary file (layout below)
    request-lengths.json   the token lengths of the model's frozen request
                           set, per text and per request, beside the counts
                           of its facts file
    encoders-record.json   the completeness record: files with hashes, the
                           libraries, the settings, the timings and notes

How each kind is computed. Every model runs one text or pair per call, no
padding, `torch.inference_mode`, weights widened to float32, on the CPU.

- Embedders (`embed`): the model through transformers' `AutoModel` with the
  manifest's prefix for the role put before the text; the hidden state of the
  last layer pooled as the publisher's `1_Pooling/config.json` declares (CLS,
  mean over the tokens, or the last token) and normalised to unit length where
  the publisher's `modules.json` lists the `Normalize` module. This is the
  pipeline the publishers' model cards give for transformers. For every
  published shortening (`cut_dimensions` of the manifest) the first that many
  dimensions of the normalised vector, normalised again, stand beside it under
  `cut_vectors`. Three texts per model are also computed through
  sentence-transformers, and the largest difference is recorded as a check of
  the pooling.
- snowflake-arctic-embed-m-v2.0 loads the two Python files its `config.json`
  names (`trust_remote_code`, for this model alone); the attention is set to
  PyTorch's own kernel (`use_memory_efficient_attention` off), because the
  publisher's code otherwise demands xformers, and `unpad_inputs` is off, a
  batching device that changes nothing for one text. Under transformers 5.22
  the publisher's code needs two remedies, which `_load_remote_code_model`
  states and the record lists under `shims`: the module is built from its
  configuration and the weights loaded into it, because `from_pretrained`
  leaves its position and rotary buffers uninitialised, and the removed
  base-class method `get_extended_attention_mask` is bound from the library's
  successor.
- Token labels (`label_tokens`): for xlm-roberta-base-mapa_coarse-ner the
  model through `AutoModelForTokenClassification`, the text wrapped in the two
  special tokens, one label per token as the argmax over the scores, the
  special tokens included. For sat-3l-sm the reference is wtpsplit: its
  `extract` runs the model over windows of 510 tokens advanced by 256 and
  averages the overlaps, and the label of a token is `sigmoid(score) > 0.25`
  on the newline score, the reference's default for this model. wtpsplit
  tokenises without special tokens and adds them per window, so the ids of
  sat-3l-sm are the text's tokens alone. wtpsplit returns its scores as
  16-bit floats; the threshold is applied to them as the reference does.
- Pair labels (`label_pairs`): `AutoModelForSequenceClassification` on the
  pair as the tokenizer encodes it; the label is the argmax, the
  probabilities the softmax of the scores.

Limits. The manifest's `token_limit` is applied: an embedder text or a
named-entity text over it is cut by the tokenizer to the first `token_limit`
tokens, special tokens kept, and recorded with the state `shortened`; a pair
over it is `refused`; sat-3l-sm takes a longer text in windows and answers it
in full (`ok`, with a note). Nothing is cut silently: every result over the
limit carries a note with both counts.

Hidden states. For three texts (the shortest, the one nearest 32 tokens and
the one nearest 128 tokens, by the model's count) the hidden state after the
embedding layer and after every encoder layer is stored: `hidden-states.bin`
holds, text by text and layer by layer, a row-major matrix of tokens by
dimension in little-endian 32-bit floats; `hidden-states.json` names each
text with its token ids as fed to the model and the byte offset and shape of
its block, so that a reader seeks without parsing the whole.

Request lengths. For every request of `bench/requests/<dir>/requests.jsonl`,
the token count of each text or pair under the kind's rule of b.0 (prefix and
special tokens for an embedder, the text alone for token labels, the pair as
encoded for pair labels), their sum, and the count the facts file states.

Check. `--check` loads every complete model again, recomputes its three
hidden-state texts and compares vectors, labels, probabilities and hidden
states with the records; a difference above the tolerance fails.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest as manifests
from bench.harness import raw
from bench.harness.requests import (
    KIND_EMBED,
    KIND_LABEL_PAIRS,
    KIND_LABEL_TOKENS,
    Request,
    RequestSet,
    read_request_file,
)
from bench.tools import reference
from bench.tools.reference import (
    DEFAULT_CHECKSETS,
    DEFAULT_MANIFEST,
    DEFAULT_MODELS_ROOT,
    DEFAULT_REFERENCE,
    DEFAULT_REQUESTS,
    SCHEMA,
    Record,
    ReferenceError,
    sha256_of,
    write_entries_json,
)

RUNNER = "encoders"
CLOSENESS_RECORD = "closeness.json"
HIDDEN_HEADER = "hidden-states.json"
HIDDEN_DATA = "hidden-states.bin"
LENGTHS_RECORD = "request-lengths.json"
EXPECTED_FILES = (CLOSENESS_RECORD, HIDDEN_HEADER, HIDDEN_DATA, LENGTHS_RECORD)

# The three texts whose hidden states are stored: the shortest, then the ones
# nearest these counts.
HIDDEN_TARGETS = (32, 128)
# wtpsplit's defaults for SaT, and ax-k2-1's threshold.
SAT_THRESHOLD = 0.25
SAT_STRIDE = 256
SAT_BLOCK_SIZE = 512
# The model whose publisher code is executed, and the config overrides the
# load needs on a machine without xformers.
REMOTE_CODE_MODEL = "snowflake-arctic-embed-m-v2.0"
REMOTE_CODE_OVERRIDES = {"use_memory_efficient_attention": False, "unpad_inputs": False}
SAT_MODEL = "sat-3l-sm"
# Tolerances of the check: 32-bit arithmetic repeated on the same machine.
VECTOR_TOLERANCE = 1e-5
HIDDEN_TOLERANCE = 1e-3

LIBRARIES = ("torch", "transformers", "tokenizers", "sentence-transformers", "wtpsplit", "numpy")


@dataclass
class Item:
    """One text or pair of a check set with its place."""

    request: str
    index: int
    value: Any  # str for a text, (premise, hypothesis) for a pair
    role: str | None = None


def items_of(request_set: RequestSet) -> list[Item]:
    found = []
    for request in request_set.requests:
        if request.kind == KIND_LABEL_PAIRS:
            found.extend(Item(request.id, index, pair) for index, pair in enumerate(request.pairs))
        else:
            role = getattr(request, "role", None)
            found.extend(Item(request.id, index, text, role) for index, text in enumerate(request.texts))
    return found


# --- The four references ------------------------------------------------------


class Reference:
    """What every kind offers: a count, a result with the hidden states, and a
    description of itself for the record."""

    kind: str
    model: Mapping[str, Any]
    settings: dict[str, Any]

    def count(self, item: Item) -> int:
        raise NotImplementedError

    def compute(self, item: Item, hidden: bool = False) -> tuple[raw.Result, list | None, list[int] | None]:
        """The result, and when `hidden` is set the hidden states (one matrix
        per layer, tokens by dimension) with the ids they belong to."""
        raise NotImplementedError

    def limit(self) -> int:
        return int(self.model["token_limit"])


def _torch():
    import torch

    torch.set_grad_enabled(False)
    return torch


def _attention_name(model) -> str:
    return str(getattr(model.config, "_attn_implementation", None) or "default")


def _hidden_list(hidden_states) -> list:
    """The tuple of (1, tokens, dimension) tensors as float32 matrices."""
    return [state[0].to("cpu").float().numpy() for state in hidden_states]


class Embedder(Reference):
    def __init__(self, model: Mapping[str, Any], directory: Path) -> None:
        torch = _torch()
        from transformers import AutoModel, AutoTokenizer

        self.kind = KIND_EMBED
        self.model = model
        self.directory = directory
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory))
        remote = model["name"] == REMOTE_CODE_MODEL
        overrides = dict(REMOTE_CODE_OVERRIDES) if remote else {}
        shims: list[str] = []
        if remote:
            self.net = _load_remote_code_model(directory, overrides, shims)
        else:
            self.net = AutoModel.from_pretrained(str(directory), dtype=torch.float32).eval()
        pooling = json.loads((directory / "1_Pooling" / "config.json").read_text(encoding="utf-8"))
        modules = json.loads((directory / "modules.json").read_text(encoding="utf-8"))
        self.pooling = _pooling_mode(pooling, model)
        self.normalize = any(entry["type"].endswith(".Normalize") for entry in modules)
        self.cuts = [int(cut) for cut in model.get("cut_dimensions", [])]
        self.settings = {
            "library": "transformers",
            "class": type(self.net).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "dtype": "float32",
            "device": "cpu",
            "attention": _attention_name(self.net),
            "pooling": self.pooling,
            "normalize": self.normalize,
            "cut_dimensions": self.cuts,
            "cut_rule": "the first n dimensions of the normalised vector, normalised again",
            "query_prefix": model["query_prefix"],
            "passage_prefix": model["passage_prefix"],
            "token_limit": self.limit(),
            "trust_remote_code": remote,
            "config_overrides": overrides,
            "shims": shims,
        }

    def text_of(self, item: Item) -> str:
        return self.model[f"{item.role}_prefix"] + item.value

    def encode(self, item: Item, limit: int | None = None):
        if limit is None:
            return self.tokenizer(self.text_of(item), add_special_tokens=True, truncation=False, return_tensors="pt")
        return self.tokenizer(
            self.text_of(item), add_special_tokens=True, truncation=True, max_length=limit, return_tensors="pt"
        )

    def count(self, item: Item) -> int:
        return int(self.encode(item)["input_ids"].shape[1])

    def compute(self, item: Item, hidden: bool = False):
        torch = _torch()
        tokens = self.count(item)
        limit = self.limit()
        state, note = raw.STATE_OK, None
        encoding = self.encode(item)
        if tokens > limit:
            encoding = self.encode(item, limit)
            state = raw.STATE_SHORTENED
            note = f"{tokens} tokens, over the limit of {limit}; the tokenizer cut the input to the first {limit} tokens, special tokens kept"
            tokens = int(encoding["input_ids"].shape[1])
        try:
            with torch.inference_mode():
                output = self.net(**encoding, output_hidden_states=True)
        except (RuntimeError, IndexError, ValueError) as error:
            return raw.EmbedResult(item.request, item.index, raw.STATE_FAILED, note=_failure(error, tokens)), None, None
        last = output.last_hidden_state[0]
        mask = encoding["attention_mask"][0].to(last.dtype)
        if self.pooling == "cls":
            vector = last[0]
        elif self.pooling == "mean":
            vector = (last * mask[:, None]).sum(0) / mask.sum()
        else:
            vector = last[int(mask.sum().item()) - 1]
        if self.normalize:
            vector = vector / vector.norm()
        cuts = {}
        for cut in self.cuts:
            short = vector[:cut]
            cuts[cut] = tuple((short / short.norm()).tolist()) if self.normalize else tuple(short.tolist())
        result = raw.EmbedResult(item.request, item.index, state, note=note, tokens=tokens, vector=tuple(vector.tolist()), cut_vectors=cuts)
        if not hidden:
            return result, None, None
        return result, _hidden_list(output.hidden_states), encoding["input_ids"][0].tolist()

    def sentence_transformers_vector(self, item: Item):
        """The same text through sentence-transformers, for the pooling check."""
        torch = _torch()
        from sentence_transformers import SentenceTransformer

        remote = self.settings["trust_remote_code"]
        model = SentenceTransformer(
            str(self.directory),
            device="cpu",
            trust_remote_code=remote,
            local_files_only=True,
            model_kwargs={"dtype": torch.float32},
            config_kwargs=dict(REMOTE_CODE_OVERRIDES) if remote else None,
        )
        if remote:
            # sentence-transformers loads through from_pretrained, which leaves
            # the publisher's buffers uninitialised under transformers 5 (see
            # _load_remote_code_model); its pipeline is checked on the network
            # built here, so the check covers pooling and normalisation.
            model[0].model = self.net
        return model.encode([self.text_of(item)], convert_to_numpy=True, normalize_embeddings=False)[0]


def _load_remote_code_model(directory: Path, overrides: Mapping[str, Any], shims: list[str]):
    """Load snowflake-arctic-embed-m-v2.0 through the publisher's two files
    under transformers 5.22, which breaks the publisher's code in two places;
    each remedy is named in `shims` and so in the record.

    1. `from_pretrained` builds the module on the meta device and loads the
       weights into it, so the non-persistent buffers the publisher computes
       in `__init__` (`position_ids`, and the rotary `inv_freq`, `cos_cached`
       and `sin_cached`) stay uninitialised memory; read on 2026-11-09, the
       loaded `position_ids` began 0, 4398063328, 40434. The model is built
       from its configuration instead, so that `__init__` runs on the CPU, and
       the safetensors weights are loaded into it with every key accounted
       for; the buffers are then checked against the publisher's formulae.
    2. The publisher's forward calls `self.get_extended_attention_mask`, a
       base-class method transformers 5 removed. The library's successor
       `_prepare_4d_attention_mask(mask, dtype, tgt_len=1)` builds the same
       additive mask of shape (batch, 1, 1, keys) and is bound under the old
       name.
    """
    import types

    import torch
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModel
    from transformers.modeling_attn_mask_utils import _prepare_4d_attention_mask

    config = AutoConfig.from_pretrained(str(directory), trust_remote_code=True, **overrides)
    net = AutoModel.from_config(config, trust_remote_code=True, dtype=torch.float32)
    state = load_file(str(directory / "model.safetensors"))
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ReferenceError(
            f"{REMOTE_CODE_MODEL}: the weights do not fit the module; missing {list(missing)}, unexpected {list(unexpected)}"
        )
    shims.append("built from the configuration and the weights loaded into it, because from_pretrained leaves the publisher's buffers uninitialised")
    embeddings = net.embeddings
    rotary = embeddings.rotary_emb
    expected_inv_freq = 1.0 / (rotary.base ** (torch.arange(0, rotary.dim, 2).float() / rotary.dim))
    positions = torch.arange(config.max_position_embeddings)
    if not torch.equal(embeddings.position_ids, positions) or not torch.allclose(rotary.inv_freq, expected_inv_freq):
        raise ReferenceError(f"{REMOTE_CODE_MODEL}: the buffers do not match the publisher's formulae after the build")
    frequencies = torch.einsum("i,j->ij", positions.float(), rotary.inv_freq)
    emb = torch.cat((frequencies, frequencies), dim=-1)
    if not torch.allclose(rotary.cos_cached, emb.cos()) or not torch.allclose(rotary.sin_cached, emb.sin()):
        raise ReferenceError(f"{REMOTE_CODE_MODEL}: the rotary cache does not match the publisher's formula after the build")

    def get_extended_attention_mask(self, attention_mask, input_shape, dtype=None):
        return _prepare_4d_attention_mask(attention_mask, dtype or torch.float32, tgt_len=1)

    net.get_extended_attention_mask = types.MethodType(get_extended_attention_mask, net)
    shims.append("get_extended_attention_mask, removed from transformers 5, bound from the library's _prepare_4d_attention_mask with tgt_len 1")
    return net.eval()


def _pooling_mode(pooling: Mapping[str, Any], model: Mapping[str, Any]) -> str:
    flags = {
        "cls": pooling.get("pooling_mode_cls_token"),
        "mean": pooling.get("pooling_mode_mean_tokens"),
        "last_token": pooling.get("pooling_mode_lasttoken"),
    }
    modes = [mode for mode, flag in flags.items() if flag]
    others = [key for key, flag in pooling.items() if key.startswith("pooling_mode_") and flag and key not in (
        "pooling_mode_cls_token", "pooling_mode_mean_tokens", "pooling_mode_lasttoken")]
    if len(modes) != 1 or others:
        raise ReferenceError(f"{model['name']}: 1_Pooling/config.json declares {modes + others}, not one pooling mode")
    if modes[0] != model["pooling"]:
        raise ReferenceError(f"{model['name']}: the publisher pools by {modes[0]}, the manifest says {model['pooling']}")
    return modes[0]


class TokenLabeller(Reference):
    """xlm-roberta-base-mapa_coarse-ner through transformers."""

    def __init__(self, model: Mapping[str, Any], directory: Path) -> None:
        torch = _torch()
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        self.kind = KIND_LABEL_TOKENS
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory))
        self.net = AutoModelForTokenClassification.from_pretrained(str(directory), dtype=torch.float32).eval()
        self.settings = {
            "library": "transformers",
            "class": type(self.net).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "dtype": "float32",
            "device": "cpu",
            "attention": _attention_name(self.net),
            "label_rule": "argmax over the scores, special tokens included",
            "labels": dict(self.net.config.id2label),
            "token_limit": self.limit(),
            "weights_only": True,
        }

    def encode(self, text: str, limit: int | None = None):
        if limit is None:
            return self.tokenizer(text, add_special_tokens=True, truncation=False, return_tensors="pt")
        return self.tokenizer(text, add_special_tokens=True, truncation=True, max_length=limit, return_tensors="pt")

    def count(self, item: Item) -> int:
        # The count of b.0 for token labels: the text alone, without special tokens.
        return len(self.tokenizer(item.value, add_special_tokens=False)["input_ids"])

    def compute(self, item: Item, hidden: bool = False):
        torch = _torch()
        encoding = self.encode(item.value)
        tokens = int(encoding["input_ids"].shape[1])
        limit = self.limit()
        state, note = raw.STATE_OK, None
        if tokens > limit:
            encoding = self.encode(item.value, limit)
            state = raw.STATE_SHORTENED
            note = f"{tokens} tokens with the special tokens, over the limit of {limit}; the tokenizer cut the input to the first {limit} tokens, special tokens kept"
            tokens = int(encoding["input_ids"].shape[1])
        try:
            with torch.inference_mode():
                output = self.net(**encoding, output_hidden_states=True)
        except (RuntimeError, IndexError, ValueError) as error:
            return raw.TokenLabelsResult(item.request, item.index, raw.STATE_FAILED, note=_failure(error, tokens)), None, None
        ids = encoding["input_ids"][0].tolist()
        labels = output.logits[0].argmax(-1).tolist()
        result = raw.TokenLabelsResult(item.request, item.index, state, note=note, tokens=tokens, ids=tuple(ids), labels=tuple(labels))
        if not hidden:
            return result, None, None
        return result, _hidden_list(output.hidden_states), ids


class SegmentLabeller(Reference):
    """sat-3l-sm through wtpsplit, with the base model's tokenizer handed over."""

    def __init__(self, model: Mapping[str, Any], directory: Path) -> None:
        torch = _torch()
        import wtpsplit
        from transformers import XLMRobertaTokenizerFast

        self.kind = KIND_LABEL_TOKENS
        self.model = model
        tokenizer_path = directory / model["tokenizer"]["file"]
        # The one fetched file, built as the XLM-RoBERTa class so that it
        # carries <s>, </s> and <pad>, which wtpsplit reads from the object.
        self.tokenizer = XLMRobertaTokenizerFast(tokenizer_file=str(tokenizer_path))
        self.sat = _construct_sat(wtpsplit, directory, self.tokenizer, torch)
        self.net = self.sat.model.model.eval()
        self.settings = {
            "library": "wtpsplit",
            "class": type(self.net).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "tokenizer_handover": (
                "XLMRobertaTokenizerFast(tokenizer_file=<the fetched tokenizer.json>) is returned in place of "
                "AutoTokenizer.from_pretrained for the duration of SaT.__init__, by rebinding the name "
                "wtpsplit.AutoTokenizer; SaT.tokenizer is that object afterwards"
            ),
            "special_tokens": list(self.sat.special_tokens),
            "dtype": "float32",
            "device": "cpu",
            "attention": _attention_name(self.net),
            "label_rule": f"sigmoid(newline score) > {SAT_THRESHOLD}, on the 16-bit scores wtpsplit's extract returns",
            "threshold": SAT_THRESHOLD,
            "stride": SAT_STRIDE,
            "block_size": SAT_BLOCK_SIZE,
            "token_limit": self.limit(),
        }

    def count(self, item: Item) -> int:
        return len(self.tokenizer(item.value, add_special_tokens=False)["input_ids"])

    def compute(self, item: Item, hidden: bool = False):
        torch = _torch()
        import numpy
        from wtpsplit.extract import extract

        try:
            logits, _, _, tokens = extract(
                [item.value], self.sat.model, stride=SAT_STRIDE, max_block_size=SAT_BLOCK_SIZE, batch_size=1,
                tokenizer=self.tokenizer,
            )
        except (RuntimeError, IndexError, ValueError) as error:
            return raw.TokenLabelsResult(item.request, item.index, raw.STATE_FAILED, note=_failure(error, self.count(item))), None, None
        ids = [int(x) for x in tokens["input_ids"][0]]
        scores = logits[0][:, 0].astype(numpy.float32)
        probabilities = 1.0 / (1.0 + numpy.exp(-scores))
        labels = [int(p > SAT_THRESHOLD) for p in probabilities]
        window = SAT_BLOCK_SIZE - 2
        note = None
        if len(ids) > window:
            windows = math.ceil(max(len(ids) - window, 0) / SAT_STRIDE) + 1
            note = f"{len(ids)} tokens, over the window of {window}; wtpsplit ran {windows} windows of {window} tokens advanced by {SAT_STRIDE} and averaged the overlapping scores"
        result = raw.TokenLabelsResult(item.request, item.index, raw.STATE_OK, note=note, tokens=len(ids), ids=tuple(ids), labels=tuple(labels))
        if not hidden:
            return result, None, None
        # One window: the text wrapped in the two special tokens, as extract builds it.
        fed = [self.tokenizer.cls_token_id] + ids + [self.tokenizer.sep_token_id]
        with torch.inference_mode():
            output = self.net(
                input_ids=torch.tensor([fed]), attention_mask=torch.ones(1, len(fed), dtype=torch.long),
                output_hidden_states=True,
            )
        return result, _hidden_list(output.hidden_states), fed


def _construct_sat(wtpsplit, directory: Path, tokenizer, torch):
    """Build SaT on the model directory with the tokenizer handed over."""

    class Loader:
        @staticmethod
        def from_pretrained(name, **kwargs):
            return tokenizer

    saved = wtpsplit.AutoTokenizer
    wtpsplit.AutoTokenizer = Loader
    try:
        sat = wtpsplit.SaT(str(directory), from_pretrained_kwargs={"dtype": torch.float32})
    finally:
        wtpsplit.AutoTokenizer = saved
    if sat.tokenizer is not tokenizer:
        raise ReferenceError(f"{SAT_MODEL}: wtpsplit did not take the tokenizer that was handed over")
    expected = [tokenizer.cls_token, tokenizer.sep_token, tokenizer.pad_token]
    if sat.special_tokens != expected or None in expected:
        raise ReferenceError(f"{SAT_MODEL}: wtpsplit's special tokens are {sat.special_tokens}, expected {expected}")
    return sat


class PairLabeller(Reference):
    def __init__(self, model: Mapping[str, Any], directory: Path) -> None:
        torch = _torch()
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.kind = KIND_LABEL_PAIRS
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory))
        self.net = AutoModelForSequenceClassification.from_pretrained(str(directory), dtype=torch.float32).eval()
        self.settings = {
            "library": "transformers",
            "class": type(self.net).__name__,
            "tokenizer_class": type(self.tokenizer).__name__,
            "dtype": "float32",
            "device": "cpu",
            "attention": _attention_name(self.net),
            "label_rule": "argmax over the scores; probabilities are the softmax",
            "labels": dict(self.net.config.id2label),
            "token_limit": self.limit(),
        }

    def encode(self, pair):
        return self.tokenizer(pair[0], pair[1], add_special_tokens=True, truncation=False, return_tensors="pt")

    def count(self, item: Item) -> int:
        return int(self.encode(item.value)["input_ids"].shape[1])

    def compute(self, item: Item, hidden: bool = False):
        torch = _torch()
        encoding = self.encode(item.value)
        tokens = int(encoding["input_ids"].shape[1])
        limit = self.limit()
        if tokens > limit:
            note = f"{tokens} tokens as the model encodes the pair, over the limit of {limit}; the pair was not computed"
            return raw.PairLabelsResult(item.request, item.index, raw.STATE_REFUSED, note=note, tokens=tokens), None, None
        try:
            with torch.inference_mode():
                output = self.net(**encoding, output_hidden_states=True)
        except (RuntimeError, IndexError, ValueError) as error:
            return raw.PairLabelsResult(item.request, item.index, raw.STATE_FAILED, note=_failure(error, tokens)), None, None
        probabilities = torch.softmax(output.logits[0], -1)
        result = raw.PairLabelsResult(
            item.request, item.index, raw.STATE_OK, tokens=tokens,
            label=int(probabilities.argmax().item()), probabilities=tuple(probabilities.tolist()),
        )
        if not hidden:
            return result, None, None
        return result, _hidden_list(output.hidden_states), encoding["input_ids"][0].tolist()


def _failure(error: Exception, tokens: int) -> str:
    message = " ".join(str(error).split())
    return f"{tokens} tokens; the implementation raised {type(error).__name__}: {message[:300]}"


def build_reference(model: Mapping[str, Any], directory: Path) -> Reference:
    kind = model["kind"]
    if kind == KIND_EMBED:
        return Embedder(model, directory)
    if kind == KIND_LABEL_TOKENS:
        return SegmentLabeller(model, directory) if model["name"] == SAT_MODEL else TokenLabeller(model, directory)
    if kind == KIND_LABEL_PAIRS:
        return PairLabeller(model, directory)
    raise ReferenceError(f"{model['name']}: kind {kind} is not an encoder kind")


# --- Records -------------------------------------------------------------------


def choose_hidden_items(items: Sequence[Item], counts: Sequence[int], limit: int) -> list[int]:
    """The indices of the three texts whose hidden states are stored: the
    shortest, then the one nearest each target, distinct, under the limit."""
    candidates = [index for index, count in enumerate(counts) if count <= limit]
    chosen = [min(candidates, key=lambda index: (counts[index], index))]
    for target in HIDDEN_TARGETS:
        rest = [index for index in candidates if index not in chosen]
        if rest:
            chosen.append(min(rest, key=lambda index: (abs(counts[index] - target), index)))
    return chosen


def write_hidden_states(directory: Path, model: Mapping[str, Any], check_set: RequestSet, entries: list[dict], blocks: list[bytes]) -> None:
    data = b"".join(blocks)
    (directory / HIDDEN_DATA).write_bytes(data)
    header = {
        "schema": SCHEMA,
        "model": model["name"],
        "check_set": {"path": check_set.source, "sha256": check_set.sha256},
        "data_file": HIDDEN_DATA,
        "data_sha256": sha256_of(directory / HIDDEN_DATA),
        "dtype": "float32",
        "byte_order": "little",
        "layout": (
            "text by text, layer by layer (layer 0 is the output of the embedding layer, layer n the output "
            "of encoder layer n), a row-major matrix of tokens by dimension; offset and shape per text below"
        ),
        "texts": entries,
    }
    write_entries_json(directory / HIDDEN_HEADER, header, "texts")


def pack_block(matrices: list) -> bytes:
    import numpy

    return b"".join(numpy.ascontiguousarray(matrix, dtype="<f4").tobytes() for matrix in matrices)


def request_lengths(reference_: Reference, requests_root: Path, model: Mapping[str, Any]) -> dict:
    """The token lengths of the frozen request set beside the facts file."""
    directory = requests_root / model["dir"]
    request_set = read_request_file(directory / "requests.jsonl")
    facts = json.loads((directory / "facts.json").read_text(encoding="utf-8"))
    facts_tokens = {entry["id"]: entry["tokens"] for entry in facts["requests"]}
    entries = []
    agreeing = 0
    total = 0
    for request in request_set.requests:
        counts = [reference_.count(item) for item in items_of_request(request)]
        stated = facts_tokens.get(request.id)
        agree = stated == sum(counts)
        agreeing += agree
        total += sum(counts)
        entries.append({"id": request.id, "tokens": sum(counts), "facts_tokens": stated, "agree": agree, "per_item": counts})
    return {
        "schema": SCHEMA,
        "model": model["name"],
        "request_set": {"path": request_set.source, "sha256": request_set.sha256},
        "facts_file": {"path": str(directory / "facts.json"), "sha256": sha256_of(directory / "facts.json")},
        "counting_rule": {
            KIND_EMBED: "the role's prefix and the text, special tokens included",
            KIND_LABEL_TOKENS: "the text alone, without special tokens",
            KIND_LABEL_PAIRS: "the pair as the model encodes it, special tokens included",
        }[request_set.kind],
        "requests_total": len(entries),
        "requests_agreeing_with_facts": agreeing,
        "total_tokens": total,
        "requests": entries,
    }


def items_of_request(request: Request) -> list[Item]:
    if request.kind == KIND_LABEL_PAIRS:
        return [Item(request.id, index, pair) for index, pair in enumerate(request.pairs)]
    return [Item(request.id, index, text, getattr(request, "role", None)) for index, text in enumerate(request.texts)]


def run_model(manifest, model: Mapping[str, Any], roots: Mapping[str, Path], log) -> Record:
    started = time.monotonic()
    name = model["name"]
    out = roots["reference"] / model["dir"]
    out.mkdir(parents=True, exist_ok=True)
    model_dir = reference.model_directory(manifest, model, roots["models"])
    files = reference.check_model_files(manifest, model, roots["models"])
    before_model = reference.directory_listing(model_dir)
    before_home = reference.directory_listing(reference.HF_HOME) if reference.HF_HOME.exists() else set()
    check_set = read_request_file(roots["checksets"] / "closeness" / f"{model['dir']}.jsonl")
    if check_set.kind != model["kind"]:
        raise ReferenceError(f"{name}: the check set is of kind {check_set.kind}, the model of kind {model['kind']}")

    log(f"{name}: loading")
    load_started = time.monotonic()
    try:
        reference_ = build_reference(model, model_dir)
    except OSError as error:
        raise ReferenceError(f"{name}: the load asked for a file that is not there: {error}") from error
    timings = {"load_seconds": time.monotonic() - load_started}
    record = Record(
        model=name,
        runner=RUNNER,
        producer={
            "libraries": reference.library_versions(LIBRARIES),
            "settings": reference_.settings,
            "model_files": files,
            "model_directory": str(model_dir),
        },
    )

    # Closeness check set, one result per text or pair in file order.
    items = items_of(check_set)
    log(f"{name}: {len(items)} texts or pairs of the closeness check set")
    counts = [reference_.count(item) for item in items]
    phase = time.monotonic()
    results = []
    for number, item in enumerate(items):
        result, _, _ = reference_.compute(item)
        results.append(result)
        if result.state != raw.STATE_OK or result.note:
            record.notes.append(f"{item.request} index {item.index}: {result.state}; {result.note}")
        if (number + 1) % 25 == 0 or number + 1 == len(items):
            log(f"{name}: {number + 1}/{len(items)} done, {time.monotonic() - phase:.0f}s")
    timings["closeness_seconds"] = time.monotonic() - phase
    producer = {"project": "reference", **record.producer["settings"], "libraries": record.producer["libraries"]}
    raw_results = raw.RawResults(check_set.kind, name, check_set.source, check_set.sha256, producer, tuple(results))
    problems = raw.check_against(raw_results, check_set)
    if problems:
        raise ReferenceError(f"{name}: " + "; ".join(problems))
    raw.write(out / CLOSENESS_RECORD, raw_results)
    record.add_file(out, CLOSENESS_RECORD)
    states = {state: sum(result.state == state for result in results) for state in raw.STATES}
    record.notes.append("states: " + ", ".join(f"{count} {state}" for state, count in states.items() if count))

    # Hidden states for three texts.
    phase = time.monotonic()
    chosen = choose_hidden_items(items, counts, reference_.limit())
    entries, blocks, offset = [], [], 0
    for index in chosen:
        item = items[index]
        result, states_, fed = reference_.compute(item, hidden=True)
        if states_ is None:
            raise ReferenceError(f"{name}: no hidden states for {item.request} index {item.index}: {result.note}")
        block = pack_block(states_)
        entries.append({
            "request": item.request, "index": item.index, "tokens": len(fed), "ids": fed,
            "offset": offset, "shape": [len(states_), len(fed), int(states_[0].shape[1])],
        })
        blocks.append(block)
        offset += len(block)
        if isinstance(reference_, Embedder):
            try:
                other = reference_.sentence_transformers_vector(item)
                difference = max(abs(float(a) - float(b)) for a, b in zip(result.vector, other))
                record.notes.append(f"sentence-transformers check on {item.request} index {item.index}: largest difference {difference:.3g}")
                record.producer.setdefault("sentence_transformers_check", []).append(
                    {"request": item.request, "index": item.index, "largest_difference": difference})
            except Exception as error:  # the check is diagnostic; its failure is recorded, not fatal
                record.notes.append(f"sentence-transformers check on {item.request} index {item.index} failed: {_failure(error, len(fed))}")
    write_hidden_states(out, model, check_set, entries, blocks)
    record.add_file(out, HIDDEN_HEADER)
    record.add_file(out, HIDDEN_DATA)
    timings["hidden_states_seconds"] = time.monotonic() - phase

    # Token lengths of the request set.
    phase = time.monotonic()
    lengths = request_lengths(reference_, roots["requests"], model)
    write_entries_json(out / LENGTHS_RECORD, lengths, "requests")
    record.add_file(out, LENGTHS_RECORD)
    record.notes.append(
        f"request set: {lengths['requests_agreeing_with_facts']} of {lengths['requests_total']} requests agree with the facts file"
    )
    timings["lengths_seconds"] = time.monotonic() - phase

    # Nothing was written into the model's directory; what the load wrote under HF_HOME is listed.
    written = reference.tree_writes_outside(before_model, reference.directory_listing(model_dir))
    if written:
        raise ReferenceError(f"{name}: the load wrote into the model directory: {', '.join(written)}")
    after_home = reference.directory_listing(reference.HF_HOME) if reference.HF_HOME.exists() else set()
    home_writes = reference.tree_writes_outside(before_home, after_home)
    record.producer["hf_home_writes"] = home_writes
    if home_writes:
        record.notes.append(f"the load wrote {len(home_writes)} file(s) under {reference.HF_HOME}: {', '.join(home_writes[:6])}")

    timings["total_seconds"] = time.monotonic() - started
    record.timings = timings
    reference.write_record(out, record)
    return record


# --- Check ---------------------------------------------------------------------


def check_model(manifest, model: Mapping[str, Any], roots: Mapping[str, Path], log) -> list[str]:
    """Recompute the three hidden-state texts and compare with the records.
    Returns the problems; an empty list is a pass."""
    import numpy

    name = model["name"]
    out = roots["reference"] / model["dir"]
    if not reference.is_complete(out, RUNNER, EXPECTED_FILES):
        return [f"{name}: the encoder records are not complete; run make reference PART=encoders"]
    recorded = raw.read(out / CLOSENESS_RECORD)
    header = json.loads((out / HIDDEN_HEADER).read_text(encoding="utf-8"))
    data = (out / HIDDEN_DATA).read_bytes()
    check_set = read_request_file(roots["checksets"] / "closeness" / f"{model['dir']}.jsonl")
    if recorded.check_set_sha256 != check_set.sha256:
        return [f"{name}: the check set changed since the record was written"]
    model_dir = reference.model_directory(manifest, model, roots["models"])
    log(f"{name}: loading for the check")
    reference_ = build_reference(model, model_dir)
    by_position = {(result.request, result.index): result for result in recorded.results}
    items = {(item.request, item.index): item for item in items_of(check_set)}
    problems = []
    for entry in header["texts"]:
        key = (entry["request"], entry["index"])
        result, states, fed = reference_.compute(items[key], hidden=True)
        old = by_position[key]
        where = f"{name} {key[0]} index {key[1]}"
        if fed != entry["ids"]:
            problems.append(f"{where}: the token ids differ from the record")
            continue
        if isinstance(result, raw.EmbedResult):
            difference = max(abs(a - b) for a, b in zip(result.vector, old.vector))
            if difference > VECTOR_TOLERANCE:
                problems.append(f"{where}: the vector differs by {difference:.3g}")
            log(f"{where}: vector differs by at most {difference:.3g}")
        elif isinstance(result, raw.TokenLabelsResult):
            if result.labels != old.labels or result.ids != old.ids:
                problems.append(f"{where}: the labels or ids differ from the record")
            log(f"{where}: {len(result.labels)} labels agree")
        else:
            difference = max(abs(a - b) for a, b in zip(result.probabilities, old.probabilities))
            if result.label != old.label or difference > VECTOR_TOLERANCE:
                problems.append(f"{where}: the pair label or probabilities differ ({difference:.3g})")
            log(f"{where}: probabilities differ by at most {difference:.3g}")
        layers, tokens, dimension = entry["shape"]
        size = layers * tokens * dimension * 4
        stored = numpy.frombuffer(data[entry["offset"]: entry["offset"] + size], dtype="<f4").reshape(layers, tokens, dimension)
        fresh = numpy.stack([numpy.asarray(state, dtype=numpy.float32) for state in states])
        if fresh.shape != stored.shape:
            problems.append(f"{where}: hidden states have shape {fresh.shape}, the record {stored.shape}")
            continue
        difference = float(numpy.abs(fresh - stored).max())
        if difference > HIDDEN_TOLERANCE:
            problems.append(f"{where}: the hidden states differ by {difference:.3g}")
        log(f"{where}: hidden states differ by at most {difference:.3g}")
    return problems


# --- Command line -----------------------------------------------------------------


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench/.venv/bin/python -B -m bench.tools.reference.encoders",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", help="one model, by name or directory name")
    parser.add_argument("--part", choices=(manifests.PART_ENCODERS,), default=manifests.PART_ENCODERS)
    parser.add_argument("--check", action="store_true", help="rerun three texts per complete model and compare")
    parser.add_argument("--force", action="store_true", help="write a complete model's records again")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--models-root", default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--checksets", default=DEFAULT_CHECKSETS)
    parser.add_argument("--requests", default=DEFAULT_REQUESTS)
    parser.add_argument("--out", default=DEFAULT_REFERENCE, help="the reference directory")
    options = parser.parse_args(arguments)

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    roots = {
        "models": Path(options.models_root),
        "checksets": Path(options.checksets),
        "requests": Path(options.requests),
        "reference": Path(options.out),
    }
    try:
        manifest = reference.load_manifest(options.manifest)
        models = reference.select_models(manifest, options.model, options.part)
    except Exception as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    models = [model for model in models if manifests.part_of(model) == manifests.PART_ENCODERS]
    if not models:
        print("FAILED  no encoder model selected", file=sys.stderr)
        return 1

    failures = 0
    for model in models:
        try:
            if options.check:
                problems = check_model(manifest, model, roots, log)
                for problem in problems:
                    print(f"FAILED  {problem}", file=sys.stderr)
                failures += bool(problems)
                if not problems:
                    log(f"{model['name']}: check passed")
                continue
            out = roots["reference"] / model["dir"]
            if not options.force and reference.is_complete(out, RUNNER, EXPECTED_FILES):
                log(f"{model['name']}: encoder records complete, skipped")
                continue
            record = run_model(manifest, model, roots, log)
            log(f"{model['name']}: written in {record.timings['total_seconds']:.0f}s")
            for note in record.notes:
                log(f"  {note}")
        except ReferenceError as error:
            failures += 1
            print(f"FAILED  {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
