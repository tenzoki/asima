"""MLX runner for the encoder part (plan step 16): one encoder model through
`mlx_embeddings.load`, in process on the GPU, for the measurement harness.

    bench/.venv/bin/python -B -m bench.mlx.enc --model-dir models/<dir> --vendor-dir bench/vendor/mlx/<dir> ...

The harness adapter `bench/harness/adapters/mlx_enc.py` starts this program
as its child, one process per model and configuration, with the model loaded
once, and drives it over standard input and output with one JSON object per
line, the wire shape of `bench/ort-go` and `bench/llamacpp`:

    {"op": "load"}                       -> {"ok": true, "seconds": s}
    {"op": "info"}                       -> {"ok": true, "version": "<mlx>", "settings": {...}, "details": {...}, "model_files": [path, ...]}
    {"op": "run", "requests": [...]}     -> {"ok": true, "seconds": s, "outcomes": [{"id": ...}, ...]}
    {"op": "single", "requests": [...]}  -> {"ok": true, "seconds": [s, ...]}
    {"op": "results", "requests": [...]} -> {"ok": true, "results": [...]}
    {"op": "exit"}                       -> the process ends

A request is {"id", "role", "texts"} for an embedder, {"id", "texts"} for a
token-label model and {"id", "pairs": [[premise, hypothesis], ...]} for the
classifier. "run" takes every request in turn and times the loop in this
process from the first request to the last result, every result evaluated
(`mx.eval`) before the clock stops. "single" times the first text or pair
of each request as one call. "results" returns one entry per text or pair in
the layout of `bench/harness/raw.py`, which this program imports from the
harness as standard-library code. A failure reports {"ok": false, "error":
"..."} for the whole operation.

What `mlx_embeddings` loads, established on 2026-11-10 against mlx 0.32.4
and mlx-embeddings 0.1.0 (the versions `bench/harness/requirements.lock`
pins). The package picks its model code by `model_type` of config.json
(`bert`, `xlm-roberta`, `qwen3` among them) and loads `model*.safetensors`
into it with every key accounted for, so a checkpoint has to lie in the
package's own layout. Four of the nine encoder models do not:

- bge-m3 publishes a PyTorch checkpoint archive, no safetensors file;
- sat-3l-sm has the model type `xlm-token` (wtpsplit's class, an XLM-RoBERTa
  body with a token-label head), which the package does not know;
- the named-entity model and the classifier carry their body under the prefix
  `roberta.` and a classification head, and the package has no classification
  head of any kind.

For these the program writes a converted copy under `--vendor-dir`
(`bench/vendor/mlx/<dir>/`, git-ignored) before the first load: the body
tensors as published, renamed without the `roberta.` prefix, in
`model.safetensors`; the head tensors in `head.safetensors`; `config.json`
with `model_type` `xlm-roberta` in place of `xlm-token` and
`add_pooling_layer` as the checkpoint has it; the tokenizer files copied; and
`conversion.json`, which names the source file with its size and SHA-256 and
what was changed. A copy whose source differs is written again. The
conversion is a change of file layout, not of values: no tensor is cast or
altered. The GTE model (snowflake-arctic-embed-m-v2.0) has no model code in
the package at all (`Model type gte not supported`) and cannot run.

How each kind is computed, on the last hidden state the package returns
(the package's ready-made `text_embeds` pools by mean for the BERT and
XLM-RoBERTa families, which is not what every model prescribes):

- Embedders: the role prefix of the manifest before the text, the tokenizer
  of the model directory with its special tokens; the hidden state of the
  last layer pooled as the manifest prescribes (CLS, mean over the unmasked
  tokens, or the last token), cast to float32 and normalised to unit length.
  A text over the limit is shortened by the tokenizer to its first `limit`
  tokens, special tokens kept, as the reference shortened it, and reported
  as shortened.
- Token labels: the text tokenised without special tokens, cut into windows
  of `window - 2` tokens advanced by `stride`, each fed as CLS + ids + SEP;
  the scores of the checkpoint's own head (`classifier.weight`,
  `classifier.bias`, a linear layer on every position) averaged where
  windows overlap; the label per token as the argmax, or for a one-score head
  `sigmoid(score) > threshold`. The geometry of the last window
  (`--last-window full|remainder`) and whether the two special positions are
  kept (`--special-positions keep|drop`) follow
  `bench/harness/adapters/ort.py` `TOKEN_LABEL_SETTINGS`, so that the figures
  of the two token-label models are comparable with ONNX Runtime's and the
  reference's (issue 261110-1140, items 3 and 4): the sentence splitter pulls
  its last window back to a full body and drops the special positions, the
  recogniser runs the remainder and keeps them, with the labels of the CLS
  and SEP rows of the first and last window. The accumulation mirrors
  `bench/ort-go/runner.go` `labeller.label` slot for slot.
- Pair labels: <s> premise </s></s> hypothesis </s> from the tokenizer's CLS
  and SEP ids and the two texts tokenised without special tokens, the ids of
  each distinct hypothesis encoded once and cached (as ax-k2-1 does); the
  head of `XLMRobertaForSequenceClassification` from the checkpoint's own
  tensors (`classifier.dense` on the first token, tanh, `classifier.out_proj`);
  the label as the argmax, the probabilities as the softmax in float32. A
  pair over the limit is refused, never shortened.

Precision and layout, the two axes of a candidate. `--precision f32|f16|bf16`
casts every floating-point parameter of the loaded model (and of the head)
to that type with `set_dtype`; the attention mask is built in the same type
so that nothing is promoted to float32 on the way. `--layout whole` feeds
every sequence of a request (texts, windows or pairs) as one batch padded
to its longest member with the tokenizer's pad id; `--layout sorted` with
`--seqs n` sorts them by length and feeds batches of at most n. Padding is
on the right; the models mask it, and the XLM-RoBERTa position ids are
derived from the pad id as the package does.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import mlx.core as mx
from mlx.utils import tree_flatten

from bench.harness import raw

KIND_EMBED = "embed"
KIND_LABEL_TOKENS = "label_tokens"
KIND_LABEL_PAIRS = "label_pairs"

DTYPES = {"f32": mx.float32, "f16": mx.float16, "bf16": mx.bfloat16}

LAYOUT_WHOLE = "whole"
LAYOUT_SORTED = "sorted"

BODY_FILE = "model.safetensors"
HEAD_FILE = "head.safetensors"
CONVERSION_FILE = "conversion.json"
CONFIG_FILE = "config.json"
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
BODY_PREFIX = "roberta."
HEAD_PREFIX = "classifier."
# wtpsplit's model type and the package's name for the same body.
SAT_MODEL_TYPE = "xlm-token"
XLM_ROBERTA_MODEL_TYPE = "xlm-roberta"

PROGRAM = "bench/mlx/enc.py"


class RunnerError(RuntimeError):
    """What the runner reports as {"ok": false, "error": ...}."""


# --- The converted copy ----------------------------------------------------------


def safetensors_keys(path: Path) -> list[str]:
    """The tensor names of a safetensors file, from its header."""
    with open(path, "rb") as handle:
        length = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(length))
    return [key for key in header if key != "__metadata__"]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def needs_copy(model_dir: Path, weights: Path) -> list[str]:
    """Why the published files cannot be loaded as they lie: an empty list
    when they can."""
    reasons = []
    if weights.suffix != ".safetensors":
        reasons.append(f"the weights are a PyTorch checkpoint archive ({weights.name}), and the package loads safetensors only")
    config = json.loads((model_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    if config.get("model_type") == SAT_MODEL_TYPE:
        reasons.append(f"the model type {SAT_MODEL_TYPE} is unknown to the package; the body is XLM-RoBERTa")
    if weights.suffix == ".safetensors":
        keys = safetensors_keys(weights)
        if any(key.startswith(BODY_PREFIX) for key in keys):
            reasons.append(f"the body tensors carry the prefix {BODY_PREFIX}, which the package's model does not")
        if any(key.startswith(HEAD_PREFIX) for key in keys):
            reasons.append("the checkpoint carries a classification head, which the package's model has no place for")
    else:
        # A checkpoint archive is converted whatever its keys; the keys are
        # read when it is loaded.
        pass
    return reasons


def convert(model_dir: Path, weights: Path, vendor_dir: Path, source_sha256: str | None, reasons: Sequence[str]) -> dict:
    """Write the converted copy and return its conversion record."""
    import torch
    from safetensors.torch import load_file, save_file

    if weights.suffix == ".safetensors":
        state = load_file(str(weights))
    else:
        state = torch.load(str(weights), map_location="cpu", weights_only=True)
    body: dict[str, Any] = {}
    head: dict[str, Any] = {}
    for key, value in state.items():
        if key.startswith(BODY_PREFIX):
            body[key[len(BODY_PREFIX):]] = value.contiguous()
        elif key.startswith(HEAD_PREFIX):
            head[key] = value.contiguous()
        else:
            body[key] = value.contiguous()
    config = json.loads((model_dir / CONFIG_FILE).read_text(encoding="utf-8"))
    changes: dict[str, Any] = {}
    if config.get("model_type") == SAT_MODEL_TYPE:
        config["model_type"] = XLM_ROBERTA_MODEL_TYPE
        changes["model_type"] = {"from": SAT_MODEL_TYPE, "to": XLM_ROBERTA_MODEL_TYPE}
    has_pooler = any(key.startswith("pooler.") for key in body)
    if config.get("add_pooling_layer", True) != has_pooler:
        config["add_pooling_layer"] = has_pooler
        changes["add_pooling_layer"] = has_pooler

    if vendor_dir.exists():
        shutil.rmtree(vendor_dir)
    vendor_dir.mkdir(parents=True)
    save_file(body, str(vendor_dir / BODY_FILE))
    if head:
        save_file(head, str(vendor_dir / HEAD_FILE))
    (vendor_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    copied = []
    for name in TOKENIZER_FILES:
        if (model_dir / name).is_file():
            shutil.copyfile(model_dir / name, vendor_dir / name)
            copied.append(name)
    record = {
        "schema": 1,
        "source": {"path": str(weights), "size": weights.stat().st_size, "sha256": source_sha256 or sha256_of(weights)},
        "reasons": list(reasons),
        "body_file": BODY_FILE,
        "body_tensors": len(body),
        "renamed_prefix": BODY_PREFIX if any(key.startswith(BODY_PREFIX) for key in state) else None,
        "head_file": HEAD_FILE if head else None,
        "head_tensors": sorted(head),
        "config_changes": changes,
        "copied": copied,
        "values": "every tensor as published; no cast, no change of values",
        "written": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    (vendor_dir / CONVERSION_FILE).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def prepare(model_dir: Path, weights: Path, vendor_dir: Path | None, source_sha256: str | None) -> tuple[Path, dict | None]:
    """The directory `mlx_embeddings.load` reads, and the conversion record
    when a converted copy is used."""
    reasons = needs_copy(model_dir, weights)
    if not reasons:
        return model_dir, None
    if vendor_dir is None:
        raise RunnerError("the published files need a converted copy and no --vendor-dir was given: " + "; ".join(reasons))
    record_path = vendor_dir / CONVERSION_FILE
    if record_path.is_file() and (vendor_dir / BODY_FILE).is_file():
        record = json.loads(record_path.read_text(encoding="utf-8"))
        source = record.get("source", {})
        if (
            source.get("path") == str(weights)
            and source.get("size") == weights.stat().st_size
            and (source_sha256 is None or source.get("sha256") == source_sha256)
        ):
            return vendor_dir, record
    return vendor_dir, convert(model_dir, weights, vendor_dir, source_sha256, reasons)


# --- Sequences ------------------------------------------------------------------


@dataclass
class Unit:
    """One sequence fed to the model: a text with its special tokens, one
    window of a token-label text, or one pair."""

    item: int
    ids: list[int]
    # Token labels: the offset of the window's first body token in the text,
    # and whether the window holds the text's start and its end.
    start: int = 0
    first: bool = False
    last: bool = False


@dataclass
class Item:
    """One text or pair of a request with what the result reports."""

    state: str = raw.STATE_OK
    note: str | None = None
    tokens: int = 0
    # Token labels: the body ids of the text.
    body: list[int] | None = None


class Engine:
    def __init__(self, options: argparse.Namespace) -> None:
        self.o = options
        self.kind = options.kind
        self.dtype = DTYPES[options.precision]
        model_dir = Path(options.model_dir)
        weights = Path(options.weights)
        vendor_dir = Path(options.vendor_dir) if options.vendor_dir else None
        self.directory, self.conversion = prepare(model_dir, weights, vendor_dir, options.source_sha256)

        from mlx_embeddings import load

        started = time.perf_counter()
        self.model, self.tokenizer = load(str(self.directory))
        self.model.set_dtype(self.dtype)
        self.head: dict[str, mx.array] | None = None
        head_path = self.directory / HEAD_FILE
        if head_path.is_file():
            self.head = {key: value.astype(self.dtype) for key, value in mx.load(str(head_path)).items()}
        mx.eval(self.model.parameters(), *(self.head.values() if self.head else ()))
        self.load_seconds = time.perf_counter() - started

        if self.kind == KIND_EMBED:
            if self.head is not None:
                raise RunnerError("an embedder carries a classification head")
        elif self.head is None:
            raise RunnerError(f"a {self.kind} model needs the head tensors of its checkpoint, and {head_path} is missing")
        elif self.kind == KIND_LABEL_TOKENS:
            if set(self.head) != {"classifier.weight", "classifier.bias"}:
                raise RunnerError(f"the token-label head has the tensors {sorted(self.head)}, not classifier.weight and classifier.bias")
            self.labels = int(self.head["classifier.weight"].shape[0])
        else:
            expected = {"classifier.dense.weight", "classifier.dense.bias", "classifier.out_proj.weight", "classifier.out_proj.bias"}
            if set(self.head) != expected:
                raise RunnerError(f"the sequence-classification head has the tensors {sorted(self.head)}, not {sorted(expected)}")
            self.labels = int(self.head["classifier.out_proj.weight"].shape[0])
        self.pad_id = self.tokenizer.pad_token_id
        if self.pad_id is None:
            raise RunnerError("the tokenizer names no pad token")
        # The package's BERT and XLM-RoBERTa models add (1 - mask) * -10000 to
        # the scores, so the mask is built in the compute type to keep them
        # there; its Qwen3 model builds its own additive mask in the model's
        # type and reads the mask's row sums as gather indices, so it takes an
        # integer mask.
        self.model_type = type(self.model).__module__.rsplit(".", 1)[-1]
        self.mask_dtype = mx.int32 if self.model_type == "qwen3" else self.dtype
        if self.kind != KIND_EMBED:
            self.cls_id, self.sep_id = self.tokenizer.cls_token_id, self.tokenizer.sep_token_id
            if self.cls_id is None or self.sep_id is None:
                raise RunnerError("the tokenizer names no CLS and SEP tokens")
        self.hypotheses: dict[str, list[int]] = {}
        self.weights = weights

    # --- Tokenisation --------------------------------------------------------------

    def encode(self, texts: Sequence[str], special: bool) -> list[list[int]]:
        return [list(ids) for ids in self.tokenizer(list(texts), add_special_tokens=special, truncation=False)["input_ids"]]

    def units_of(self, request: dict) -> tuple[list[Item], list[Unit]]:
        if self.kind == KIND_EMBED:
            return self._embed_units(request)
        if self.kind == KIND_LABEL_TOKENS:
            return self._label_units(request)
        return self._pair_units(request)

    def _embed_units(self, request: dict) -> tuple[list[Item], list[Unit]]:
        role = request["role"]
        if role == "query":
            prefix = self.o.query_prefix
        elif role == "passage":
            prefix = self.o.passage_prefix
        else:
            raise RunnerError(f"role {role!r} is neither query nor passage")
        limit = self.o.limit
        items, units = [], []
        for index, ids in enumerate(self.encode([prefix + text for text in request["texts"]], True)):
            item = Item(tokens=len(ids))
            if len(ids) > limit:
                cut = list(self.tokenizer(prefix + request["texts"][index], add_special_tokens=True, truncation=True, max_length=limit)["input_ids"])
                item.state = raw.STATE_SHORTENED
                item.note = f"{len(ids)} tokens, over the limit of {limit}; the tokenizer cut the input to the first {limit} tokens, special tokens kept"
                item.tokens = len(cut)
                ids = cut
            items.append(item)
            units.append(Unit(index, ids))
        return items, units

    def _label_units(self, request: dict) -> tuple[list[Item], list[Unit]]:
        body = self.o.window - 2
        stride = self.o.stride
        items, units = [], []
        for index, ids in enumerate(self.encode(request["texts"], False)):
            n = len(ids)
            item = Item(tokens=n, body=ids)
            if n == 0:
                item.state = raw.STATE_FAILED
                item.note = "the text encodes to no tokens"
                item.body = None
                items.append(item)
                continue
            # The walk of bench/ort-go/runner.go, labeller.label.
            windows = 0
            start = 0
            while start < n:
                end = start + body
                last = False
                if end >= n:
                    end = n
                    last = True
                    if self.o.last_window == "full":
                        start = max(end - body, 0)
                units.append(Unit(index, [self.cls_id] + ids[start:end] + [self.sep_id], start=start, first=start == 0, last=end == n))
                windows += 1
                if last:
                    break
                start += stride
            if windows > 1:
                item.note = f"{n} tokens, over the window of {body}; {windows} windows of {body} tokens advanced by {stride}, the scores averaged where they overlap, the last window {self.o.last_window}"
            items.append(item)
        return items, units

    def _pair_units(self, request: dict) -> tuple[list[Item], list[Unit]]:
        items, units = [], []
        premises = self.encode([pair[0] for pair in request["pairs"]], False)
        for index, (pair, premise) in enumerate(zip(request["pairs"], premises)):
            hypothesis = self.hypotheses.get(pair[1])
            if hypothesis is None:
                hypothesis = self.hypotheses[pair[1]] = self.encode([pair[1]], False)[0]
            ids = [self.cls_id] + premise + [self.sep_id, self.sep_id] + hypothesis + [self.sep_id]
            item = Item(tokens=len(ids))
            if len(ids) > self.o.limit:
                item.state = raw.STATE_REFUSED
                item.note = f"the pair is {len(ids)} tokens (premise {len(premise)}, hypothesis {len(hypothesis)}), over the limit of {self.o.limit}; ax-k2-1 refuses the pair"
                items.append(item)
                continue
            items.append(item)
            units.append(Unit(index, ids))
        return items, units

    # --- Batches and the forward pass ----------------------------------------------

    def batches(self, units: list[Unit]) -> list[list[Unit]]:
        if self.o.layout == LAYOUT_WHOLE:
            return [units] if units else []
        ordered = sorted(units, key=lambda unit: len(unit.ids))
        size = self.o.seqs
        return [ordered[start:start + size] for start in range(0, len(ordered), size)]

    def forward(self, batch: list[Unit]) -> tuple[mx.array, mx.array, list[int]]:
        """The last hidden state of a batch, its mask and the lengths."""
        lengths = [len(unit.ids) for unit in batch]
        longest = max(lengths)
        ids = mx.array([unit.ids + [self.pad_id] * (longest - len(unit.ids)) for unit in batch], dtype=mx.int32)
        mask = mx.array([[1] * length + [0] * (longest - length) for length in lengths], dtype=self.mask_dtype)
        output = self.model(ids, attention_mask=mask)
        return output.last_hidden_state, mask, lengths

    def compute(self, items: list[Item], units: list[Unit]) -> list[Any]:
        """Per item the arrays that stand for its result, or None where it
        has none; nothing is evaluated here."""
        outputs: list[Any] = [None] * len(items)
        if self.kind == KIND_LABEL_TOKENS:
            sums: dict[int, mx.array] = {}
            counts: dict[int, mx.array] = {}
        for batch in self.batches(units):
            hidden, mask, lengths = self.forward(batch)
            if self.kind == KIND_EMBED:
                vectors = self._pool(hidden, mask, lengths)
                for row, unit in enumerate(batch):
                    outputs[unit.item] = vectors[row]
            elif self.kind == KIND_LABEL_TOKENS:
                scores = (hidden @ self.head["classifier.weight"].T + self.head["classifier.bias"]).astype(mx.float32)
                for row, unit in enumerate(batch):
                    self._accumulate(sums, counts, items[unit.item], unit, scores[row, : lengths[row]])
            else:
                first = hidden[:, 0]
                dense = mx.tanh(first @ self.head["classifier.dense.weight"].T + self.head["classifier.dense.bias"])
                logits = (dense @ self.head["classifier.out_proj.weight"].T + self.head["classifier.out_proj.bias"]).astype(mx.float32)
                probabilities = mx.softmax(logits, axis=-1)
                labels = mx.argmax(logits, axis=-1)
                for row, unit in enumerate(batch):
                    outputs[unit.item] = (labels[row], probabilities[row])
        if self.kind == KIND_LABEL_TOKENS:
            for index, item in enumerate(items):
                if index not in sums:
                    continue
                averaged = sums[index] / counts[index][:, None]
                if self.labels == 1:
                    labels = (mx.sigmoid(averaged[:, 0]) > self.o.threshold).astype(mx.int32)
                else:
                    labels = mx.argmax(averaged, axis=-1)
                outputs[index] = labels
        return outputs

    def _pool(self, hidden: mx.array, mask: mx.array, lengths: list[int]) -> mx.array:
        # Pooled in float32 whatever the compute precision, as the ONNX Runtime
        # and llama.cpp runners pool their float32 outputs.
        hidden = hidden.astype(mx.float32)
        mask = mask.astype(mx.float32)
        pooling = self.o.pooling
        if pooling == "cls":
            pooled = hidden[:, 0]
        elif pooling == "mean":
            weighted = hidden * mask[:, :, None]
            pooled = weighted.sum(axis=1) / mask.sum(axis=1)[:, None]
        elif pooling == "last_token":
            pooled = hidden[mx.arange(hidden.shape[0]), mx.array([length - 1 for length in lengths])]
        else:
            raise RunnerError(f"pooling {pooling!r} is not mean, cls or last_token")
        return pooled / mx.linalg.norm(pooled, axis=-1, keepdims=True)

    def _accumulate(self, sums: dict, counts: dict, item: Item, unit: Unit, rows: mx.array) -> None:
        """Slot 0 is the CLS position, slots 1..n the tokens, slot n+1 the
        SEP position; the two special slots are read from the windows that
        hold the start and the end of the text (bench/ort-go/runner.go)."""
        n = len(item.body)
        if unit.item not in sums:
            sums[unit.item] = mx.zeros((n + 2, self.labels), dtype=mx.float32)
            counts[unit.item] = mx.zeros((n + 2,), dtype=mx.float32)
        body_rows = rows[1:-1]
        first, last = unit.start + 1, unit.start + 1 + body_rows.shape[0]
        sums[unit.item] = sums[unit.item].at[first:last].add(body_rows)
        counts[unit.item] = counts[unit.item].at[first:last].add(1.0)
        if unit.first:
            sums[unit.item] = sums[unit.item].at[0].add(rows[0])
            counts[unit.item] = counts[unit.item].at[0].add(1.0)
        if unit.last:
            sums[unit.item] = sums[unit.item].at[n + 1].add(rows[-1])
            counts[unit.item] = counts[unit.item].at[n + 1].add(1.0)

    @staticmethod
    def evaluate(outputs: list[Any]) -> None:
        arrays = []
        for output in outputs:
            if output is None:
                continue
            arrays.extend(output if isinstance(output, tuple) else (output,))
        if arrays:
            mx.eval(*arrays)

    # --- The operations ------------------------------------------------------------

    def run(self, requests: Sequence[dict]) -> dict:
        started = time.perf_counter()
        for request in requests:
            items, units = self.units_of(request)
            self.evaluate(self.compute(items, units))
        seconds = time.perf_counter() - started
        return {"seconds": seconds, "outcomes": [{"id": request["id"]} for request in requests]}

    def single(self, requests: Sequence[dict]) -> dict:
        seconds = []
        for request in requests:
            if self.kind == KIND_LABEL_PAIRS:
                first = {"id": request["id"], "pairs": request["pairs"][:1]}
            else:
                first = {**request, "texts": request["texts"][:1]}
            started = time.perf_counter()
            items, units = self.units_of(first)
            self.evaluate(self.compute(items, units))
            seconds.append(time.perf_counter() - started)
        return {"seconds": seconds}

    def results(self, requests: Sequence[dict]) -> dict:
        entries = []
        for request in requests:
            items, units = self.units_of(request)
            outputs = self.compute(items, units)
            self.evaluate(outputs)
            for index, (item, output) in enumerate(zip(items, outputs)):
                entry: dict[str, Any] = {"request": request["id"], "index": index, "state": item.state, "tokens": item.tokens}
                if item.note is not None:
                    entry["note"] = item.note
                if output is None:
                    entries.append(entry)
                    continue
                if self.kind == KIND_EMBED:
                    entry["vector"] = output.tolist()
                elif self.kind == KIND_LABEL_TOKENS:
                    labels = output.tolist()
                    if self.o.special_positions == "keep":
                        entry["ids"] = [self.cls_id] + item.body + [self.sep_id]
                        entry["labels"] = labels
                    else:
                        entry["ids"] = list(item.body)
                        entry["labels"] = labels[1:-1]
                    entry["tokens"] = len(entry["ids"])
                else:
                    label, probabilities = output
                    entry["label"] = int(label.item())
                    entry["probabilities"] = probabilities.tolist()
                entries.append(entry)
        return {"results": entries}

    # --- What the record keeps ---------------------------------------------------------

    def info(self) -> dict:
        import mlx_embeddings
        import tokenizers
        import transformers

        o = self.o
        settings: dict[str, Any] = {
            "kind": self.kind,
            "precision": o.precision,
            "dtype": str(self.dtype),
            "layout": o.layout,
            "sequences_per_batch": "every sequence of the request" if o.layout == LAYOUT_WHOLE else str(o.seqs),
            "padding": "right, to the longest sequence of the batch, with the tokenizer's pad id",
            "limit": o.limit,
            "device": str(mx.default_device()),
            "model_type": self.model_type,
            "model_directory": str(self.directory),
            "conversion": self.conversion,
            "tokenizer": f"{type(self.tokenizer._tokenizer).__name__} from the model directory's tokenizer.json",
            "load": "mlx_embeddings.load; every floating-point parameter cast with set_dtype",
            "mask_dtype": str(self.mask_dtype),
        }
        if self.kind == KIND_EMBED:
            settings.update({
                "pooling": o.pooling,
                "pooling_source": "the last hidden state the package returns, pooled in this runner",
                "normalise": "L2, in this runner; the last hidden state is cast to float32 before pooling and normalisation",
                "dimension": o.dimension,
                "query_prefix": o.query_prefix,
                "passage_prefix": o.passage_prefix,
                "over_limit": "shortened by the tokenizer to the first limit tokens, special tokens kept",
            })
        elif self.kind == KIND_LABEL_TOKENS:
            rule = "argmax over the averaged scores" if self.labels > 1 else f"sigmoid(averaged score) > {o.threshold:g} labels 1"
            settings.update({
                "head": "the checkpoint's own token-classification head (classifier.weight, classifier.bias: a linear layer on every position), applied in this runner to the package's last hidden state; mlx_embeddings has no token-classification head",
                "tokenizer_special_tokens": "texts encoded without special tokens; each window fed as CLS + ids + SEP",
                "window": o.window,
                "stride": o.stride,
                "last_window": o.last_window,
                "special_positions": o.special_positions,
                "labels": self.labels,
                "label_rule": rule,
                "threshold": o.threshold,
                "over_window": "windows advanced by the stride, scores averaged where they overlap",
                "settings_source": "bench/harness/adapters/ort.py TOKEN_LABEL_SETTINGS (ax-k2-1's windows), mirrored so that the figures are comparable",
            })
        else:
            settings.update({
                "head": "the checkpoint's own sequence-classification head (classifier.dense on the first token, tanh, classifier.out_proj), applied in this runner to the package's last hidden state; mlx_embeddings has no classification head",
                "pair": "<s> premise </s></s> hypothesis </s>",
                "hypotheses": "the token ids of each distinct hypothesis encoded once and cached",
                "max_seq": o.limit,
                "over_limit": "refused, never shortened",
                "labels": self.labels,
                "label_rule": "argmax over the logits; probabilities are the softmax, in float32",
            })
        details = {
            "program": PROGRAM,
            "mlx_embeddings": mlx_embeddings.__version__,
            "transformers": transformers.__version__,
            "tokenizers": tokenizers.__version__,
            "python": platform.python_version(),
            "device_info": {key: value for key, value in mx.device_info().items() if isinstance(value, (str, int, float))},
            "parameters": sum(int(value.size) for _, value in tree_flatten(self.model.parameters())),
        }
        model_files = [str(self.weights)]
        if self.conversion is not None:
            model_files.append(str(self.directory / BODY_FILE))
            if self.conversion.get("head_file"):
                model_files.append(str(self.directory / self.conversion["head_file"]))
        return {"version": mx.__version__, "settings": settings, "details": details, "model_files": model_files}


# --- The command line and the loop ----------------------------------------------------


def parse_arguments(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="bench/.venv/bin/python -B -m bench.mlx.enc", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model-dir", required=True, help="the published model directory")
    parser.add_argument("--weights", required=True, help="the published weight file (model.safetensors or pytorch_model.bin)")
    parser.add_argument("--vendor-dir", default=None, help="where a converted copy is written when the published files need one")
    parser.add_argument("--source-sha256", default=None, help="the manifest's SHA-256 of the weight file, recorded with the copy")
    parser.add_argument("--kind", required=True, choices=(KIND_EMBED, KIND_LABEL_TOKENS, KIND_LABEL_PAIRS))
    parser.add_argument("--precision", required=True, choices=tuple(DTYPES))
    parser.add_argument("--layout", required=True, choices=(LAYOUT_WHOLE, LAYOUT_SORTED))
    parser.add_argument("--seqs", type=int, default=0, help="sequences per batch of the sorted layout")
    parser.add_argument("--limit", type=int, required=True, help="tokens per text, window or pair, special tokens included")
    parser.add_argument("--pooling", default=None, choices=("mean", "cls", "last_token"))
    parser.add_argument("--dimension", type=int, default=None)
    parser.add_argument("--query-prefix", default="")
    parser.add_argument("--passage-prefix", default="")
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--stride", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--last-window", default=None, choices=("full", "remainder"))
    parser.add_argument("--special-positions", default=None, choices=("keep", "drop"))
    options = parser.parse_args(arguments)
    if options.layout == LAYOUT_SORTED and options.seqs < 1:
        parser.error("--layout sorted needs --seqs of at least 1")
    if options.kind == KIND_EMBED and (options.pooling is None or options.dimension is None):
        parser.error("--kind embed needs --pooling and --dimension")
    if options.kind == KIND_LABEL_TOKENS and None in (options.window, options.stride, options.last_window, options.special_positions):
        parser.error("--kind label_tokens needs --window, --stride, --last-window and --special-positions")
    return options


def serve(options: argparse.Namespace, stdin=sys.stdin, stdout=sys.stdout) -> int:
    engine: Engine | None = None
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            command = json.loads(line)
            op = command.get("op")
            if op == "exit":
                return 0
            if op == "load":
                if engine is not None:
                    raise RunnerError("load called twice")
                engine = Engine(options)
                reply: dict[str, Any] = {"seconds": engine.load_seconds}
            elif engine is None:
                raise RunnerError(f"{op} called before load")
            elif op == "info":
                reply = engine.info()
            elif op == "run":
                reply = engine.run(command["requests"])
            elif op == "single":
                reply = engine.single(command["requests"])
            elif op == "results":
                reply = engine.results(command["requests"])
            else:
                raise RunnerError(f"unknown op {op!r}")
            reply["ok"] = True
        except Exception as error:  # the adapter reads the message; nothing else may reach stdout
            reply = {"ok": False, "error": f"{type(error).__name__}: {' '.join(str(error).split())[:1000]}"}
        stdout.write(json.dumps(reply, ensure_ascii=False, allow_nan=False) + "\n")
        stdout.flush()
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    for key, value in (
        ("HF_HUB_OFFLINE", "1"),
        ("TRANSFORMERS_OFFLINE", "1"),
        ("HF_HUB_DISABLE_TELEMETRY", "1"),
        ("HF_HUB_DISABLE_PROGRESS_BARS", "1"),
        ("TOKENIZERS_PARALLELISM", "false"),
        ("TRANSFORMERS_VERBOSITY", "error"),
    ):
        os.environ.setdefault(key, value)
    os.environ.setdefault("HF_HOME", str(Path("bench/vendor/hf-home").resolve()))
    return serve(parse_arguments(arguments))


if __name__ == "__main__":
    sys.exit(main())
