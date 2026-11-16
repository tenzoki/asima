"""Reference generation records: the two generative originals' own
continuations of the generation check prompts at temperature 0, with the most
likely token and the five highest scores at every position, and the decoded
text of the tokenizer check set.

    bench/.venv/bin/python -B -m bench.tools.reference.generation [--model NAME] [--device mps|cpu] [--force]
    bench/.venv/bin/python -B -m bench.tools.reference.generation --check [--model NAME]

For both generative models the runner writes, under `bench/reference/<dir>/`:

    generation.json            per check prompt: the prompt's token ids, the
                               original's continuation of 256 tokens and the
                               five highest scores at every position
    decoded.json               per text of the tokenizer check set: the ids of
                               the text and the text decoded from them again
    generation-record.json     the completeness record: files with hashes, the
                               libraries, the settings, the timings and notes
    generation.partial.jsonl   the prompts finished so far of an interrupted
                               run, removed once generation.json is written

Model and precision. The model is loaded with the class its `config.json`
names (`Mistral3ForConditionalGeneration`, `Qwen3_5ForConditionalGeneration`)
from the safetensors shards, at the published bfloat16 precision; a vision
tower in the checkpoint is loaded with the class and never called. safetensors
holds tensors only, so no pickle is read. The model is loaded on the CPU and
moved to the device parameter by parameter, because `device_map` needs
`accelerate`, which the environment does not hold; the 26 GiB of the 14B model
therefore fit within 64 GiB: no 32-bit copy exists at any time, and the CPU
copy of a parameter is released as soon as it is on the device.

Device. The reference is computed on the GPU, the Metal device through torch
(`mps`), in bfloat16. The plan's default is the CPU for repeatability; the
measured CPU rate (plan step 11's return names the figures) puts the 14B model
beyond the plan's bound of three hours, and the Metal device repeated the 9B
model's first prompt with identical ids and identical scores, so the record
names the device and `--device cpu` stays available. The prompt is fed in
chunks of 2 048 tokens with the model's own cache, so that the attention of a
prompt of 11 500 tokens is never held for the whole prompt at once; for the
attention layers the chunked pass is the same computation in another
accumulation order, and on the 14B model a prompt of 435 tokens fed in chunks
of 128 gave the same five highest ids, the same 16 greedy tokens and scores
within one bfloat16 step (0.125) of the whole-prompt pass (read on
2026-11-09). Only the four prompts over 2 048 tokens are chunked. The 9B
model's linear-attention layers compute in chunks of 64 tokens whose
boundaries move with the chunking, so its prompts, all under 1 200 tokens,
are fed whole.

Decoding. Greedy: at every position the token with the highest score, the
lowest id on an exact tie, and the continuation runs for exactly `max_tokens`
tokens (256) whatever the model emits; an end token in the continuation is
recorded by position and does not stop it, as the report's token rule fixes
for every project. Under the recorded continuation, asirl and the comparison
projects read their own most likely token at every position (plan steps 15,
17 and 53).

Scores. The hidden state the model's final norm returns, in bfloat16 as the
model computes it, is widened to 32-bit floats and multiplied with the output
head's weights widened to 32-bit floats: the published bf16 values, accumulated
and kept in fp32. The publisher's own implementation rounds the scores to
bf16 at the output, which at magnitudes of 16 to 32 has a step of 0.125 and
ties the two highest scores at about one position in a hundred (3 of 256 on
the 9B model's first prompt, read on 2026-11-09); the 32-bit output resolves
those ties instead of breaking them by id. `--head-precision bfloat16` keeps
the publisher's rounding. Every score is written as a 32-bit float with nine
significant digits, as `bench/harness/raw.py` writes numbers.

Record `generation.json`. `bench/harness/raw.py` has no shape for generated
text (its kinds are the three encoder kinds), so this module defines the
layout; the header keys come first and `prompts` last, one prompt per line:

    {
      "schema": 1,
      "kind": "generate",
      "model": "qwen3.5:9b",
      "check_set": {"path": "bench/checksets/generation/qwen3.5-9b.jsonl", "sha256": "..."},
      "template": {"path": "models/qwen3.5-9b/chat_template.jinja", "sha256": "..."},
      "tokenizer": {"path": "models/qwen3.5-9b/tokenizer.json", "sha256": "..."},
      "producer": {"library": "transformers", "class": "...", "dtype": "bfloat16", "device": "mps",
                   "computed_on": "...", "prefill_chunk": 2048, "head_precision": "float32",
                   "decoding": "...", "max_tokens": 256, "end_token_ids": [...], ...},
      "prompts": [
        {"id": "g-001", "prompt_tokens": 87, "continuation_tokens": 256,
         "end_token_positions": [32, 34], "bf16_top_ties": 3, "bf16_tie_positions": [17, 90, 201],
         "prompt_ids": [...], "continuation_ids": [...],
         "top_ids": [[t1, t2, t3, t4, t5], ...], "top_scores": [[s1, s2, s3, s4, s5], ...],
         "text": "..."},
        ...
      ]
    }

`prompt_ids` are the ids of the prompt rendered through `chat_template.jinja`
with `add_generation_prompt` true and the line's `template_vars`, tokenised
without added special tokens because the template places them (the same route
as `chat.py`). `continuation_ids[i]` is the token chosen at position i;
`top_ids[i]` and `top_scores[i]` are the five highest scores at that position
in descending order, so `top_ids[i][0] == continuation_ids[i]`.
`end_token_positions` lists the positions whose token is one of
`end_token_ids`. `bf16_top_ties` counts, and `bf16_tie_positions` lists, the
positions where the two highest scores round to the same bfloat16 value,
which is where the publisher's rounding would have tied. `text` is the
continuation decoded, for a reader. The producer carries `determinism_check`:
the shortest prompt generated again for 32 tokens in the same run, and whether
ids, five highest ids and scores came out identical.

Record `decoded.json`: per text of the tokenizer check set, `id`, `group`,
`text`, the `ids` of the text alone (no special tokens) through the
`tokenizers` library on `tokenizer.json`, the text `decoded` from those ids
with the file's decoder (special tokens kept), and `round_trip`, whether the
decoded text equals the input. This is the reference for plan step 46's
decoding.

Check. `--check` loads every complete model again on the recorded device,
reruns the prompt with the fewest tokens for 32 tokens and compares the
continuation and the five highest ids per position with the record, feeds the
same prompt with its full recorded continuation in one pass and reports the
share of positions whose most likely token equals the recorded one, and
decodes the tokenizer check set again.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest as manifests
from bench.harness.checksets import read_tokenizer_file
from bench.harness.raw import float32
from bench.harness.requests import KIND_GENERATE, RequestSet, read_request_file
from bench.tools import reference
from bench.tools.reference import (
    DEFAULT_CHECKSETS,
    DEFAULT_MANIFEST,
    DEFAULT_MODELS_ROOT,
    DEFAULT_REFERENCE,
    SCHEMA,
    Record,
    ReferenceError,
    sha256_of,
    write_entries_json,
)
from bench.tools.reference.chat import ChatTemplate
from bench.tools.reference.tokenizers import TOKENIZER_CHECK_SET, load_tokenizer

RUNNER = "generation"
GENERATION_RECORD = "generation.json"
PARTIAL_RECORD = "generation.partial.jsonl"
# The shape of a prompt entry; a partial file written under another shape is discarded.
PARTIAL_LAYOUT = 2
DECODED_RECORD = "decoded.json"
EXPECTED_FILES = (GENERATION_RECORD, DECODED_RECORD)

DEFAULT_DEVICE = "mps"
DEVICES = ("mps", "cpu")
HEAD_PRECISIONS = ("float32", "bfloat16")
DEFAULT_HEAD_PRECISION = "float32"
TOP = 5
# Prompts longer than this are fed in chunks of this many tokens; the 9B
# model's linear-attention layers are chunk-sensitive, so it gets no chunking.
PREFILL_CHUNK = 2048
CHUNK_FREE_ARCHITECTURES = ("qwen3_5",)
# The check reruns this many tokens of one prompt.
CHECK_TOKENS = 32
CHECK_SCORE_TOLERANCE = 1e-2
CHECK_SELF_AGREEMENT_FLOOR = 0.95
# Headroom the load must leave, as the step's instruction fixes it.
MEMORY_HEADROOM = 8 * 2**30
MEMORY_OVERHEAD = 4 * 2**30

LIBRARIES = ("torch", "transformers", "tokenizers", "jinja2", "numpy", "safetensors")


# --- The model ------------------------------------------------------------------


class Original:
    """One generative original: tokenizer, template, model and the greedy loop."""

    def __init__(self, model: Mapping[str, Any], directory: Path, device: str, head_precision: str, log) -> None:
        import torch
        import transformers

        torch.set_grad_enabled(False)
        if device not in DEVICES:
            raise ReferenceError(f"{model['name']}: device must be one of {', '.join(DEVICES)}")
        if device == "mps" and not torch.backends.mps.is_available():
            raise ReferenceError(f"{model['name']}: the Metal device is not available to torch on this machine")
        if head_precision not in HEAD_PRECISIONS:
            raise ReferenceError(f"{model['name']}: head precision must be one of {', '.join(HEAD_PRECISIONS)}")
        self.model = model
        self.directory = directory
        self.device = device
        self.head_precision = head_precision
        self.chat = ChatTemplate(model, directory)
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        class_name = config["architectures"][0]
        cls = getattr(transformers, class_name, None)
        if cls is None:
            raise ReferenceError(f"{model['name']}: transformers {transformers.__version__} has no class {class_name}")
        if config.get("model_type") != model["architecture"]:
            raise ReferenceError(f"{model['name']}: config.json has model_type {config.get('model_type')}, the manifest says {model['architecture']}")
        log(f"{model['name']}: loading {class_name} in bfloat16 on the cpu")
        started = time.monotonic()
        self.net = cls.from_pretrained(str(directory), dtype=torch.bfloat16)
        dtypes = {str(parameter.dtype) for parameter in self.net.parameters()}
        if dtypes != {"torch.bfloat16"}:
            raise ReferenceError(f"{model['name']}: the loaded parameters have dtypes {sorted(dtypes)}, not bfloat16 alone")
        self.net.to(device)
        self.net.eval()
        self.load_seconds = time.monotonic() - started
        self.head_weight = self.net.lm_head.weight.float() if head_precision == "float32" else None
        self.end_token_ids = self._end_token_ids(config)
        self.prefill_chunk = None if model["architecture"] in CHUNK_FREE_ARCHITECTURES else PREFILL_CHUNK
        self.settings = {
            "library": "transformers",
            "class": class_name,
            "architecture": model["architecture"],
            "dtype": "bfloat16",
            "device": device,
            "computed_on": (
                "the GPU: the Metal device through torch (mps), in bfloat16, loaded on the CPU and moved parameter by parameter"
                if device == "mps" else "the CPU, in bfloat16"
            ),
            "attention": str(getattr(self.net.config, "_attn_implementation", None) or "default"),
            "prefill_chunk": self.prefill_chunk,
            "head_precision": head_precision,
            "scores": (
                "The scores are the final hidden state (bfloat16, as the model computes it) widened to float32 times the "
                "output head's weights widened to float32, kept in float32: the publisher's implementation rounds them to "
                "bfloat16, which ties the two highest scores at about one position in a hundred, and the float32 output "
                "resolves those ties instead of breaking them by id; bf16_tie_positions names them per prompt."
                if head_precision == "float32"
                else "The scores are the output head's scores as the model computes them in bfloat16, ties broken by the lowest id."
            ),
            "decoding": "greedy: the token with the highest score, the lowest id on an exact tie; never stops on an end token",
            "end_token_ids": self.end_token_ids,
            "tokenizer_class": self.chat.tokenizer_class,
            "special_tokens": self.chat.special_tokens,
            "vision_tower": "loaded with the publisher's class, never called",
        }

    def _end_token_ids(self, config: Mapping[str, Any]) -> list[int]:
        found = set()
        for source in (config, config.get("text_config") or {}, getattr(self.net, "generation_config", None)):
            value = source.get("eos_token_id") if isinstance(source, Mapping) else getattr(source, "eos_token_id", None)
            for item in (value if isinstance(value, list) else [value]):
                if isinstance(item, int):
                    found.add(item)
        eos = self.chat.tokenizer.eos_token_id
        if isinstance(eos, int):
            found.add(eos)
        return sorted(found)

    def prompt_ids(self, request) -> list[int]:
        rendered = self.chat.render([{"role": m.role, "content": m.content} for m in request.messages], request.template_vars, True)
        return self.chat.encode(rendered)

    def _forward(self, ids: Sequence[int], cache):
        import torch

        out = self.net.model(input_ids=torch.tensor([list(ids)], device=self.device), past_key_values=cache, use_cache=True)
        return out.last_hidden_state, out.past_key_values

    def _scores(self, hidden):
        """The scores of the last position of a hidden-state tensor (1, n, d), as float32."""
        import torch

        last = hidden[:, -1:, :]
        if self.head_weight is not None:
            return torch.nn.functional.linear(last.float(), self.head_weight)[0, 0]
        return self.net.lm_head(last)[0, 0].float()

    def prefill(self, ids: Sequence[int]):
        chunk = self.prefill_chunk or len(ids)
        cache, hidden = None, None
        for start in range(0, len(ids), chunk):
            hidden, cache = self._forward(ids[start:start + chunk], cache)
        return hidden, cache

    def generate(self, ids: Sequence[int], max_tokens: int) -> dict:
        """The greedy continuation with the five highest scores per position."""
        import torch

        hidden, cache = self.prefill(ids)
        continuation, top_ids, top_scores, ties = [], [], [], []
        for _ in range(max_tokens):
            scores = self._scores(hidden)
            top = torch.topk(scores, TOP)
            values = top.values.tolist()
            indices = top.indices.tolist()
            best = int(torch.argmax(scores).item())
            if best != indices[0]:
                # topk and argmax may order an exact tie differently; the rule is the lowest id.
                tied = [index for index, value in zip(indices, values) if value == values[0]]
                best = min(tied + [best]) if values[0] == scores[best].item() else indices[0]
                indices[0], values[0] = best, scores[best].item()
            if torch.tensor(values[:2]).to(torch.bfloat16).unique().numel() == 1:
                ties.append(len(continuation))
            continuation.append(best)
            top_ids.append(indices)
            top_scores.append([float32(value) for value in values])
            hidden, cache = self._forward([best], cache)
        return {
            "continuation_ids": continuation,
            "top_ids": top_ids,
            "top_scores": top_scores,
            "end_token_positions": [position for position, token in enumerate(continuation) if token in self.end_token_ids],
            "bf16_top_ties": len(ties),
            "bf16_tie_positions": ties,
        }

    def most_likely_under(self, ids: Sequence[int], continuation: Sequence[int]) -> list[int]:
        """One pass over prompt and continuation: the most likely token at
        every position of the continuation, as plan step 15 measures it."""
        import torch

        sequence = list(ids) + list(continuation)
        chunk = self.prefill_chunk or len(sequence)
        cache, pieces = None, []
        for start in range(0, len(sequence), chunk):
            hidden, cache = self._forward(sequence[start:start + chunk], cache)
            pieces.append(hidden[0])
        hidden = torch.cat(pieces, 0)
        positions = hidden[len(ids) - 1: len(sequence) - 1]
        if self.head_weight is not None:
            scores = torch.nn.functional.linear(positions.float(), self.head_weight)
        else:
            scores = self.net.lm_head(positions).float()
        return scores.argmax(-1).tolist()

    def decode(self, ids: Sequence[int]) -> str:
        return self.chat.tokenizer.decode(list(ids), skip_special_tokens=False, clean_up_tokenization_spaces=False)


# --- Memory and the partial file --------------------------------------------------


def free_memory_bytes() -> int | None:
    """What macOS reports as reclaimable: the free percentage of `memory_pressure`
    applied to the physical memory. None when either cannot be read."""
    try:
        pressure = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
        size = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    for line in pressure.splitlines():
        if "free percentage" in line and line.rstrip().endswith("%"):
            percent = int(line.rsplit(":", 1)[1].strip().rstrip("%"))
            return int(size.strip()) * percent // 100
    return None


def check_memory_headroom(model: Mapping[str, Any], files: Sequence[Mapping[str, Any]], log) -> str:
    """Stop before a load that would leave less than the headroom free."""
    weights = sum(int(entry["size"]) for entry in files if entry["path"].endswith(".safetensors"))
    free = free_memory_bytes()
    if free is None:
        note = "memory headroom not readable (memory_pressure or sysctl failed); the load was not guarded"
        log(f"{model['name']}: {note}")
        return note
    left = free - weights - MEMORY_OVERHEAD
    note = f"memory before the load: {free / 2**30:.1f} GiB reclaimable, weights {weights / 2**30:.1f} GiB, expected headroom {left / 2**30:.1f} GiB"
    log(f"{model['name']}: {note}")
    if left < MEMORY_HEADROOM:
        raise ReferenceError(
            f"{model['name']}: loading {weights / 2**30:.1f} GiB of weights would leave {left / 2**30:.1f} GiB free, "
            f"under the headroom of {MEMORY_HEADROOM / 2**30:.0f} GiB; not loaded"
        )
    return note


def partial_header(settings: Mapping[str, Any], check_set: RequestSet, chat: ChatTemplate) -> dict:
    return {
        "layout": PARTIAL_LAYOUT,
        "check_set_sha256": check_set.sha256,
        "template_sha256": sha256_of(chat.template_path),
        "tokenizer_sha256": sha256_of(chat.tokenizer_path),
        "settings": {key: settings[key] for key in ("class", "dtype", "device", "prefill_chunk", "head_precision")},
    }


def read_partial(path: Path, header: Mapping[str, Any]) -> dict[str, dict]:
    """The finished prompts of an interrupted run under the same header, by id;
    a partial file under another header is discarded."""
    if not path.is_file():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        first = json.loads(lines[0]) if lines else None
        if not isinstance(first, dict) or first.get("header") != header:
            path.unlink()
            return {}
        entries = [json.loads(line) for line in lines[1:] if line.strip()]
    except json.JSONDecodeError:
        # The run stopped inside a line; keep the complete ones.
        entries = []
        for line in lines[1:]:
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return {entry["id"]: entry for entry in entries}


def append_partial(path: Path, header: Mapping[str, Any], entry: Mapping[str, Any]) -> None:
    if not path.is_file():
        path.write_text(json.dumps({"header": header}, ensure_ascii=False) + "\n", encoding="utf-8")
    with open(path, "a", encoding="utf-8") as file:
        file.write(json.dumps(entry, ensure_ascii=False) + "\n")


# --- Records -------------------------------------------------------------------


def prompt_entry(request, ids: Sequence[int], generated: Mapping[str, Any], text: str) -> dict:
    return {
        "id": request.id,
        "prompt_tokens": len(ids),
        "continuation_tokens": len(generated["continuation_ids"]),
        "end_token_positions": list(generated["end_token_positions"]),
        "bf16_top_ties": generated["bf16_top_ties"],
        "bf16_tie_positions": list(generated["bf16_tie_positions"]),
        "prompt_ids": list(ids),
        "continuation_ids": list(generated["continuation_ids"]),
        "top_ids": [list(row) for row in generated["top_ids"]],
        "top_scores": [[float32(value) for value in row] for row in generated["top_scores"]],
        "text": text,
    }


def generation_record(original: Original, check_set: RequestSet, entries: Sequence[Mapping[str, Any]], libraries: Mapping[str, str], files, extra: Mapping[str, Any]) -> dict:
    return {
        "schema": SCHEMA,
        "kind": KIND_GENERATE,
        "model": original.model["name"],
        "check_set": {"path": check_set.source, "sha256": check_set.sha256},
        "template": {"path": str(original.chat.template_path), "sha256": sha256_of(original.chat.template_path)},
        "tokenizer": {"path": str(original.chat.tokenizer_path), "sha256": sha256_of(original.chat.tokenizer_path)},
        "producer": {
            **original.settings,
            "libraries": dict(libraries),
            "max_tokens": sorted({entry["continuation_tokens"] for entry in entries}),
            "model_files": list(files),
            **extra,
        },
        "prompts": list(entries),
    }


def decoded_record(model: Mapping[str, Any], tokenizer_path: Path, check_set) -> dict:
    from importlib.metadata import version

    tokenizer = load_tokenizer(tokenizer_path)
    texts = []
    round_trips = 0
    for text in check_set.texts:
        ids = list(tokenizer.encode(text.text, add_special_tokens=False).ids)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        round_trip = decoded == text.text
        round_trips += round_trip
        texts.append({"id": text.id, "group": text.group, "text": text.text, "ids": ids, "decoded": decoded, "round_trip": round_trip})
    return {
        "schema": SCHEMA,
        "model": model["name"],
        "check_set": {"path": check_set.source, "sha256": check_set.sha256},
        "tokenizer": {"path": str(tokenizer_path), "sha256": sha256_of(tokenizer_path)},
        "producer": {
            "library": "tokenizers",
            "version": version("tokenizers"),
            "rule": "ids of the text alone without special tokens; decoded with the file's decoder, special tokens kept",
        },
        "texts_total": len(texts),
        "texts_round_tripping": round_trips,
        "texts": texts,
    }


def auto_tokenizer_agreement(original: Original, prompts: Sequence[Sequence[int]], check_set: RequestSet) -> dict:
    """Whether AutoTokenizer's own object gives the same ids for every prompt."""
    from transformers import AutoTokenizer

    try:
        auto = AutoTokenizer.from_pretrained(str(original.directory))
    except Exception as error:
        return {"class": None, "error": f"{type(error).__name__}: {str(error)[:200]}"}
    differing = []
    for request, ids in zip(check_set.requests, prompts):
        rendered = original.chat.render([{"role": m.role, "content": m.content} for m in request.messages], request.template_vars, True)
        try:
            other = list(auto(rendered, add_special_tokens=False)["input_ids"])
        except Exception:
            other = None
        if other != list(ids):
            differing.append(request.id)
    return {"class": type(auto).__name__, "ids_agree_on_prompts": not differing, "prompts_differing": differing}


def run_model(manifest, model: Mapping[str, Any], roots: Mapping[str, Path], device: str, head_precision: str, log) -> Record:
    started = time.monotonic()
    name = model["name"]
    out = roots["reference"] / model["dir"]
    out.mkdir(parents=True, exist_ok=True)
    model_dir = reference.model_directory(manifest, model, roots["models"])
    files = reference.check_model_files(manifest, model, roots["models"])
    check_set = read_request_file(roots["checksets"] / "generation" / f"{model['dir']}.jsonl")
    if check_set.kind != KIND_GENERATE:
        raise ReferenceError(f"{name}: the check set is of kind {check_set.kind}, not a generation set")
    for request in check_set.requests:
        if request.temperature != 0:
            raise ReferenceError(f"{name}: {request.id} has temperature {request.temperature}; the reference is greedy and takes 0 only")
    tokenizer_texts = read_tokenizer_file(roots["checksets"] / TOKENIZER_CHECK_SET)
    before_model = reference.directory_listing(model_dir)
    before_home = reference.directory_listing(reference.HF_HOME) if reference.HF_HOME.exists() else set()
    memory_note = check_memory_headroom(model, files, log)

    try:
        original = Original(model, model_dir, device, head_precision, log)
    except OSError as error:
        raise ReferenceError(f"{name}: the load asked for a file that is not there: {error}") from error
    log(f"{name}: loaded in {original.load_seconds:.0f}s on {device}")
    timings = {"load_seconds": original.load_seconds}
    header = partial_header(original.settings, check_set, original.chat)
    partial_path = out / PARTIAL_RECORD
    finished = read_partial(partial_path, header)
    if finished:
        log(f"{name}: {len(finished)} prompt(s) taken up from an interrupted run")

    prompts = [original.prompt_ids(request) for request in check_set.requests]
    entries = []
    phase = time.monotonic()
    generated_seconds = 0.0
    for request, ids in zip(check_set.requests, prompts):
        if request.id in finished:
            entries.append(finished[request.id])
            continue
        prompt_started = time.monotonic()
        generated = original.generate(ids, request.max_tokens)
        entry = prompt_entry(request, ids, generated, original.decode(generated["continuation_ids"]))
        append_partial(partial_path, header, entry)
        entries.append(entry)
        seconds = time.monotonic() - prompt_started
        generated_seconds += seconds
        ends = entry["end_token_positions"]
        log(
            f"{name}: {request.id}: {len(ids)} prompt tokens, {len(entry['continuation_ids'])} generated in {seconds:.0f}s"
            + (f", first end token at {ends[0]}" if ends else ", no end token")
            + (f", {entry['bf16_top_ties']} bf16 tie(s)" if entry["bf16_top_ties"] else "")
        )
    timings["generation_seconds"] = time.monotonic() - phase
    timings["generation_seconds_this_run"] = generated_seconds

    # Determinism: the shortest prompt again for a shorter continuation.
    phase = time.monotonic()
    shortest = min(range(len(entries)), key=lambda index: (entries[index]["prompt_tokens"], entries[index]["id"]))
    repeated = original.generate(prompts[shortest], CHECK_TOKENS)
    entry = entries[shortest]
    determinism = {
        "prompt": entry["id"],
        "tokens": CHECK_TOKENS,
        "ids_identical": repeated["continuation_ids"] == entry["continuation_ids"][:CHECK_TOKENS],
        "top_ids_identical": repeated["top_ids"] == entry["top_ids"][:CHECK_TOKENS],
        "scores_identical": repeated["top_scores"] == entry["top_scores"][:CHECK_TOKENS],
    }
    timings["determinism_seconds"] = time.monotonic() - phase
    log(f"{name}: determinism on {entry['id']}, {CHECK_TOKENS} tokens repeated: ids identical {determinism['ids_identical']}, scores identical {determinism['scores_identical']}")

    agreement = auto_tokenizer_agreement(original, prompts, check_set)
    record_data = generation_record(
        original, check_set, entries, reference.library_versions(LIBRARIES), files,
        {"determinism_check": determinism, "auto_tokenizer": agreement, "memory_note": memory_note},
    )
    write_entries_json(out / GENERATION_RECORD, record_data, "prompts")
    if partial_path.is_file():
        partial_path.unlink()

    phase = time.monotonic()
    decoded = decoded_record(model, original.chat.tokenizer_path, tokenizer_texts)
    write_entries_json(out / DECODED_RECORD, decoded, "texts")
    timings["decoded_seconds"] = time.monotonic() - phase

    record = Record(
        model=name,
        runner=RUNNER,
        producer={
            "libraries": record_data["producer"]["libraries"],
            "settings": original.settings,
            "model_files": files,
            "model_directory": str(model_dir),
            "determinism_check": determinism,
            "auto_tokenizer": agreement,
            "memory_note": memory_note,
        },
    )
    record.add_file(out, GENERATION_RECORD)
    record.add_file(out, DECODED_RECORD)
    with_end = [entry["id"] for entry in entries if entry["end_token_positions"]]
    ties = sum(entry["bf16_top_ties"] for entry in entries)
    positions = sum(entry["continuation_tokens"] for entry in entries)
    record.notes.append(f"computed on {original.settings['computed_on']}")
    record.notes.append(
        f"determinism: {entry['id']} repeated for {CHECK_TOKENS} tokens gave "
        + ("identical ids, five highest ids and scores" if all(determinism[key] for key in ("ids_identical", "top_ids_identical", "scores_identical")) else f"differences: {determinism}")
    )
    record.notes.append(f"{len(entries)} prompts, {positions} positions; an end token occurs in {len(with_end)} continuation(s)" + (f": {', '.join(with_end)}" if with_end else ""))
    record.notes.append(f"the two highest scores round to the same bfloat16 value at {ties} of {positions} positions")
    record.notes.append(f"AutoTokenizer gives {agreement.get('class')}; its ids agree on every prompt: {agreement.get('ids_agree_on_prompts', agreement.get('error'))}")
    record.notes.append(f"decoding: {decoded['texts_round_tripping']} of {decoded['texts_total']} texts of the tokenizer check set round-trip")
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
    """Rerun the shortest prompt for a shorter continuation and compare; one
    pass over prompt and recorded continuation; the decoding record again."""
    name = model["name"]
    out = roots["reference"] / model["dir"]
    if not reference.is_complete(out, RUNNER, EXPECTED_FILES):
        return [f"{name}: the generation records are not complete; run make reference PART=generation"]
    recorded = json.loads((out / GENERATION_RECORD).read_text(encoding="utf-8"))
    check_set = read_request_file(roots["checksets"] / "generation" / f"{model['dir']}.jsonl")
    if recorded["check_set"]["sha256"] != check_set.sha256:
        return [f"{name}: the check set changed since the record was written"]
    model_dir = reference.model_directory(manifest, model, roots["models"])
    reference.check_model_files(manifest, model, roots["models"])
    producer = recorded["producer"]
    problems: list[str] = []

    tokenizer_texts = read_tokenizer_file(roots["checksets"] / TOKENIZER_CHECK_SET)
    old_decoded = json.loads((out / DECODED_RECORD).read_text(encoding="utf-8"))
    fresh_decoded = decoded_record(model, model_dir / model["tokenizer"]["file"], tokenizer_texts)
    if [t["decoded"] for t in fresh_decoded["texts"]] != [t["decoded"] for t in old_decoded["texts"]]:
        problems.append(f"{name}: the decoded texts differ from the record")
    else:
        log(f"{name}: {len(fresh_decoded['texts'])} texts decode as recorded")

    entry = min(recorded["prompts"], key=lambda item: (item["prompt_tokens"], item["id"]))
    request = next(item for item in check_set.requests if item.id == entry["id"])
    log(f"{name}: loading for the check on {producer['device']}")
    original = Original(model, model_dir, producer["device"], producer["head_precision"], log)
    ids = original.prompt_ids(request)
    where = f"{name} {entry['id']}"
    if ids != entry["prompt_ids"]:
        problems.append(f"{where}: the prompt ids differ from the record")
        return problems
    generated = original.generate(ids, CHECK_TOKENS)
    if generated["continuation_ids"] != entry["continuation_ids"][:CHECK_TOKENS]:
        first = next(i for i, (a, b) in enumerate(zip(generated["continuation_ids"], entry["continuation_ids"])) if a != b)
        problems.append(f"{where}: the continuation differs from the record at position {first}")
    elif generated["top_ids"] != entry["top_ids"][:CHECK_TOKENS]:
        problems.append(f"{where}: the five highest ids differ from the record")
    else:
        difference = max(
            abs(a - b) for new, old in zip(generated["top_scores"], entry["top_scores"]) for a, b in zip(new, old)
        )
        if difference > CHECK_SCORE_TOLERANCE:
            problems.append(f"{where}: the scores differ from the record by {difference:.3g}")
        log(f"{where}: {CHECK_TOKENS} tokens and their five highest ids rerun as recorded; scores differ by at most {difference:.3g}")
    most_likely = original.most_likely_under(ids, entry["continuation_ids"])
    agreeing = sum(a == b for a, b in zip(most_likely, entry["continuation_ids"]))
    share = agreeing / len(entry["continuation_ids"])
    differing = [i for i, (a, b) in enumerate(zip(most_likely, entry["continuation_ids"])) if a != b]
    log(
        f"{where}: one pass over prompt and continuation reproduces the most likely token at {agreeing} of "
        f"{len(entry['continuation_ids'])} positions"
        + (f"; first difference at position {differing[0]}" if differing else "")
    )
    if share < CHECK_SELF_AGREEMENT_FLOOR:
        problems.append(f"{where}: one pass over prompt and continuation agrees with the record at {share:.3f} of the positions only")
    return problems


# --- Command line -----------------------------------------------------------------


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench/.venv/bin/python -B -m bench.tools.reference.generation",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", help="one model, by name or directory name; default: both generative models")
    parser.add_argument("--device", choices=DEVICES, default=DEFAULT_DEVICE, help=f"where the model computes; default {DEFAULT_DEVICE}")
    parser.add_argument("--head-precision", choices=HEAD_PRECISIONS, default=DEFAULT_HEAD_PRECISION, help="the precision of the output head's scores")
    parser.add_argument("--check", action="store_true", help="rerun one prompt per complete model and compare")
    parser.add_argument("--force", action="store_true", help="write a complete model's records again")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--models-root", default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--checksets", default=DEFAULT_CHECKSETS)
    parser.add_argument("--out", default=DEFAULT_REFERENCE, help="the reference directory")
    options = parser.parse_args(arguments)

    def log(message: str) -> None:
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)

    roots = {"models": Path(options.models_root), "checksets": Path(options.checksets), "reference": Path(options.out)}
    try:
        manifest = reference.load_manifest(options.manifest)
        models = reference.select_models(manifest, options.model, manifests.PART_GENERATION)
    except Exception as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    models = [model for model in models if manifests.part_of(model) == manifests.PART_GENERATION]
    if not models:
        print("FAILED  no generative model selected", file=sys.stderr)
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
                log(f"{model['name']}: generation records complete, skipped")
                continue
            record = run_model(manifest, model, roots, options.device, options.head_precision, log)
            log(f"{model['name']}: written in {record.timings['total_seconds']:.0f}s")
            for note in record.notes:
                log(f"  {note}")
        except ReferenceError as error:
            failures += 1
            print(f"FAILED  {error}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
