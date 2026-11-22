"""Closeness of a configuration's results to the reference: the figures, the
verdict and the closeness record.

    python3 -m bench.harness.closeness --check <file or directory> ...

The figures are those of points 2 to 5 of the procedure in the report
`261109-1831-request-sets-and-comparison-protocol.md`, `### (e) Measuring
closeness`; the thresholds are the spec's C7. `measure` takes the reference's
raw results (`bench/reference/<model>/closeness.json`, step 10) and a
configuration's raw results in the same format (`bench/harness/raw.py`) and
returns the figures with the verdict; `closeness_record` lays the record out,
`write` checks and writes it, and `--check` reads records back, checks them
and compares each record's check-set hash with the one
`bench/checksets/FROZEN.sha256` holds for that model's file.

Which texts count
-----------------

A text or pair enters the figures when the reference answered it in full
(state `ok`). A text the reference did not answer in full, which is the text
over the limit (`shortened`, `refused` or `failed`), stays out of the figures
and is listed under `excluded` with what the reference and the configuration
did with it. A text the reference answered and the configuration did not
(`refused` or `failed`; a `shortened` answer is an answer) counts as failing
its criterion and is listed under `unanswered`: for embeddings it fails the
0.999 bar, for token labels all its tokens count as differing, for pairs its
label counts as differing and its probabilities stay out of the mean.

Figures per kind
----------------

    embed          cosine similarity with the reference vector per text: the
                   minimum, the first percentile and the mean over the compared
                   texts, and whether every text reaches the bar. The first
                   percentile is the value at index ceil(n / 100) - 1 of the
                   ascending cosines, at least 0: for 224 texts the third lowest
    label_tokens   the share of identical labels over all tokens of the
                   compared texts. Labels are compared by index where the
                   configuration's token ids equal the reference's; a text whose
                   ids differ counts with all its tokens as differing and is
                   listed under `ids_differ`
    label_pairs    the share of pairs with the identical label, and the mean
                   absolute difference of the class probabilities over the
                   compared pairs and their classes
    generate       the share of positions whose most likely token equals the
                   original's, the share where it is among the original's five
                   highest, and per prompt the first position that differs.
                   The verdict is `pass` when the first share is at least the
                   model's bar, `closeness_generation` (plan step 54).
                   `read_generation_reference` reads the
                   record step 11 wrote (`bench/reference/<model>/generation.json`,
                   the layout of `bench/tools/reference/generation.py`), and
                   `generation_measurement` takes the parsed reference with
                   what `Adapter.most_likely_tokens` returned

Reference tie positions of generated text
-----------------------------------------

The reference's scores were computed in float32 over the bf16 hidden state;
the publisher's own implementation rounds them to bf16, which ties the two
highest scores at about one position in a hundred, and the record lists
those positions per prompt (`bf16_tie_positions`). The figures treat such a
position like every other: the configuration's token is compared with the
token the reference resolved in float32. The record states the treatment
(`tie_treatment`) and carries, beside the shares, the number of tie
positions, the number of them where the configuration differs, and the
share of equal tokens outside them, so that a reader can set a difference
at a tie apart from one elsewhere.

The configuration's tokens of generated text
--------------------------------------------

`bench/harness/raw.py` has no shape for generated text, so the tokens a
configuration returned are stored by `write_generation_tokens` under
`build/closeness-raw/<model directory>/`, one JSON object: `schema`, `kind`
`generate`, `model`, `check_set` and `reference` (path and SHA-256),
`producer` (project, configuration, version, settings) and `prompts`, one
entry per check prompt with `id`, `prompt_tokens`, `continuation_tokens`
and `most_likely`, the token the configuration puts after every position of
the prompt followed by the continuation. The closeness record points to the
file with its hash under `raw_results`.

Thresholds (spec C7, proposals): every cosine at least 0.999; identical
token labels for at least 99.9 percent of the tokens; identical pair labels
for at least 99.5 percent of the pairs and a mean absolute probability
difference of at most 0.01. Generated text: an equal share of the most
likely next token at least the model's bar, which `closeness_generation`
holds per model (the user's ruling 3.1 of 2026-11-12), a share equal to the
bar passing; the record's `thresholds` carry the bar.

Records of generated text written before plan step 54 carry empty
`thresholds` and the verdict `none`; they are not rewritten and are read as
they stand. The two forms are told apart by the thresholds alone: empty
thresholds go with the verdict `none`, the model's bar with the verdict its
figures give. The harness writes the first form no more.

The record
----------

One JSON file per measured configuration,
`bench/results/closeness/<model directory>/<session id>-<project>-<configuration>.json`.
It names the model, the project and the configuration it speaks for, and under
`measured_through` the project and candidate it was measured through; the two
differ only where a candidate stands in for Ollama. `status` is `measured`,
or `not_measurable` with `reason` and no figures. A measured record carries the
project version, the settings and the model files; the check set, the
reference record and the stored raw results, each with path and SHA-256; the
kind with its figures, the excluded and unanswered texts, the thresholds, the
verdict and the flag `verdict_does_not_decide_participation`, true for a
project taken as ax-k2-1 runs it whatever the figure (ONNX Runtime, Ollama).

From plan step 30 on (plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`) a
record carries `machine`, the identity block of the machine it was measured
on (`machine.Identity`: `id`, `chip`, `memory_bytes`, `chip_class`), because
each machine has its own closeness records (spec, measurement protocol step
11; C7.1). A record without it was written on the M2 Max, by the legacy rule
of `records.machine_of`, and is read as it stands.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import closeness_generation, records
from bench.harness.frozen import sha256_of
from bench.harness.raw import (
    ANSWERED_STATES,
    STATE_OK,
    EmbedResult,
    PairLabelsResult,
    RawResults,
    Result,
    TokenLabelsResult,
    check_against,
)
from bench.harness.requests import (
    ENCODER_KINDS,
    KIND_EMBED,
    KIND_GENERATE,
    KIND_LABEL_PAIRS,
    KIND_LABEL_TOKENS,
    RequestSet,
)

SCHEMA = 1

STATUS_MEASURED = "measured"
STATUS_NOT_MEASURABLE = "not_measurable"
STATUSES = (STATUS_MEASURED, STATUS_NOT_MEASURABLE)

VERDICT_PASS = "pass"
VERDICT_FAIL = "fail"
VERDICT_NONE = "none"
VERDICTS = (VERDICT_PASS, VERDICT_FAIL, VERDICT_NONE)

KINDS = ENCODER_KINDS + (KIND_GENERATE,)
# The kinds whose figures decide a verdict: every kind since plan step 54.
KINDS_WITH_VERDICT = ENCODER_KINDS + (KIND_GENERATE,)

# The thresholds of the encoder kinds. Generated text's bar is the model's
# (`closeness_generation.thresholds_of`); its entry here is the empty form of
# the records written before plan step 54 (module header).
THRESHOLDS: Mapping[str, Mapping[str, float]] = {
    KIND_EMBED: {"cosine_minimum": 0.999},
    KIND_LABEL_TOKENS: {"identical_share_minimum": 0.999},
    KIND_LABEL_PAIRS: {
        "identical_share_minimum": 0.995,
        "mean_absolute_probability_difference_maximum": 0.01,
    },
    KIND_GENERATE: {},
}

# The note a record carries when its verdict does not decide participation.
PARTICIPATION_NOTE = "the configuration is taken as ax-k2-1 runs it whatever the figure"

# How a reference tie position enters the figures of generated text.
TIE_TREATMENT = (
    "a position where the reference's two highest scores round to the same bfloat16 value "
    "(bf16_tie_positions) counts like every other position: the configuration's token is compared "
    "with the token the reference resolved in float32; the counts of such positions and of those "
    "where the configuration differs stand beside the shares, with the equal share outside them"
)

GENERATION_REFERENCE_SCHEMA = 1
GENERATION_TOKENS_SCHEMA = 1
TOP_SCORES = 5

CONFIGURATION_NAME = re.compile(r"[a-z0-9._-]+")

_FROZEN_LINE = re.compile(r"([0-9a-f]{64}) [ *](.+)")


class ClosenessError(ValueError):
    """The results cannot be measured, or a record breaks the layout."""


@dataclass(frozen=True)
class Measurement:
    kind: str
    figures: Mapping[str, Any]
    # Positions the reference did not answer in full, each with both states.
    excluded: tuple[dict, ...]
    # Positions the reference answered and the configuration did not.
    unanswered: tuple[dict, ...]
    thresholds: Mapping[str, float]
    verdict: str


@dataclass(frozen=True)
class GenerationReference:
    """One check prompt of the reference record of step 11, as
    `read_generation_reference` hands it over: the length of the prompt in
    token ids, per continuation position the original's most likely token
    and its five highest-scoring tokens, the ids of the prompt and of the
    continuation (`sequence` is what the configuration is fed), and the
    positions where the publisher's bf16 rounding would have tied."""

    prompt_id: str
    prompt_length: int
    most_likely: tuple[int, ...]
    top_five: tuple[tuple[int, ...], ...]
    prompt_ids: tuple[int, ...] = ()
    continuation_ids: tuple[int, ...] = ()
    tie_positions: tuple[int, ...] = ()

    @property
    def sequence(self) -> tuple[int, ...]:
        return self.prompt_ids + self.continuation_ids


def read_generation_reference(path: str | Path) -> tuple[GenerationReference, ...]:
    """Read the record step 11 wrote for a generative model and hand over one
    `GenerationReference` per check prompt. Raises `ClosenessError` when the
    file breaks the layout `bench/tools/reference/generation.py` states."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ClosenessError(f"{path}: not a JSON file: {error}") from error
    found = generation_reference_problems(data)
    if found:
        raise ClosenessError(f"{path}: " + "; ".join(found))
    prompts = []
    for entry in data["prompts"]:
        continuation = tuple(entry["continuation_ids"])
        prompts.append(
            GenerationReference(
                prompt_id=entry["id"],
                prompt_length=len(entry["prompt_ids"]),
                most_likely=continuation,
                top_five=tuple(tuple(row) for row in entry["top_ids"]),
                prompt_ids=tuple(entry["prompt_ids"]),
                continuation_ids=continuation,
                tie_positions=tuple(entry["bf16_tie_positions"]),
            )
        )
    return tuple(prompts)


def generation_reference_problems(data: Any) -> list[str]:
    """Name everything in which a reference record of generated text departs
    from its layout: the header keys, and per prompt the ids of prompt and
    continuation, the five highest tokens at every continuation position
    (among which the continuation's token stands) and the tie positions."""
    if not isinstance(data, dict):
        return ["the record is not a JSON object"]
    found: list[str] = []
    if data.get("schema") != GENERATION_REFERENCE_SCHEMA:
        found.append(f"schema is not {GENERATION_REFERENCE_SCHEMA}")
    if data.get("kind") != KIND_GENERATE:
        found.append(f"kind is {data.get('kind')!r}, not {KIND_GENERATE}")
    _text(data, "model", found)
    for key in ("check_set", "template", "tokenizer"):
        _file_reference(data.get(key), key, found)
    prompts = data.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        found.append("prompts is not a non-empty list")
        return found
    seen: set[str] = set()
    for number, entry in enumerate(prompts):
        where = f"prompts[{number}]"
        if not isinstance(entry, dict):
            found.append(f"{where} is not an object")
            continue
        prompt_id = entry.get("id")
        if not isinstance(prompt_id, str) or not prompt_id:
            found.append(f"{where}.id is not a non-empty string")
        elif prompt_id in seen:
            found.append(f"{where}.id {prompt_id} is listed twice")
        else:
            seen.add(prompt_id)
        prompt_ids = entry.get("prompt_ids")
        continuation = entry.get("continuation_ids")
        if not _ids(prompt_ids):
            found.append(f"{where}.prompt_ids is not a non-empty list of integers")
        elif entry.get("prompt_tokens") != len(prompt_ids):
            found.append(f"{where}.prompt_tokens does not count prompt_ids")
        if not _ids(continuation):
            found.append(f"{where}.continuation_ids is not a non-empty list of integers")
            continue
        if entry.get("continuation_tokens") != len(continuation):
            found.append(f"{where}.continuation_tokens does not count continuation_ids")
        top_ids = entry.get("top_ids")
        if not isinstance(top_ids, list) or len(top_ids) != len(continuation):
            found.append(f"{where}.top_ids does not hold one list per continuation position")
        else:
            for position, (row, token) in enumerate(zip(top_ids, continuation)):
                if not _ids(row) or len(row) != TOP_SCORES:
                    found.append(f"{where}.top_ids[{position}] is not a list of {TOP_SCORES} integers")
                elif token not in row:
                    found.append(f"{where}.top_ids[{position}] does not hold the continuation's token {token}")
        scores = entry.get("top_scores")
        if not isinstance(scores, list) or len(scores) != len(continuation):
            found.append(f"{where}.top_scores does not hold one list per continuation position")
        ties = entry.get("bf16_tie_positions")
        if not isinstance(ties, list) or not all(type(p) is int and 0 <= p < len(continuation) for p in ties):
            found.append(f"{where}.bf16_tie_positions is not a list of continuation positions")
        elif entry.get("bf16_top_ties") != len(ties):
            found.append(f"{where}.bf16_top_ties does not count bf16_tie_positions")
    return found


def _ids(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(type(item) is int and item >= 0 for item in value)


# --- Figures -------------------------------------------------------------------


def measure(reference: RawResults, results: RawResults, check_set: RequestSet) -> Measurement:
    """The figures and the verdict of a configuration's results against the
    reference, both over the given check set. Raises `ClosenessError` when
    either file does not fit the check set."""
    for name, raw in (("the reference", reference), ("the configuration's results", results)):
        found = check_against(raw, check_set)
        if found:
            raise ClosenessError(f"{name} do not fit the check set: " + "; ".join(found))
    kind = check_set.kind
    if kind not in ENCODER_KINDS:
        raise ClosenessError(f"measure takes the three encoder kinds, not {kind}")

    excluded: list[dict] = []
    unanswered: list[dict] = []
    compared: list[tuple[Result, Result]] = []
    for expected, actual in zip(reference.results, results.results):
        if expected.state != STATE_OK:
            excluded.append(_position(expected, actual))
        elif actual.state not in ANSWERED_STATES:
            unanswered.append(_position(expected, actual))
        else:
            compared.append((expected, actual))

    if kind == KIND_EMBED:
        figures, verdict = _embed_figures(compared, unanswered)
    elif kind == KIND_LABEL_TOKENS:
        figures, verdict = _token_label_figures(compared, unanswered)
    else:
        figures, verdict = _pair_label_figures(compared, unanswered)
    return Measurement(
        kind=kind,
        figures=figures,
        excluded=tuple(excluded),
        unanswered=tuple(unanswered),
        thresholds=THRESHOLDS[kind],
        verdict=verdict,
    )


def _position(expected: Result, actual: Result) -> dict:
    entry = {
        "request": expected.request,
        "index": expected.index,
        "reference_state": expected.state,
        "reference_note": expected.note,
        "configuration_state": actual.state,
        "configuration_note": actual.note,
    }
    if isinstance(expected, TokenLabelsResult) and expected.labels is not None:
        # An unanswered text counts with all its tokens as differing.
        entry["reference_tokens"] = len(expected.labels)
    return entry


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ClosenessError(f"vectors of {len(a)} and {len(b)} numbers cannot be compared")
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        raise ClosenessError("a zero vector has no cosine similarity")
    return dot / (norm_a * norm_b)


def first_percentile(values: Sequence[float]) -> float:
    ascending = sorted(values)
    return ascending[max(0, math.ceil(len(ascending) / 100) - 1)]


def _embed_figures(compared: list[tuple[Result, Result]], unanswered: list[dict]) -> tuple[dict, str]:
    threshold = THRESHOLDS[KIND_EMBED]["cosine_minimum"]
    cosines = []
    for expected, actual in compared:
        assert isinstance(expected, EmbedResult) and isinstance(actual, EmbedResult)
        assert expected.vector is not None and actual.vector is not None
        cosines.append(cosine(expected.vector, actual.vector))
    below = sum(1 for value in cosines if value < threshold)
    every = bool(cosines) and below == 0 and not unanswered
    figures = {
        "texts_compared": len(cosines),
        "texts_unanswered": len(unanswered),
        "cosine_minimum": min(cosines) if cosines else None,
        "cosine_first_percentile": first_percentile(cosines) if cosines else None,
        "cosine_mean": sum(cosines) / len(cosines) if cosines else None,
        "texts_below_threshold": below,
        "every_text_reaches_threshold": every,
    }
    return figures, VERDICT_PASS if every else VERDICT_FAIL


def _token_label_figures(compared: list[tuple[Result, Result]], unanswered: list[dict]) -> tuple[dict, str]:
    threshold = THRESHOLDS[KIND_LABEL_TOKENS]["identical_share_minimum"]
    total = identical = 0
    ids_differ: list[dict] = []
    for expected, actual in compared:
        assert isinstance(expected, TokenLabelsResult) and isinstance(actual, TokenLabelsResult)
        assert expected.ids is not None and expected.labels is not None
        assert actual.ids is not None and actual.labels is not None
        total += len(expected.labels)
        if actual.ids != expected.ids:
            ids_differ.append(
                {
                    "request": expected.request,
                    "index": expected.index,
                    "reference_tokens": len(expected.ids),
                    "configuration_tokens": len(actual.ids),
                }
            )
            continue
        identical += sum(1 for a, b in zip(expected.labels, actual.labels) if a == b)
    for position in unanswered:
        total += position["reference_tokens"]
    share = identical / total if total else None
    passed = share is not None and share >= threshold
    figures = {
        "texts_compared": len(compared),
        "texts_unanswered": len(unanswered),
        "tokens_total": total,
        "tokens_identical": identical,
        "identical_share": share,
        "ids_differ": ids_differ,
    }
    return figures, VERDICT_PASS if passed else VERDICT_FAIL


def _pair_label_figures(compared: list[tuple[Result, Result]], unanswered: list[dict]) -> tuple[dict, str]:
    thresholds = THRESHOLDS[KIND_LABEL_PAIRS]
    identical = 0
    differences: list[float] = []
    for expected, actual in compared:
        assert isinstance(expected, PairLabelsResult) and isinstance(actual, PairLabelsResult)
        assert expected.probabilities is not None and actual.probabilities is not None
        if len(expected.probabilities) != len(actual.probabilities):
            raise ClosenessError(
                f"{expected.request}[{expected.index}]: {len(actual.probabilities)} class probabilities "
                f"against {len(expected.probabilities)} in the reference"
            )
        if expected.label == actual.label:
            identical += 1
        differences.extend(abs(a - b) for a, b in zip(expected.probabilities, actual.probabilities))
    total = len(compared) + len(unanswered)
    share = identical / total if total else None
    mean_difference = sum(differences) / len(differences) if differences else None
    passed = (
        share is not None
        and share >= thresholds["identical_share_minimum"]
        and mean_difference is not None
        and mean_difference <= thresholds["mean_absolute_probability_difference_maximum"]
        and not unanswered
    )
    figures = {
        "pairs_compared": len(compared),
        "pairs_unanswered": len(unanswered),
        "pairs_identical": identical,
        "identical_share": share,
        "mean_absolute_probability_difference": mean_difference,
    }
    return figures, VERDICT_PASS if passed else VERDICT_FAIL


def generation_measurement(
    reference: Sequence[GenerationReference], tokens: Sequence[Sequence[int]], *, model: str
) -> Measurement:
    """The three figures for generated text and the verdict against the bar
    of `model`. `tokens` holds per prompt what `Adapter.most_likely_tokens`
    returned for the prompt ids followed by the continuation: one token per
    id of the sequence, the entry at `i` being the token the configuration
    puts after `sequence[:i + 1]`. The entries that stand for the
    continuation are those from `prompt_length - 1` on, as many as the
    continuation has positions. Raises `ClosenessError` for a model without a
    bar."""
    try:
        bar = closeness_generation.bar_of(model)
    except closeness_generation.NoBarError as error:
        raise ClosenessError(str(error)) from error
    if len(reference) != len(tokens):
        raise ClosenessError(f"{len(tokens)} token sequences for {len(reference)} prompts")
    positions = equal = in_top_five = ties = ties_differing = 0
    per_prompt = []
    for prompt, sequence in zip(reference, tokens):
        count = len(prompt.most_likely)
        if len(prompt.top_five) != count:
            raise ClosenessError(f"{prompt.prompt_id}: {len(prompt.top_five)} top-five lists for {count} positions")
        start = prompt.prompt_length - 1
        if start < 0 or len(sequence) < start + count:
            raise ClosenessError(
                f"{prompt.prompt_id}: {len(sequence)} tokens cannot cover a prompt of "
                f"{prompt.prompt_length} and a continuation of {count}"
            )
        predicted = list(sequence[start : start + count])
        tied = set(prompt.tie_positions)
        first_difference = None
        prompt_ties_differing = 0
        for index, (expected, actual) in enumerate(zip(prompt.most_likely, predicted)):
            positions += 1
            if actual == expected:
                equal += 1
            else:
                if first_difference is None:
                    first_difference = index
                if index in tied:
                    prompt_ties_differing += 1
            if actual in prompt.top_five[index]:
                in_top_five += 1
        ties += len(tied)
        ties_differing += prompt_ties_differing
        per_prompt.append(
            {
                "id": prompt.prompt_id,
                "positions": count,
                "first_differing_position": first_difference,
                "tie_positions": len(tied),
                "tie_positions_differing": prompt_ties_differing,
            }
        )
    outside = positions - ties
    figures = {
        "positions": positions,
        "most_likely_equal_share": equal / positions if positions else None,
        "most_likely_in_top_five_share": in_top_five / positions if positions else None,
        "prompts": per_prompt,
        "tie_positions": ties,
        "tie_positions_differing": ties_differing,
        "most_likely_equal_share_outside_ties": (equal - (ties - ties_differing)) / outside if outside else None,
        "tie_treatment": TIE_TREATMENT,
    }
    share = figures[closeness_generation.SHARE_FIGURE]
    passed = share is not None and closeness_generation.passes(share, bar)
    return Measurement(
        kind=KIND_GENERATE,
        figures=figures,
        excluded=(),
        unanswered=(),
        thresholds=closeness_generation.thresholds_of(model),
        verdict=VERDICT_PASS if passed else VERDICT_FAIL,
    )


def generation_tokens_record(
    *,
    model: str,
    check_set: Mapping[str, str],
    reference: Mapping[str, str],
    producer: Mapping[str, Any],
    prompts: Sequence[GenerationReference],
    tokens: Sequence[Sequence[int]],
) -> dict:
    """The tokens a configuration returned for the check prompts, in the
    layout the module header states. Raises `ClosenessError` when the tokens
    do not match the prompts."""
    if len(prompts) != len(tokens):
        raise ClosenessError(f"{len(tokens)} token sequences for {len(prompts)} prompts")
    entries = []
    for prompt, sequence in zip(prompts, tokens):
        if len(sequence) != len(prompt.sequence):
            raise ClosenessError(
                f"{prompt.prompt_id}: {len(sequence)} tokens for a sequence of {len(prompt.sequence)} ids"
            )
        if not all(type(token) is int for token in sequence):
            raise ClosenessError(f"{prompt.prompt_id}: the tokens are not all integers")
        entries.append(
            {
                "id": prompt.prompt_id,
                "prompt_tokens": prompt.prompt_length,
                "continuation_tokens": len(prompt.continuation_ids),
                "most_likely": list(sequence),
            }
        )
    return {
        "schema": GENERATION_TOKENS_SCHEMA,
        "kind": KIND_GENERATE,
        "model": model,
        "check_set": dict(check_set),
        "reference": dict(reference),
        "producer": dict(producer),
        "prompts": entries,
    }


def write_generation_tokens(path: str | Path, record: Mapping[str, Any]) -> None:
    """Write a record of `generation_tokens_record`, one prompt per line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {key: value for key, value in record.items() if key != "prompts"}
    text = json.dumps(header, ensure_ascii=False, allow_nan=False)
    lines = [json.dumps(entry, ensure_ascii=False, allow_nan=False) for entry in record["prompts"]]
    body = text[:-1] + ', "prompts": [\n' + ",\n".join(lines) + "\n]}\n"
    path.write_text(body, encoding="utf-8", newline="\n")


# --- The record -----------------------------------------------------------------


def file_reference(path: str | Path) -> dict:
    """`{"path", "sha256"}` of a file, the path as given."""
    return {"path": str(path), "sha256": sha256_of(path)}


def closeness_record(
    *,
    model: str,
    project: str,
    configuration: str,
    measured_through_project: str,
    measured_through_candidate: str,
    kind: str,
    session_id: str,
    date: str,
    check_set: Mapping[str, str],
    verdict_does_not_decide_participation: bool,
    reason: str | None = None,
    project_version: str | None = None,
    settings: Mapping[str, Any] | None = None,
    model_files: Sequence[Mapping[str, str]] | None = None,
    reference: Mapping[str, str] | None = None,
    raw_results: Mapping[str, str] | None = None,
    measurement: Measurement | None = None,
    machine: Mapping[str, Any] | None = None,
) -> dict:
    """A measured record when `measurement` is given, a `not_measurable` one
    with `reason` otherwise. `machine` is the identity block of the machine
    the record is measured on; the harness always passes it (module header)."""
    measured = measurement is not None
    if measured == (reason is not None):
        raise ClosenessError("a record carries a measurement or a reason, not both and not neither")
    record = {
        "schema": SCHEMA,
        "status": STATUS_MEASURED if measured else STATUS_NOT_MEASURABLE,
        "model": model,
        "project": project,
        "configuration": configuration,
        "measured_through": {"project": measured_through_project, "candidate": measured_through_candidate},
        "kind": kind,
        "date": date,
        "session": {"id": session_id},
        "check_set": dict(check_set),
        "reason": reason,
        "project_version": project_version,
        "settings": None if settings is None else dict(settings),
        "model_files": None if model_files is None else [dict(file) for file in model_files],
        "reference": None if reference is None else dict(reference),
        "raw_results": None if raw_results is None else dict(raw_results),
        "figures": None if measurement is None else dict(measurement.figures),
        "excluded": None if measurement is None else [dict(entry) for entry in measurement.excluded],
        "unanswered": None if measurement is None else [dict(entry) for entry in measurement.unanswered],
        "thresholds": None if measurement is None else dict(measurement.thresholds),
        "verdict": None if measurement is None else measurement.verdict,
        "verdict_does_not_decide_participation": verdict_does_not_decide_participation,
        "note": PARTICIPATION_NOTE if verdict_does_not_decide_participation else None,
    }
    if machine is not None:
        record["machine"] = dict(machine)
    return record


def problems(record: Any) -> list[str]:
    """Name everything in which `record` departs from the layout."""
    if not isinstance(record, dict):
        return ["the record is not a JSON object"]
    found: list[str] = []
    if record.get("schema") != SCHEMA:
        found.append(f"schema is not {SCHEMA}")
    status = record.get("status")
    if status not in STATUSES:
        found.append(f"status is {status!r}, not one of {', '.join(STATUSES)}")
        return found
    for key in ("model", "project", "date"):
        _text(record, key, found)
    configuration = record.get("configuration")
    if not isinstance(configuration, str) or not CONFIGURATION_NAME.fullmatch(configuration):
        found.append("configuration is not a name of lower-case letters, digits, dots, underscores and hyphens")
    through = record.get("measured_through")
    if not isinstance(through, dict) or not isinstance(through.get("project"), str) or not through.get("project"):
        found.append("measured_through names no project")
    elif not isinstance(through.get("candidate"), str) or not through["candidate"]:
        found.append("measured_through names no candidate")
    kind = record.get("kind")
    if kind not in KINDS:
        found.append(f"kind is {kind!r}, not one of {', '.join(KINDS)}")
    session = record.get("session")
    if not isinstance(session, dict) or not isinstance(session.get("id"), str) or not session["id"]:
        found.append("session.id is missing")
    _file_reference(record.get("check_set"), "check_set", found)
    if type(record.get("verdict_does_not_decide_participation")) is not bool:
        found.append("verdict_does_not_decide_participation is not true or false")
    expected_note = PARTICIPATION_NOTE if record.get("verdict_does_not_decide_participation") else None
    if record.get("note") != expected_note:
        found.append("note does not match verdict_does_not_decide_participation")
    for key in _RECORD_KEYS:
        if key not in record:
            found.append(f"{key} is missing")
    found.extend(records.machine_problems(record.get("machine")))

    if status == STATUS_NOT_MEASURABLE:
        _text(record, "reason", found)
        for key in _MEASURED_KEYS:
            if record.get(key) is not None:
                found.append(f"{key} is not null on a not_measurable record")
        return found

    if record.get("reason") is not None:
        found.append("reason is not null on a measured record")
    _text(record, "project_version", found)
    if not isinstance(record.get("settings"), dict):
        found.append("settings is not an object")
    model_files = record.get("model_files")
    if not isinstance(model_files, list) or not model_files:
        found.append("model_files is not a non-empty list")
    else:
        for index, file in enumerate(model_files):
            _file_reference(file, f"model_files[{index}]", found)
    _file_reference(record.get("reference"), "reference", found)
    _file_reference(record.get("raw_results"), "raw_results", found)
    if not isinstance(record.get("figures"), dict):
        found.append("figures is not an object")
    for key in ("excluded", "unanswered"):
        if not isinstance(record.get(key), list):
            found.append(f"{key} is not a list")
    before_verdict = _written_before_verdict(record)
    thresholds = None
    if kind in KINDS:
        try:
            thresholds = _thresholds_of(kind, record.get("model"), before_verdict)
        except closeness_generation.NoBarError as error:
            found.append(str(error))
        else:
            if record.get("thresholds") != thresholds:
                found.append(f"thresholds are not those of the kind {kind}" + (f" for {record.get('model')}" if kind == KIND_GENERATE else ""))
    verdict = record.get("verdict")
    if verdict not in VERDICTS:
        found.append(f"verdict is {verdict!r}, not one of {', '.join(VERDICTS)}")
    elif kind in KINDS and (verdict == VERDICT_NONE) != before_verdict:
        found.append(f"the verdict {verdict} does not fit the kind {kind} with these thresholds")
    if kind in KINDS and thresholds is not None and isinstance(record.get("figures"), dict):
        found.extend(_figure_problems(kind, record["figures"], record.get("verdict"), thresholds, before_verdict))
    return found


def _written_before_verdict(record: Mapping[str, Any]) -> bool:
    """A record of generated text in the form written before plan step 54:
    empty thresholds, which go with the verdict `none` (module header)."""
    return record.get("kind") == KIND_GENERATE and record.get("thresholds") == THRESHOLDS[KIND_GENERATE]


def _thresholds_of(kind: str, model: Any, before_verdict: bool) -> Mapping[str, float]:
    """The thresholds a measured record of `kind` and `model` carries. Raises
    `closeness_generation.NoBarError` for generated text of a model without a
    bar."""
    if kind != KIND_GENERATE or before_verdict:
        return THRESHOLDS[kind]
    return closeness_generation.thresholds_of(str(model))


_RECORD_KEYS = (
    "schema", "status", "model", "project", "configuration", "measured_through", "kind", "date",
    "session", "check_set", "reason", "project_version", "settings", "model_files", "reference",
    "raw_results", "figures", "excluded", "unanswered", "thresholds", "verdict",
    "verdict_does_not_decide_participation", "note",
)
_MEASURED_KEYS = (
    "project_version", "settings", "model_files", "reference", "raw_results", "figures",
    "excluded", "unanswered", "thresholds", "verdict",
)
_FIGURE_KEYS = {
    KIND_EMBED: (
        "texts_compared", "texts_unanswered", "cosine_minimum", "cosine_first_percentile",
        "cosine_mean", "texts_below_threshold", "every_text_reaches_threshold",
    ),
    KIND_LABEL_TOKENS: ("texts_compared", "texts_unanswered", "tokens_total", "tokens_identical", "identical_share", "ids_differ"),
    KIND_LABEL_PAIRS: ("pairs_compared", "pairs_unanswered", "pairs_identical", "identical_share", "mean_absolute_probability_difference"),
    KIND_GENERATE: (
        "positions", "most_likely_equal_share", "most_likely_in_top_five_share", "prompts",
        "tie_positions", "tie_positions_differing", "most_likely_equal_share_outside_ties", "tie_treatment",
    ),
}


def _figure_problems(
    kind: str, figures: Mapping[str, Any], verdict: Any, thresholds: Mapping[str, float], before_verdict: bool
) -> list[str]:
    """The figures carry the keys of their kind, and the verdict is the one
    the figures give under the thresholds."""
    found = [f"figures.{key} is missing" for key in _FIGURE_KEYS[kind] if key not in figures]
    if found:
        return found
    expected = None
    if kind == KIND_EMBED:
        expected = VERDICT_PASS if figures["every_text_reaches_threshold"] is True else VERDICT_FAIL
    elif kind == KIND_LABEL_TOKENS:
        share = figures["identical_share"]
        expected = VERDICT_PASS if _is_number(share) and share >= thresholds["identical_share_minimum"] else VERDICT_FAIL
    elif kind == KIND_LABEL_PAIRS:
        share, difference = figures["identical_share"], figures["mean_absolute_probability_difference"]
        expected = (
            VERDICT_PASS
            if _is_number(share)
            and share >= thresholds["identical_share_minimum"]
            and _is_number(difference)
            and difference <= thresholds["mean_absolute_probability_difference_maximum"]
            and figures["pairs_unanswered"] == 0
            else VERDICT_FAIL
        )
    elif before_verdict:
        expected = VERDICT_NONE
    else:
        share = figures[closeness_generation.SHARE_FIGURE]
        expected = (
            VERDICT_PASS
            if _is_number(share) and closeness_generation.passes(share, thresholds[closeness_generation.THRESHOLD_KEY])
            else VERDICT_FAIL
        )
    if verdict in VERDICTS and verdict != expected:
        found.append(f"the verdict is {verdict}, the figures give {expected}")
    return found


def _text(record: Mapping, key: str, found: list[str]) -> None:
    if not isinstance(record.get(key), str) or not record[key]:
        found.append(f"{key} is not a non-empty string")


def _file_reference(value: Any, where: str, found: list[str]) -> None:
    if (
        not isinstance(value, dict)
        or not isinstance(value.get("path"), str)
        or not value["path"]
        or not isinstance(value.get("sha256"), str)
        or not re.fullmatch(r"[0-9a-f]{64}", value["sha256"])
    ):
        found.append(f"{where} is not an object with path and a 64-digit sha256")


def _is_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def check(record: Any) -> None:
    found = problems(record)
    if found:
        raise ClosenessError("; ".join(found))


def record_name(record: Mapping[str, Any]) -> str:
    return f"{record['session']['id']}-{record['project']}-{record['configuration']}.json"


def write(record: Mapping[str, Any], directory: str | Path) -> Path:
    """Check the record and write it. An existing file is never overwritten."""
    check(record)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / record_name(record)
    text = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    with open(path, "x", encoding="utf-8", newline="\n") as file:
        file.write(text)
    return path


def read(path: str | Path) -> dict:
    """Read one closeness record and check it."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ClosenessError(f"{path}: not a JSON file: {error}") from error
    found = problems(record)
    if found:
        raise ClosenessError(f"{path}: " + "; ".join(found))
    return record


# --- The frozen check set --------------------------------------------------------


def frozen_hashes(frozen_file: str | Path) -> dict[str, str]:
    """The hashes `FROZEN.sha256` records, keyed by the path it names."""
    hashes: dict[str, str] = {}
    for number, line in enumerate(Path(frozen_file).read_text(encoding="utf-8").splitlines(), start=1):
        match = _FROZEN_LINE.fullmatch(line)
        if match is None:
            raise ClosenessError(f"{frozen_file}:{number}: not a line of shasum -a 256")
        hashes[match.group(2)] = match.group(1)
    return hashes


def frozen_problems(record: Mapping[str, Any], frozen: Mapping[str, str]) -> list[str]:
    """Compare the record's check-set hash with the frozen one for that file.
    The frozen file names `<directory>/<file>` below `bench/checksets/`, the
    record the path from the repository root."""
    parts = Path(record["check_set"]["path"]).parts
    name = "/".join(parts[-2:])
    if name not in frozen:
        return [f"the check set {record['check_set']['path']} is not named in FROZEN.sha256"]
    if frozen[name] != record["check_set"]["sha256"]:
        return [f"the check set's SHA-256 differs from the frozen one for {name}"]
    return []


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.closeness",
        description="Check closeness records against the layout and the frozen check sets.",
    )
    parser.add_argument(
        "--check",
        nargs="+",
        required=True,
        metavar="PATH",
        help="record files, or directories whose *.json files are checked recursively",
    )
    parser.add_argument("--frozen", default="bench/checksets/FROZEN.sha256", help="the frozen check sets")
    options = parser.parse_args(arguments)

    files: list[Path] = []
    for name in options.check:
        path = Path(name)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.json")))
        else:
            files.append(path)
    if not files:
        print("no closeness record found", file=sys.stderr)
        return 1
    try:
        frozen = frozen_hashes(options.frozen)
    except (OSError, ClosenessError) as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    failed = 0
    for path in files:
        try:
            record = read(path)
            found = frozen_problems(record, frozen)
            if found:
                raise ClosenessError(f"{path}: " + "; ".join(found))
        except (ClosenessError, OSError) as error:
            failed += 1
            print(f"FAILED  {error}", file=sys.stderr)
        else:
            print(f"ok      {path}  {record['status']}  {record['verdict']}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
