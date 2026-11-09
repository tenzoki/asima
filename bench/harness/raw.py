"""Raw results of a closeness check set: the one format for the reference and
for every configuration.

    python3 -m bench.harness.raw --check <file>

The reference runner (`bench/tools/reference/encoders.py`) writes the results
of the publisher's implementation on a closeness check set through this
module to `bench/reference/<model>/closeness.json`; the closeness module of
plan step 12 reads them back and stores every configuration's results in the
same format under `build/closeness-raw/`. The format is standard library only
so that the harness reads it under the system `python3`.

File layout
-----------

One JSON object, UTF-8, with the header keys first and `results` last. The
writer puts every result on a line of its own, so a diff shows one text per
line; a reader uses `json.load`.

    {
      "schema": 1,
      "kind": "embed",                      # embed | label_tokens | label_pairs
      "model": "bge-m3",                    # the model's name in the manifest
      "check_set": {"path": "bench/checksets/closeness/bge-m3.jsonl", "sha256": "..."},
      "producer": {...},                    # who computed the results and how; free
                                            # object, documented by the writer
      "results": [
        {"request": "e-001", "index": 0, "state": "ok", "tokens": 12, "vector": [...]},
        ...
      ]
    }

The results stand in the order of the check set: one per text (`embed`,
`label_tokens`) or per pair (`label_pairs`), `request` naming the request
line and `index` the position inside it, from 0. Every result carries
`state`, one of

    ok          the producer answered the text in full
    shortened   the producer cut the text to a limit and answered the rest
    refused     the producer declined the text before computing
    failed      the producer tried and failed

and `note`, a sentence that says what happened, required unless the state is
`ok`. `tokens`, optional, counts the tokens the model received. The result
fields follow the kind and stand on `ok` and `shortened` results only:

    embed         vector          the vector at the model's full dimension
                  cut_vectors     optional: {"<dimension>": vector} for every
                                  published shortening of the vector
    label_tokens  ids, labels     the token ids the producer fed the model, in
                                  order, and one label per token. The label is
                                  an integer class index, taken from the scores
                                  as point 3 of the report's procedure states
    label_pairs   label           the integer class index of the pair
                  probabilities   the class probabilities, one per class

Numbers are 32-bit floats written with nine significant digits, which names a
32-bit float exactly; a producer that computes in a wider type rounds to
32 bits when it writes. A vector or probability list holds finite numbers
only. The `check` function refuses a file that breaks any of this; `positions`
gives the sequence of (request, index) a check set demands, so that a writer
and a checker agree on the order.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence, Union

from bench.harness.requests import (
    ENCODER_KINDS,
    KIND_EMBED,
    KIND_LABEL_PAIRS,
    KIND_LABEL_TOKENS,
    RequestSet,
)

SCHEMA = 1

STATE_OK = "ok"
STATE_SHORTENED = "shortened"
STATE_REFUSED = "refused"
STATE_FAILED = "failed"
STATES = (STATE_OK, STATE_SHORTENED, STATE_REFUSED, STATE_FAILED)
# The states under which the result fields stand.
ANSWERED_STATES = (STATE_OK, STATE_SHORTENED)

_HEADER_KEYS = ("schema", "kind", "model", "check_set", "producer", "results")
_COMMON_KEYS = ("request", "index", "state", "note", "tokens")
_RESULT_KEYS = {
    KIND_EMBED: ("vector", "cut_vectors"),
    KIND_LABEL_TOKENS: ("ids", "labels"),
    KIND_LABEL_PAIRS: ("label", "probabilities"),
}


class RawResultsError(ValueError):
    """A raw-results file or object breaks the format. `problems` names every finding."""

    def __init__(self, source: str, problems: Sequence[str]) -> None:
        self.source = source
        self.problems = tuple(problems)
        super().__init__(f"{source}: " + "; ".join(self.problems))


@dataclass(frozen=True)
class EmbedResult:
    kind = KIND_EMBED
    request: str
    index: int
    state: str
    note: str | None = None
    tokens: int | None = None
    vector: tuple[float, ...] | None = None
    cut_vectors: Mapping[int, tuple[float, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class TokenLabelsResult:
    kind = KIND_LABEL_TOKENS
    request: str
    index: int
    state: str
    note: str | None = None
    tokens: int | None = None
    ids: tuple[int, ...] | None = None
    labels: tuple[int, ...] | None = None


@dataclass(frozen=True)
class PairLabelsResult:
    kind = KIND_LABEL_PAIRS
    request: str
    index: int
    state: str
    note: str | None = None
    tokens: int | None = None
    label: int | None = None
    probabilities: tuple[float, ...] | None = None


Result = Union[EmbedResult, TokenLabelsResult, PairLabelsResult]
_RESULT_TYPES = {KIND_EMBED: EmbedResult, KIND_LABEL_TOKENS: TokenLabelsResult, KIND_LABEL_PAIRS: PairLabelsResult}


@dataclass(frozen=True)
class RawResults:
    kind: str
    model: str
    check_set_path: str
    check_set_sha256: str
    producer: Mapping[str, Any]
    results: tuple[Result, ...]


def float32(value: float) -> float:
    """Round a number to the nine significant digits that name a 32-bit float."""
    return float(format(float(value), ".9g"))


def positions(request_set: RequestSet) -> list[tuple[str, int]]:
    """The (request, index) pairs a check set demands, in order."""
    found = []
    for request in request_set.requests:
        count = len(request.pairs) if request.kind == KIND_LABEL_PAIRS else len(request.texts)
        found.extend((request.id, index) for index in range(count))
    return found


def to_object(raw: RawResults) -> dict:
    """The JSON object of the results, with the floats rounded to 32 bits."""
    return {
        "schema": SCHEMA,
        "kind": raw.kind,
        "model": raw.model,
        "check_set": {"path": raw.check_set_path, "sha256": raw.check_set_sha256},
        "producer": dict(raw.producer),
        "results": [_result_object(result) for result in raw.results],
    }


def _result_object(result: Result) -> dict:
    entry: dict[str, Any] = {"request": result.request, "index": result.index, "state": result.state}
    if result.note is not None:
        entry["note"] = result.note
    if result.tokens is not None:
        entry["tokens"] = result.tokens
    if isinstance(result, EmbedResult):
        if result.vector is not None:
            entry["vector"] = [float32(x) for x in result.vector]
        if result.cut_vectors:
            entry["cut_vectors"] = {
                str(dimension): [float32(x) for x in vector] for dimension, vector in result.cut_vectors.items()
            }
    elif isinstance(result, TokenLabelsResult):
        if result.ids is not None:
            entry["ids"] = list(result.ids)
        if result.labels is not None:
            entry["labels"] = list(result.labels)
    else:
        if result.label is not None:
            entry["label"] = result.label
        if result.probabilities is not None:
            entry["probabilities"] = [float32(x) for x in result.probabilities]
    return entry


def from_object(data: Any, source: str = "<object>") -> RawResults:
    """Check an object and build the results. Raises `RawResultsError`."""
    found = problems(data)
    if found:
        raise RawResultsError(source, found)
    result_type = _RESULT_TYPES[data["kind"]]
    results = []
    for entry in data["results"]:
        fields = dict(entry)
        if "cut_vectors" in fields:
            fields["cut_vectors"] = {int(k): tuple(v) for k, v in fields["cut_vectors"].items()}
        for key in ("vector", "ids", "labels", "probabilities"):
            if key in fields:
                fields[key] = tuple(fields[key])
        results.append(result_type(**fields))
    return RawResults(
        kind=data["kind"],
        model=data["model"],
        check_set_path=data["check_set"]["path"],
        check_set_sha256=data["check_set"]["sha256"],
        producer=data["producer"],
        results=tuple(results),
    )


def render(raw: RawResults) -> str:
    """The file text: header keys one per line, then one result per line."""
    data = to_object(raw)
    lines = ["{"]
    for key in _HEADER_KEYS[:-1]:
        lines.append(f"  {json.dumps(key)}: {json.dumps(data[key], ensure_ascii=False)},")
    lines.append('  "results": [')
    entries = [json.dumps(entry, ensure_ascii=False, separators=(", ", ": ")) for entry in data["results"]]
    lines.append(",\n".join("    " + entry for entry in entries))
    lines.append("  ]")
    lines.append("}")
    return "\n".join(lines) + "\n"


def write(path: str | Path, raw: RawResults) -> None:
    """Check and write the results. Raises `RawResultsError` before writing anything."""
    found = problems(to_object(raw))
    if found:
        raise RawResultsError(str(path), found)
    Path(path).write_text(render(raw), encoding="utf-8")


def read(path: str | Path) -> RawResults:
    """Read and check a raw-results file. Raises `RawResultsError` or `OSError`."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RawResultsError(str(path), [f"not a JSON file: {error}"]) from error
    return from_object(data, str(path))


def check_against(raw: RawResults, request_set: RequestSet) -> list[str]:
    """Name everything in which the results do not fit the check set they claim."""
    found = []
    if raw.kind != request_set.kind:
        found.append(f"the results are of kind {raw.kind}, the check set of kind {request_set.kind}")
    if raw.check_set_sha256 != request_set.sha256:
        found.append("the check set's SHA-256 is not the one the results record")
    expected = positions(request_set)
    actual = [(result.request, result.index) for result in raw.results]
    if actual != expected:
        found.append(
            f"the results stand for {len(actual)} position(s), the check set demands {len(expected)}, "
            "or the order differs"
        )
    return found


def problems(data: Any) -> list[str]:
    """Name everything in which an object breaks the format."""
    found: list[str] = []
    if not isinstance(data, dict):
        return ["the file is not a JSON object"]
    unknown = [key for key in data if key not in _HEADER_KEYS]
    if unknown:
        found.append(f"unknown key(s) {', '.join(unknown)}")
    missing = [key for key in _HEADER_KEYS if key not in data]
    if missing:
        found.append(f"missing key(s) {', '.join(missing)}")
        return found
    if data["schema"] != SCHEMA or type(data["schema"]) is not int:
        found.append(f"schema must be {SCHEMA}")
    kind = data["kind"]
    if kind not in ENCODER_KINDS:
        found.append(f"kind must be one of {', '.join(ENCODER_KINDS)}")
        return found
    if not isinstance(data["model"], str) or not data["model"]:
        found.append("model must be a non-empty string")
    check_set = data["check_set"]
    if (
        not isinstance(check_set, dict)
        or tuple(check_set) != ("path", "sha256")
        or not isinstance(check_set["path"], str)
        or not isinstance(check_set["sha256"], str)
        or len(check_set["sha256"]) != 64
    ):
        found.append("check_set must be an object with path and a 64-digit sha256")
    if not isinstance(data["producer"], dict):
        found.append("producer must be an object")
    results = data["results"]
    if not isinstance(results, list) or not results:
        found.append("results must be a non-empty list")
        return found
    widths: dict[str, int] = {}
    for number, entry in enumerate(results):
        _check_result(entry, kind, number, widths, found)
        if len(found) > 20:
            found.append("further problems not listed")
            break
    return found


def _check_result(entry: Any, kind: str, number: int, widths: dict[str, int], found: list[str]) -> None:
    where = f"results[{number}]"
    if not isinstance(entry, dict):
        found.append(f"{where} is not an object")
        return
    allowed = _COMMON_KEYS + _RESULT_KEYS[kind]
    unknown = [key for key in entry if key not in allowed]
    if unknown:
        found.append(f"{where} carries unknown key(s) {', '.join(unknown)}")
    for key in ("request", "index", "state"):
        if key not in entry:
            found.append(f"{where} lacks {key}")
            return
    if not isinstance(entry["request"], str) or not entry["request"]:
        found.append(f"{where}: request must be a non-empty string")
    if type(entry["index"]) is not int or entry["index"] < 0:
        found.append(f"{where}: index must be an integer of at least 0")
    state = entry["state"]
    if state not in STATES:
        found.append(f"{where}: state must be one of {', '.join(STATES)}")
        return
    if state != STATE_OK and not (isinstance(entry.get("note"), str) and entry["note"]):
        found.append(f"{where}: a result in state {state} needs a note")
    if "note" in entry and not isinstance(entry["note"], str):
        found.append(f"{where}: note must be a string")
    if "tokens" in entry and (type(entry["tokens"]) is not int or entry["tokens"] < 0):
        found.append(f"{where}: tokens must be an integer of at least 0")

    present = [key for key in _RESULT_KEYS[kind] if key in entry]
    if state not in ANSWERED_STATES:
        if present:
            found.append(f"{where}: a result in state {state} carries no result fields, found {', '.join(present)}")
        return
    if kind == KIND_EMBED:
        _check_vector(entry.get("vector"), f"{where}: vector", "vector", widths, found)
        cuts = entry.get("cut_vectors", {})
        if not isinstance(cuts, dict):
            found.append(f"{where}: cut_vectors must be an object")
        else:
            for dimension, vector in cuts.items():
                if not dimension.isdigit() or isinstance(vector, list) and len(vector) != int(dimension):
                    found.append(f"{where}: cut_vectors[{dimension!r}] must hold a vector of that many numbers")
                _check_vector(vector, f"{where}: cut_vectors[{dimension}]", f"cut {dimension}", widths, found)
    elif kind == KIND_LABEL_TOKENS:
        ids, labels = entry.get("ids"), entry.get("labels")
        for name, value in (("ids", ids), ("labels", labels)):
            if not isinstance(value, list) or not all(type(x) is int and x >= 0 for x in value):
                found.append(f"{where}: {name} must be a list of integers of at least 0")
        if isinstance(ids, list) and isinstance(labels, list) and len(ids) != len(labels):
            found.append(f"{where}: ids and labels differ in length")
    else:
        if type(entry.get("label")) is not int or entry["label"] < 0:
            found.append(f"{where}: label must be an integer of at least 0")
        _check_vector(entry.get("probabilities"), f"{where}: probabilities", "probabilities", widths, found)
        if (
            type(entry.get("label")) is int
            and isinstance(entry.get("probabilities"), list)
            and entry["label"] >= len(entry["probabilities"])
        ):
            found.append(f"{where}: label is not an index of probabilities")


def _check_vector(value: Any, where: str, width_key: str, widths: dict[str, int], found: list[str]) -> None:
    if not isinstance(value, list) or not value:
        found.append(f"{where} must be a non-empty list of numbers")
        return
    for x in value:
        if type(x) not in (int, float) or not math.isfinite(x):
            found.append(f"{where} holds a value that is not a finite number")
            return
        if float32(x) != x:
            found.append(f"{where} holds {x!r}, which is not written as a 32-bit float")
            return
    width = widths.setdefault(width_key, len(value))
    if len(value) != width:
        found.append(f"{where} has {len(value)} numbers; earlier results have {width}")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.raw",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--check", required=True, metavar="FILE", help="a raw-results file")
    options = parser.parse_args(arguments)
    try:
        raw = read(options.check)
    except OSError as error:
        print(f"{options.check}: {error.strerror}", file=sys.stderr)
        return 1
    except RawResultsError as error:
        print(f"{error.source}: {len(error.problems)} problem(s)", file=sys.stderr)
        for problem in error.problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    states = {state: sum(result.state == state for result in raw.results) for state in STATES}
    summary = ", ".join(f"{count} {state}" for state, count in states.items() if count)
    print(f"{options.check}: ok, {raw.kind} results of {raw.model}, {len(raw.results)} result(s): {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
