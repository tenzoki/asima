"""The verdict of the next-token check of layer plan steps 21 and 22, an
engineering check and not the C7 criterion: `make next-token-check MODEL=<m>`.

`runtime/tests/next_token.rs` loads the model over the backend its routing
entry names, asirl's MLX path (step 21) or its llama.cpp path (step 22),
from its cached quantised file, feeds every prompt of the model's generation reference
(`bench/reference/<model directory>/generation.json`, plan step 11) with the
reference continuation (teacher forcing), and writes asirl's most likely
token after every fed position to a picks file. This module holds those
picks to the two bars of the step (revision of 2026-11-25, the user's ruling
"1"), and a quantised configuration passes only where it meets both:

(a) Against the harness's own run of the same configuration: asirl's most
    likely token equals the harness's at `HARNESS_SHARE` of the continuation
    positions or more (at least 4 056 of 4 096). The harness's run is that of
    the project the picks' backend names (`RUNNERS`): mlx_lm's for `mlx`,
    the llama.cpp comparison runner's (`bench/llamacpp/runner.cpp`) for
    `llamacpp`. Its tokens are the raw results the harness stored for its
    closeness record of that configuration
    (`closeness.write_generation_tokens`, under `build/closeness-raw/`); the
    record is the newest committed one under
    `bench/results/closeness/<model directory>/` of that project, measured
    through it and the same configuration, on this machine (each machine
    has its own closeness records, spec C7.1), whose raw results lie at the
    path the record names with the hash it names. mlx_lm runs only inside
    `bench/.venv` and the runner only from `bench/vendor/`, as the harness's
    adapters; this module imports neither them nor the runtime, it reads
    the file.

(b) Against the uncompressed original: asirl's most likely token equals the
    reference's at no fewer positions than the model's P54 generative
    closeness bar, a count equal to the bar passing. The bar and the
    comparison are `closeness_generation.bar_of` and
    `closeness_generation.passes`, the one place either is written (3 886 of
    4 096 for the 9B, 3 865 for the 14B).

Both counts compare every continuation position, the reference's bf16 tie
positions (`bf16_tie_positions`) included, as the closeness records count
them; the report states, under both bars, how many of the tie positions are
equal and the count over the others apart. It also states the harness's own
count against the original, which decides nothing.

The picks file, written by the Rust test and read here: one JSON object with
`schema` 1, `model` (the model directory), `backend`, `weights` (the
configuration the load used) and `prompts`, one entry per reference prompt in
its order with `id` and `most_likely`, the token asirl puts after every id of
the prompt followed by the continuation less its last token. It is
diagnostic output under `build/`, never a record.

Exit status: 0 where both bars pass, 1 where either fails, 2 where an input
is missing or breaks its layout.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import closeness, closeness_generation, machine, records
from bench.harness.frozen import sha256_of
from bench.harness.requests import KIND_GENERATE

PICKS_SCHEMA = 1

# Bar (a): the share of positions where asirl's most likely token is the
# harness's over the same quantised configuration (layer plan step 21).
HARNESS_SHARE = 0.99

# Per backend of the picks, the project whose closeness record carries the
# harness's run of the same configuration, and the name of what ran it.
RUNNERS = {"mlx": "mlx_lm", "llamacpp": "llama.cpp"}

RESULTS = Path("bench/results/closeness")
REFERENCE = Path("bench/reference")


class NextTokenError(ValueError):
    """An input of the check is missing or breaks its layout."""


@dataclass(frozen=True)
class Count:
    """Equal positions of one comparison, the tie positions counted apart."""

    positions: int
    equal: int
    ties: int
    ties_equal: int

    @property
    def share(self) -> float:
        return self.equal / self.positions if self.positions else 0.0

    @property
    def others(self) -> int:
        return self.positions - self.ties

    @property
    def others_equal(self) -> int:
        return self.equal - self.ties_equal


@dataclass(frozen=True)
class Verdict:
    """One bar applied to one count."""

    count: Count
    bar: float

    @property
    def bar_positions(self) -> int:
        """The fewest equal positions that meet the bar."""
        return math.ceil(self.bar * self.count.positions)

    @property
    def passed(self) -> bool:
        return closeness_generation.passes(self.count.share, self.bar)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise NextTokenError(f"{path}: {error.strerror or error}") from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise NextTokenError(f"{path}: not a JSON file: {error}") from error


def _sequences(data: Any, where: str) -> dict[str, list[int]]:
    """`most_likely` per prompt id of a picks file or a raw results file."""
    prompts = data.get("prompts") if isinstance(data, dict) else None
    if not isinstance(prompts, list):
        raise NextTokenError(f"{where}: prompts is not a list")
    found: dict[str, list[int]] = {}
    for number, entry in enumerate(prompts):
        prompt_id = entry.get("id") if isinstance(entry, dict) else None
        tokens = entry.get("most_likely") if isinstance(entry, dict) else None
        if not isinstance(prompt_id, str) or prompt_id in found:
            raise NextTokenError(f"{where}: prompts[{number}] has no id of its own")
        if not isinstance(tokens, list) or not all(type(token) is int for token in tokens):
            raise NextTokenError(f"{where}: prompts[{number}].most_likely is not a list of integers")
        found[prompt_id] = tokens
    return found


def read_picks(path: Path) -> dict:
    """The picks file the Rust test wrote, checked against its layout."""
    data = _read_json(path)
    if not isinstance(data, dict) or data.get("schema") != PICKS_SCHEMA:
        raise NextTokenError(f"{path}: not a picks file of schema {PICKS_SCHEMA}")
    for key in ("model", "backend", "weights"):
        if not isinstance(data.get(key), str) or not data[key]:
            raise NextTokenError(f"{path}: {key} is not a non-empty string")
    _sequences(data, str(path))
    return data


def continuation(sequence: Sequence[int], prompt: closeness.GenerationReference, where: str) -> list[int]:
    """The tokens of `sequence` that stand for the continuation's positions:
    the entry at `i` is the token after `sequence[:i + 1]`, so the first is
    the one after the prompt's last id."""
    start = prompt.prompt_length - 1
    count = len(prompt.continuation_ids)
    if len(sequence) < start + count:
        raise NextTokenError(
            f"{where}: {prompt.prompt_id}: {len(sequence)} tokens cannot cover a prompt of "
            f"{prompt.prompt_length} and a continuation of {count}"
        )
    return list(sequence[start : start + count])


def compare(
    reference: Sequence[closeness.GenerationReference],
    actual: Mapping[str, Sequence[int]],
    expected: Mapping[str, Sequence[int]],
) -> Count:
    """Equal positions of `actual` against `expected`, both per prompt id and
    both over the continuation positions only, the reference's tie positions
    counted apart."""
    positions = equal = ties = ties_equal = 0
    for prompt in reference:
        tied = set(prompt.tie_positions)
        for index, (got, want) in enumerate(zip(actual[prompt.prompt_id], expected[prompt.prompt_id], strict=True)):
            positions += 1
            tie = index in tied
            ties += tie
            if got == want:
                equal += 1
                ties_equal += tie
    return Count(positions, equal, ties, ties_equal)


def harness_record(results: Path, model_dir: str, project: str, weights: str, machine_id: str) -> tuple[Path, dict]:
    """The closeness record of the harness's run of `project` in `weights` on
    this machine (module header, bar (a)): the newest by file name, which
    begins with the session id, whose raw results are present with the hash
    the record names."""
    directory = results / model_dir
    candidates = sorted(directory.glob(f"*-{project}-{weights}.json"), reverse=True)
    passed_over: list[str] = []
    for path in candidates:
        try:
            record = closeness.read(path)
        except closeness.ClosenessError as error:
            raise NextTokenError(str(error)) from error
        if (
            record.get("status") != closeness.STATUS_MEASURED
            or record.get("kind") != KIND_GENERATE
            or record.get("project") != project
            or record.get("configuration") != weights
            or record.get("measured_through") != {"project": project, "candidate": weights}
        ):
            continue
        measured_on = records.machine_of(record)
        if measured_on != machine_id:
            passed_over.append(f"{path.name} (measured on {measured_on})")
            continue
        raw = Path(record["raw_results"]["path"])
        if not raw.is_file():
            passed_over.append(f"{path.name} (its raw results {raw} are not present)")
            continue
        if sha256_of(raw) != record["raw_results"]["sha256"]:
            passed_over.append(f"{path.name} (its raw results {raw} differ from the hash it names)")
            continue
        return path, record
    detail = "; passed over: " + ", ".join(passed_over) if passed_over else ""
    raise NextTokenError(
        f"no closeness record of {project} {weights} measured on {machine_id} with its raw results "
        f"under {directory}{detail}; `make configurations` writes one"
    )


def read_harness_run(
    record: Mapping[str, Any], reference_path: Path, reference: Sequence[closeness.GenerationReference]
) -> dict[str, list[int]]:
    """The harness's continuation tokens per prompt id from the record's raw
    results, which must have been measured against this reference."""
    raw_path = Path(record["raw_results"]["path"])
    raw = _read_json(raw_path)
    if not isinstance(raw, dict) or raw.get("kind") != KIND_GENERATE:
        raise NextTokenError(f"{raw_path}: not raw results of generated text")
    if raw.get("reference", {}).get("sha256") != sha256_of(reference_path):
        raise NextTokenError(f"{raw_path}: measured against another state of {reference_path}")
    sequences = _sequences(raw, str(raw_path))
    return _aligned(sequences, reference, str(raw_path))


def _aligned(
    sequences: Mapping[str, Sequence[int]], reference: Sequence[closeness.GenerationReference], where: str
) -> dict[str, list[int]]:
    ids = [prompt.prompt_id for prompt in reference]
    if list(sequences) != ids:
        raise NextTokenError(f"{where}: the prompts are not the reference's, in its order")
    return {prompt.prompt_id: continuation(sequences[prompt.prompt_id], prompt, where) for prompt in reference}


def _count_words(count: Count) -> str:
    return (
        f"{count.equal} of {count.positions} equal ({100 * count.share:.2f} %); "
        f"tie positions {count.ties_equal} of {count.ties}, the others {count.others_equal} of {count.others}"
    )


def _verdict_words(verdict: Verdict) -> str:
    return f"bar {verdict.bar_positions} of {verdict.count.positions}: {'pass' if verdict.passed else 'fail'}"


def check(
    picks_path: Path,
    *,
    results: Path = RESULTS,
    reference_root: Path = REFERENCE,
    identify: Callable[[], machine.Identity] = machine.identify,
    out: Callable[[str], None] = print,
) -> bool:
    """Apply both bars to the picks and report; True where both pass.
    Raises `NextTokenError` where an input is missing or breaks its layout."""
    picks = read_picks(picks_path)
    model_dir, weights, project = picks["model"], picks["weights"], picks["backend"]
    runner = RUNNERS.get(project)
    if runner is None:
        raise NextTokenError(
            f"{picks_path}: the picks come from backend {project}, which has no harness run to hold them to; "
            f"the check takes {', '.join(RUNNERS)}"
        )
    reference_path = reference_root / model_dir / "generation.json"
    try:
        reference = closeness.read_generation_reference(reference_path)
    except (OSError, closeness.ClosenessError) as error:
        raise NextTokenError(str(error)) from error
    model = _read_json(reference_path)["model"]
    try:
        bar_b = closeness_generation.bar_of(model)
    except closeness_generation.NoBarError as error:
        raise NextTokenError(str(error)) from error

    asirl = _aligned(_sequences(picks, str(picks_path)), reference, str(picks_path))
    original = {prompt.prompt_id: list(prompt.continuation_ids) for prompt in reference}
    machine_id = identify().id
    record_path, record = harness_record(results, model_dir, project, weights, machine_id)
    harness = read_harness_run(record, reference_path, reference)

    a = Verdict(compare(reference, asirl, harness), HARNESS_SHARE)
    b = Verdict(compare(reference, asirl, original), bar_b)
    own = compare(reference, harness, original)
    out(
        f"next-token {model_dir}: asirl {project} {weights} on {machine_id}; {runner}'s run "
        f"{record_path} ({project} {record.get('project_version')}), raw results {record['raw_results']['path']}"
    )
    out(f"next-token {model_dir}: (a) against {runner}'s run of {weights}: {_count_words(a.count)}; {_verdict_words(a)}")
    out(f"next-token {model_dir}: (b) against the original: {_count_words(b.count)}; P54 {_verdict_words(b)}")
    out(f"next-token {model_dir}: {runner}'s run against the original, deciding nothing: {_count_words(own)}")
    passed = a.passed and b.passed
    out(f"next-token {model_dir}: {'pass' if passed else 'fail'} (a {'pass' if a.passed else 'fail'}, b {'pass' if b.passed else 'fail'})")
    return passed


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.next_token",
        description="Hold asirl's most likely tokens to the harness's run of the same configuration and to the original.",
    )
    parser.add_argument("picks", help="the picks file runtime/tests/next_token.rs wrote")
    parser.add_argument("--results", default=str(RESULTS), help="the closeness records")
    options = parser.parse_args(arguments)
    try:
        passed = check(
            Path(options.picks), results=Path(options.results), reference_root=REFERENCE, identify=machine.identify
        )
    except (NextTokenError, records.RecordError, machine.MachineError) as error:
        print(f"next-token: {error}", file=sys.stderr)
        return 2
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
