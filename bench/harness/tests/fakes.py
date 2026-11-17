"""Stand-ins for the tests: a fake adapter, fake readers, a fake machine check
and small request sets. Nothing here runs a model or reads the machine."""

from __future__ import annotations

import dataclasses
import json
import types
from typing import Callable, Mapping, Sequence

from bench.harness import machine, raw, readers
from bench.harness.adapters.base import (
    DEFAULT_CONFIGURATION,
    STOP_END_TOKEN,
    STOP_LIMIT,
    Adapter,
    AdapterError,
    ModelFile,
    ProjectInfo,
    RequestOutcome,
    RunResult,
)
from bench.harness.requests import KIND_GENERATE, Request, RequestSet, parse_request_bytes

GIB = 2**30

EMBED_LINES = [
    {"id": "e-001", "kind": "embed", "role": "passage", "texts": ["one", "two", "three"]},
    {"id": "e-002", "kind": "embed", "role": "passage", "texts": ["vier", "fünf"]},
    {"id": "e-003", "kind": "embed", "role": "query", "texts": ["six"]},
]
GENERATE_LINES = [
    {
        "id": "g-001",
        "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"}],
        "template_vars": {},
        "max_tokens": 5,
        "temperature": 0,
    },
    {
        "id": "g-002",
        "messages": [{"role": "user", "content": "u2"}],
        "template_vars": {},
        "max_tokens": 7,
        "temperature": 0,
    },
]


def request_bytes(lines: Sequence[dict]) -> bytes:
    return "".join(json.dumps(line, ensure_ascii=False) + "\n" for line in lines).encode("utf-8")


def embed_set() -> RequestSet:
    return parse_request_bytes(request_bytes(EMBED_LINES), "embed/requests.jsonl")


def generate_set() -> RequestSet:
    return parse_request_bytes(request_bytes(GENERATE_LINES), "generate/requests.jsonl")


class FakeAdapter(Adapter):
    """A project that computes nothing and reports scripted figures.

    Every call is appended to `log` as `(project, event, detail)`, so a test
    can read the order of a session off one list shared by all projects.

    A "full run" is a `run` over more than one request; the request sets of the
    tests all have more. Full runs are numbered from 0, which is the warm-up
    run in a session that keeps the project loaded. `misses_on` names the full
    runs in which the first request stops one token short, and
    `ends_on_end_token` those in which it reaches the count but reports the
    end token as its stop cause.

    `configuration` is the name the adapter runs in; `settings` is what
    `info` reports as the project's settings. `results_by_position`
    scripts `results`: one `raw` result per (request, index) of the check set;
    without it, `results` raises `NotImplementedError` as the base class does.
    `most_likely` scripts `most_likely_tokens`: a function from the sequences
    to the token lists; without it the base class's `NotImplementedError`.

    `fresh_start` is logged on every call. With `replaces_process` it does
    what Ollama's does: the process identifier changes and the GPU time of
    the new process starts at zero, so a reading of the old process fails.
    With `fresh_start_fails` it raises after leaving the project unloaded,
    as an unload that succeeds and a load that fails would.
    """

    GPU_NS_PER_FULL_RUN = 1_000_000
    # A different figure, so that a test notices an untimed request inside the
    # interval of the GPU readings.
    GPU_NS_PER_SHORT_RUN = 77

    def __init__(
        self,
        project: str,
        log: list,
        *,
        memory_bytes: int = GIB,
        base_seconds: float = 1.0,
        misses_on: Sequence[int] = (),
        ends_on_end_token: Sequence[int] = (),
        own_child: bool = True,
        broken_outcomes: bool = False,
        configuration: str = DEFAULT_CONFIGURATION,
        results_by_position: Mapping[tuple[str, int], raw.Result] | None = None,
        most_likely: Callable[[Sequence[Sequence[int]]], Sequence[Sequence[int]]] | None = None,
        replaces_process: bool = False,
        fresh_start_fails: bool = False,
        settings: Mapping[str, object] | None = None,
    ) -> None:
        self.project = project
        self.configuration = configuration
        self.settings = {"threads": "default"} if settings is None else dict(settings)
        self.results_by_position = results_by_position
        self.most_likely = most_likely
        self.log = log
        self.memory_bytes = memory_bytes
        self.base_seconds = base_seconds
        self.misses_on = set(misses_on)
        self.ends_on_end_token = set(ends_on_end_token)
        self.own_child = own_child
        self.broken_outcomes = broken_outcomes
        self.replaces_process = replaces_process
        self.fresh_start_fails = fresh_start_fails
        self.loaded = False
        self.loads = 0
        self.fresh_starts = 0
        self.full_runs = 0
        self.gpu_ns = 0
        # Distinct per project and per process, like real process identifiers.
        self._pid_base = 1000 * (1 + sum(ord(character) for character in project))
        self._process = 0

    def load(self) -> float:
        assert not self.loaded, "loaded twice"
        self.loaded = True
        self.loads += 1
        self._process += 1
        self.gpu_ns = 0
        self.log.append((self.project, "load", self.loads))
        return 0.5 + 0.01 * self.loads

    def fresh_start(self) -> None:
        assert self.loaded, "fresh start asked of an unloaded project"
        self.fresh_starts += 1
        self.log.append((self.project, "fresh-start", self.fresh_starts))
        if self.fresh_start_fails:
            self.loaded = False
            raise AdapterError(f"{self.project}: the fresh start failed after the unload")
        if self.replaces_process:
            self._process += 1
            self.gpu_ns = 0

    def info(self) -> ProjectInfo:
        assert self.loaded
        return ProjectInfo(
            version="1.2.3",
            settings=self.settings,
            model_files=(ModelFile(path=f"models/{self.project}.bin", sha256="ab" * 32),),
            details={"note": self.project},
        )

    def process_id(self) -> int:
        assert self.loaded, "process identifier asked of an unloaded project"
        return self._pid_base + self._process

    def run(self, requests: Sequence[Request]) -> RunResult:
        assert self.loaded, "run on an unloaded project"
        full = len(requests) > 1
        if full:
            index = self.full_runs
            self.full_runs += 1
            self.gpu_ns += self.GPU_NS_PER_FULL_RUN
            self.log.append((self.project, "run", index))
            # Every full run takes a little longer than the one before, so the
            # ten times differ and median and spread are not trivial.
            seconds = self.base_seconds + 0.01 * index
        else:
            index = None
            self.gpu_ns += self.GPU_NS_PER_SHORT_RUN
            self.log.append((self.project, "first-request", requests[0].id))
            seconds = 0.1
        outcomes = []
        for number, request in enumerate(requests):
            if request.kind != KIND_GENERATE:
                outcomes.append(RequestOutcome(request.id))
                continue
            generated, cause = request.max_tokens, STOP_LIMIT
            if number == 0 and index in self.misses_on:
                generated, cause = request.max_tokens - 1, STOP_END_TOKEN
            if number == 0 and index in self.ends_on_end_token:
                cause = STOP_END_TOKEN
            outcomes.append(
                RequestOutcome(
                    request.id,
                    prompt_tokens=100 + number,
                    generated_tokens=generated,
                    stop_cause=cause,
                    details={"cached_prompt_tokens": 0},
                )
            )
        if self.broken_outcomes:
            outcomes.reverse()
        return RunResult(seconds=seconds, outcomes=tuple(outcomes))

    def single_text_times(self, requests: Sequence[Request]) -> Sequence[float]:
        assert self.loaded
        self.log.append((self.project, "single-texts", len(requests)))
        return [0.01 * (1 + number) for number in range(len(requests))]

    def first_piece_times(self, requests: Sequence[Request]) -> Sequence[float]:
        assert self.loaded
        self.log.append((self.project, "first-pieces", len(requests)))
        return [0.2 * (1 + number) for number in range(len(requests))]

    def results(self, requests: Sequence[Request]) -> Sequence[raw.Result]:
        assert self.loaded, "results asked of an unloaded project"
        if self.results_by_position is None:
            return super().results(requests)
        self.log.append((self.project, "results", len(requests)))
        request_set = RequestSet(source="", sha256="", kind=requests[0].kind, requests=tuple(requests))
        return [self.results_by_position[position] for position in raw.positions(request_set)]

    def most_likely_tokens(self, sequences: Sequence[Sequence[int]]) -> Sequence[Sequence[int]]:
        assert self.loaded, "scores asked of an unloaded project"
        if self.most_likely is None:
            return super().most_likely_tokens(sequences)
        self.log.append((self.project, "scores", len(sequences)))
        return self.most_likely(sequences)

    def unload(self) -> int | None:
        assert self.loaded, "unloaded twice"
        self.loaded = False
        self.log.append((self.project, "unload", self.loads))
        return self.memory_bytes + 4096 if self.own_child else None


class FakeSampler:
    def __init__(self, samples: Sequence[float]) -> None:
        self._samples = samples

    def stop(self) -> Sequence[float]:
        return self._samples


class FakeReaders:
    """Readers over fake adapters. A reading of a process that is not loaded
    fails, as a reading of a process that has ended does."""

    def __init__(self, adapters: Sequence[FakeAdapter] = (), samples: Sequence[float] = (40.0, 60.0)) -> None:
        self.adapters = list(adapters)
        self.samples = samples
        self.samplers_started = 0

    def _adapter(self, pid: int) -> FakeAdapter:
        for adapter in self.adapters:
            if adapter.loaded and adapter.process_id() == pid:
                return adapter
        raise readers.ReaderError(f"no live process {pid}")

    def gpu_time_ns(self, pid: int) -> int:
        return self._adapter(pid).gpu_ns

    def memory(self, pid: int) -> readers.ProcessMemory:
        adapter = self._adapter(pid)
        return readers.ProcessMemory(
            peak_footprint_bytes=adapter.memory_bytes,
            footprint_bytes=adapter.memory_bytes,
            resident_bytes=adapter.memory_bytes // 2,
        )

    def start_system_gpu_sampler(self) -> FakeSampler:
        self.samplers_started += 1
        return FakeSampler(self.samples)


# The M2 Max with 64 GB, so that a record of a fake session pairs with the
# records the tests write without a machine id, which the legacy rule reads
# as the M2 Max's (`records.machine_of`). `state_of` gives another machine.
_STATE = machine.MachineState(
    chip="Apple M2 Max",
    memory_bytes=64 * GIB,
    os_version="27.2",
    power_source=machine.MAINS_POWER,
    load_average_1m=0.2,
    gpu_utilisation_percent=1.0,
)


# The second measurement machine (spec, measurement protocol step 11).
M3_MAX = machine.Identity(chip="Apple M3 Max", memory_bytes=128 * GIB)


def ready_machine() -> machine.MachineReport:
    return machine.MachineReport(state=_STATE, checked=True, failures=())


def ready_machine_of(identity: machine.Identity) -> Callable[[], machine.MachineReport]:
    """A machine check that passes on the machine `identity` names."""
    state = dataclasses.replace(_STATE, chip=identity.chip, memory_bytes=identity.memory_bytes)
    return lambda: machine.MachineReport(state=state, checked=True, failures=())


def busy_machine() -> machine.MachineReport:
    return machine.MachineReport(
        state=_STATE, checked=True, failures=("one-minute load average 4.00 is not under 3.0",)
    )


def unchecked_machine() -> machine.MachineReport:
    return machine.MachineReport(state=_STATE, checked=False, failures=())


def fake_module(
    create: Callable, candidates: Callable | None = None, wraps_weight_files: Callable | None = None
) -> types.SimpleNamespace:
    """An adapter module as `protocol.find_adapter_module` returns one: a
    `create` function and, where the project has candidates, `candidates`;
    `wraps_weight_files` is what `memory.py` asks asirl's module per
    configuration."""
    module = types.SimpleNamespace(create=create)
    if candidates is not None:
        module.candidates = candidates
    if wraps_weight_files is not None:
        module.wraps_weight_files = wraps_weight_files
    return module


# A manifest that passes the check: an embedder with both forms of a
# comparison file, a token-label model whose tokenizer comes from another
# repository, and a generative model with an Ollama tag.
VALID_MANIFEST = """\
schema = 1

[roots]
ax_models = "/somewhere/else/models"

[sources]
url_pattern = "https://example.invalid/{language}/TXT/?uri=CELEX:{celex}"

[[sources.documents]]
key = "D1"
celex = "32014L0024"
title = "Directive 2014/24/EU on public procurement"
languages = ["EN", "DE"]

[[sources.documents]]
key = "D2"
celex = "32016R0679"
title = "Regulation (EU) 2016/679"
languages = ["EN", "DE"]

[[models]]
name = "tiny-embedder"
dir = "tiny-embedder"
kind = "embed"
repository = "owner/tiny-embedder"
revision = "0123456789abcdef0123456789abcdef01234567"
precision = "fp32"
architecture = "bert"
token_limit = 512
token_cap = 256
pooling = "mean"
dimension = 384
cut_dimensions = [256]
query_prefix = "query: "
passage_prefix = ""

[models.tokenizer]
family = "wordpiece"
file = "tokenizer.json"

[[models.files]]
path = "model.safetensors"
size = 1000
sha256 = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"

[[models.files]]
path = "tokenizer.json"
size = 10
git_oid = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"

[models.ort]
model_file = { root = "ax_models", path = "tiny.onnx", size = 5, sha256 = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc" }
tokenizer_file = { repository = "owner/other", revision = "89abcdef0123456789abcdef0123456789abcdef", path = "tokenizer.json", sha256 = "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd" }

[[models]]
name = "tiny-labels"
dir = "tiny-labels"
kind = "label_tokens"
repository = "owner/tiny-labels"
revision = "1123456789abcdef0123456789abcdef01234567"
precision = "fp16"
architecture = "xlm-roberta"
token_limit = 512

[models.tokenizer]
family = "unigram"
file = "tokenizer.json"

[[models.files]]
path = "model.safetensors"
size = 2000
sha256 = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"

[[models.files]]
path = "tokenizer.json"
size = 20
sha256 = "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff"
repository = "owner/base-model"
revision = "2123456789abcdef0123456789abcdef01234567"

[[models]]
name = "tiny:1b"
dir = "tiny-1b"
kind = "generate"
repository = "owner/tiny-1b"
revision = "3123456789abcdef0123456789abcdef01234567"
precision = "bf16"
architecture = "decoder"
token_limit = 32768

[models.tokenizer]
family = "bpe"
file = "tokenizer.json"

[[models.files]]
path = "model-00001-of-00002.safetensors"
size = 3000
sha256 = "1111111111111111111111111111111111111111111111111111111111111111"

[[models.files]]
path = "tokenizer.json"
size = 30
sha256 = "2222222222222222222222222222222222222222222222222222222222222222"

[models.ollama]
tag = "tiny:1b"
id = "129e04c05b56"
runner = "llamacpp"
quantisation = "Q4_K_M"
variant_digest = "sha256:129e04c05b56"
model_blob_digest = "sha256:ed0048213f900d87c8ce"
model_blob_size = 8236880608
"""
