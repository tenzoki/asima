"""Ollama as ax-k2-1 runs it: the adapter of the project `ollama`.

The project takes part for the two generative models, which are the models
with an `[models.ollama]` table in the manifest; for any other model `create`
raises `DoesNotTakePart`. It has the single configuration `default` and no
`candidates`.

The adapter drives the local server over HTTP and starts no process of its
own. Every request goes to `POST /v1/chat/completions`, not streamed, with
exactly the fields ax-k2-1 sends (analysis
`261109-1831-request-sets-and-comparison-protocol.md`, part (d), "Ollama:
invocation and settings"): `model`, `messages`, `max_tokens`, `temperature` 0,
`reasoning_effort` `none`, and no `response_format`. The server's prompt
cache stays on, and the cached prompt tokens of every answer are recorded.
The one pass that adds a field is the streamed pass for the time to the
first piece (`first_piece_times`), which sets `stream` to true and nothing
else; it does not decide.

The prompt cache between runs. The cache lives in the runner process and
holds the prompts of the previous requests, so the ten rounds of a session,
which send the same prompts again, were served from it: the first baseline
sessions reported 11 869 of 11 870 prompt tokens cached on every timed run
(issue `261112-0706-ollamas-timed-figures-carry-a-prompt-cache-hit-on-every-run-which-the-request-design-was-meant-to-prevent.md`).
By the user's ruling of 2026-11-12 the cache is defeated: `fresh_start`,
which the protocol runner calls before every timed run and before the
streamed pass, unloads the runner (`keep_alive` 0) and loads it again
(`keep_alive` -1), so that every timed run begins on a runner that holds
nothing. The prompt bytes and the request body stay exactly those of the
frozen set and of ax-k2-1. The probe of 2026-11-12 confirmed the mechanism
on both runners: after the reload the first request reported 0 cached
tokens (1 170 of 1 175 before it on the MLX runner of qwen3.5:9b, 11 869 of
11 870 on the llama.cpp runner of ministral-3:14b), and the second request
of the 14B set 30, the shared system message under its template.

How the reload is treated. It lies outside the timed window, and the record's
`loading_seconds` stays the time of the session's first load, so loading is
treated as it is for llama.cpp and MLX: no timed run contains a load. What
differs is that the runner enters every timed run having served no request,
where the processes of the other two projects enter theirs warm; whatever a
runner spends on its first request beyond the prompt processing itself lies
inside every timed run alike. The probe found no such cost: on a fresh MLX
runner a 15-token prompt took 0.207 s and the third short prompt on the same
runner 0.207 s; on a fresh llama.cpp runner 601 tokens took 1.681 s, within
the rate of 215 tokens per second it processed the 11 870-token prompt at.
Every load of the adapter starts a new runner: a runner the server still
holds for the tag, left by a session that ended without its unload, is
unloaded first, so that the session's first run is on a fresh runner too.

The bound on cached tokens. The first run of the session is the measurement
of what the requests share: on a fresh runner its first request reports 0
cached tokens (the adapter refuses a session whose first run reports more,
because the runner then was not fresh) and every later request at most the
shared system message under its template (30 for the 14B set, 28 for the 9B
set on 2026-11-11). The largest figure of that run is the bound: a request
of any later run that reports more cached tokens stops the session with
`AdapterError`, naming the run and the request, so that a cache hit never
enters a record silently. The record states the mechanism under
`settings.server.prompt_cache`.

Server settings. ax-k2-1 keeps the class `local-32gb` on the reference
machine, whose server runs with `OLLAMA_CONTEXT_LENGTH=32768` and no other
variable; `make ollama-serve` restarts the server that way and
`make ollama-restore` puts the previous one back. The adapter does not start
the server. After every load it reads `/api/ps` and refuses the session when
the loaded model does not report that context, because the figures would then
belong to another server configuration. The load call itself sets
`keep_alive` -1 (`LOAD_KEEP_ALIVE`), so that the runner stays loaded for the
whole session as the protocol requires; `unload` sets it to 0.

Tag, variant and runner. `ollama list` and `/api/tags` show `ministral-3:14b`
once per variant (`llamacpp` and `ggml`), so the adapter never takes the first
row of a tag: it picks the variant whose digest the manifest names and refuses
a tag whose variants it cannot tell apart. `ollama show` prints no runner line
for `qwen3.5:9b`; the runner is read from `details.runner` of `/api/show`, from
the chosen row of `/api/tags` and from `/api/ps` for the loaded model, and the
text of `ollama show` is recorded as the settings it states, among them the
parameters stored with the model, which ax-k2-1 does not override.

The process the readers read. The server runs each model in a runner process
of its own, a child of `ollama serve` (`ollama runner --model <tag>` for the
MLX runner, `llama-server --model <blob>` for the llama.cpp runner, seen on
2026-11-10 with Ollama 0.40.0). `process_id` names that child, found as the
single child of the process that listens on the endpoint's port, and names
the new child after every `fresh_start`; the record's `runner_process` is
the runner of the session's first load. It is no child of the harness, so
`unload` returns `None` and the record's peak resident size is the largest
sample the readers took between the runs.

Times. The endpoint reports no duration, so `load`, `run` and
`first_piece_times` return the wall time the adapter measured around its
calls over the loopback interface: the project is charged for the hop from
the harness to its server, which no other project is. The hop is a local HTTP
round trip per request against seconds of generation per request.

Scores. The endpoint returns no next-token scores, so the adapter implements
neither `results` nor `most_likely_tokens`: the closeness of Ollama's two
files is measured through candidates of llama.cpp and MLX that stand in for
it (plan steps 15 and 17). The record states this under `project_details`.

Token rule. Per request the adapter reports `usage.prompt_tokens`,
`usage.completion_tokens` and the stop cause mapped from `finish_reason`:
`length` is the limit, `stop` the end token. The endpoint's own value and the
cached prompt tokens stay in the request's `details`. The protocol runner
then applies the rule: met when the count equals `max_tokens` and the cause
is the limit.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

from bench.harness.adapters.base import (
    DEFAULT_CONFIGURATION,
    STOP_END_TOKEN,
    STOP_LIMIT,
    Adapter,
    AdapterContext,
    AdapterContractError,
    AdapterError,
    CannotRun,
    DoesNotTakePart,
    ModelFile,
    ProjectInfo,
    RequestOutcome,
    RunResult,
)
from bench.harness.requests import KIND_GENERATE, GenerateRequest, Request

PROJECT = "ollama"

# The endpoint ax-k2-1 calls (`ax:codebase/config/llm-class-examples/local-32gb.yaml`).
ENDPOINT = "http://127.0.0.1:11434"
CHAT_PATH = "/v1/chat/completions"

# The server setting of ax-k2-1's class `local-32gb`, and the target that applies it.
CONTEXT_LENGTH = 32768
SERVER_TARGET = "make ollama-serve"

# The keep-alive the adapter's own load call sets: -1 keeps the runner loaded
# until `unload` sends 0. Without it the server's default of five minutes
# unloads the runner between Ollama's turns of an alternating session, as the
# first baseline session of qwen3.5:9b showed on 2026-11-11, and the next
# request loads a new runner process whose pid the readers do not know. The
# chat requests still carry none of it: a request without the field leaves the
# runner's keep-alive as the load set it (`/api/ps` `expires_at`, read on
# 2026-11-11 against Ollama 0.40.0).
LOAD_KEEP_ALIVE = -1

# The fields ax-k2-1 sends beside `model`, `messages` and `max_tokens`.
REASONING_EFFORT = "none"
REQUEST_FIELDS = ("model", "messages", "max_tokens", "temperature", "reasoning_effort")

# How the endpoint's `finish_reason` reads as a stop cause of the record. The
# requests send no stop sequence, so `stop` is the end token.
FINISH_REASONS: Mapping[str, str] = {"length": STOP_LIMIT, "stop": STOP_END_TOKEN}

# A request of the 14B set generates 857 tokens after a prompt of 11 500 on a
# 14B model; a generous bound, after which the server is taken as stuck.
REQUEST_TIMEOUT_SECONDS = 3600.0
CALL_TIMEOUT_SECONDS = 600.0
UNLOAD_WAIT_SECONDS = 60.0

# The template variable the request sets of the 9B model carry; on this
# endpoint it is expressed by `reasoning_effort` `none`, which is sent anyway.
_TEMPLATE_VARS_EXPRESSED = ({}, {"enable_thinking": False})

_DIGEST_PREFIX = "sha256:"
_FROM_LINE = re.compile(r"^FROM\s+(\S+)\s*$", re.MULTILINE)


def create(context: AdapterContext) -> Adapter:
    model = context.model
    table = model.get("ollama")
    if table is None:
        raise DoesNotTakePart(f"ax-k2-1 runs {model['name']} not through Ollama")
    if model["kind"] != KIND_GENERATE:
        raise DoesNotTakePart(
            f"ax-k2-1 runs only generative models through Ollama; {model['name']} has the kind {model['kind']}"
        )
    if context.configuration not in (None, DEFAULT_CONFIGURATION):
        raise CannotRun(
            f"Ollama has the single configuration {DEFAULT_CONFIGURATION}, not {context.configuration}"
        )
    for request in context.request_set.requests:
        if isinstance(request, GenerateRequest) and dict(request.template_vars) not in _TEMPLATE_VARS_EXPRESSED:
            raise CannotRun(
                f"request {request.id} carries template_vars {dict(request.template_vars)}, which the endpoint "
                f"{CHAT_PATH} has no field for; it expresses enable_thinking=false by reasoning_effort none only"
            )
    return OllamaAdapter(table=table, model_name=model["name"], host=SystemHost(ENDPOINT))


# --- What the adapter reads from the machine ------------------------------------


@dataclass(frozen=True)
class ProcessRow:
    pid: int
    ppid: int
    command: str


class SystemHost:
    """The server over HTTP, the `ollama` command, the process table and the
    file system. The tests hand the adapter a stand-in with the same calls."""

    def __init__(self, endpoint: str) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.port = urllib.parse.urlsplit(self.endpoint).port or 80

    def json(self, method: str, path: str, body: Mapping[str, Any] | None, timeout: float) -> Any:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint + path, data=data, method=method, headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace").strip()
            raise AdapterError(f"ollama: {method} {path} answered {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise AdapterError(
                f"ollama: {method} {path} at {self.endpoint} failed: {error}; is the server running ({SERVER_TARGET})?"
            ) from error
        try:
            return json.loads(text)
        except json.JSONDecodeError as error:
            raise AdapterError(f"ollama: {method} {path} answered no JSON: {error}") from error

    def stream(self, path: str, body: Mapping[str, Any], timeout: float) -> Iterator[str]:
        """The lines of a streamed answer, as the server sends them."""
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint + path, data=data, method="POST", headers={"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                for raw in response:
                    yield raw.decode("utf-8").rstrip("\r\n")
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace").strip()
            raise AdapterError(f"ollama: POST {path} answered {error.code}: {detail}") from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise AdapterError(f"ollama: streamed POST {path} failed: {error}") from error

    def command(self, arguments: Sequence[str]) -> str:
        executable = shutil.which(arguments[0])
        if executable is None:
            raise AdapterError(f"ollama: the command {arguments[0]} is not installed")
        try:
            completed = subprocess.run(
                [executable, *arguments[1:]], capture_output=True, text=True, timeout=CALL_TIMEOUT_SECONDS
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise AdapterError(f"ollama: {' '.join(arguments)} could not be run: {error}") from error
        if completed.returncode != 0:
            raise AdapterError(
                f"ollama: {' '.join(arguments)} exited {completed.returncode}: {completed.stderr.strip()}"
            )
        return completed.stdout

    def processes(self) -> Sequence[ProcessRow]:
        rows = []
        for line in self.command(["ps", "-axo", "pid=,ppid=,command="]).splitlines():
            parts = line.split(None, 2)
            if len(parts) < 2:
                continue
            rows.append(ProcessRow(int(parts[0]), int(parts[1]), parts[2] if len(parts) > 2 else ""))
        return rows

    def listener_pid(self) -> int | None:
        """The process that listens on the endpoint's port, or None."""
        try:
            output = self.command(["lsof", "-nP", f"-iTCP:{self.port}", "-sTCP:LISTEN", "-t"])
        except AdapterError:
            # lsof exits 1 when nothing matches.
            return None
        pids = [int(token) for token in output.split()]
        return pids[0] if pids else None

    def file_size(self, path: str) -> int | None:
        file = Path(path).expanduser()
        return file.stat().st_size if file.is_file() else None


# --- Pure functions, tested without a server ------------------------------------


def chat_body(request: GenerateRequest, tag: str) -> dict:
    """The request body, with exactly the fields ax-k2-1 sends."""
    temperature = request.temperature
    if float(temperature).is_integer():
        temperature = int(temperature)
    return {
        "model": tag,
        "messages": [{"role": message.role, "content": message.content} for message in request.messages],
        "max_tokens": request.max_tokens,
        "temperature": temperature,
        "reasoning_effort": REASONING_EFFORT,
    }


def stop_cause_of(finish_reason: Any) -> str:
    try:
        return FINISH_REASONS[finish_reason]
    except (KeyError, TypeError):
        raise AdapterError(
            f"ollama: the endpoint reports the finish_reason {finish_reason!r}, which maps to no stop cause"
        ) from None


def digest_hex(digest: str) -> str:
    """A digest without its `sha256:` prefix."""
    return digest[len(_DIGEST_PREFIX):] if digest.startswith(_DIGEST_PREFIX) else digest


def select_variant(tags: Sequence[Mapping[str, Any]], table: Mapping[str, Any]) -> Mapping[str, Any]:
    """The row of `/api/tags` for the manifest's tag and variant. A tag with
    several variants needs `variant_digest` in the manifest; a single variant
    must carry the manifest's `id` as the start of its digest."""
    tag = table["tag"]
    rows = [row for row in tags if row.get("name") == tag]
    if not rows:
        raise CannotRun(f"the server holds no model under the tag {tag}")
    wanted = table.get("variant_digest")
    if wanted is not None:
        matching = [row for row in rows if digest_hex(str(row.get("digest", ""))) == digest_hex(wanted)]
        if len(matching) != 1:
            raise AdapterError(
                f"ollama: {len(matching)} variant(s) of {tag} carry the digest {wanted} the manifest names; "
                f"the server lists {', '.join(str(row.get('digest')) for row in rows)}"
            )
        row = matching[0]
    else:
        if len(rows) != 1:
            raise AdapterError(
                f"ollama: the tag {tag} holds {len(rows)} variants and the manifest names no variant_digest"
            )
        row = rows[0]
    digest = digest_hex(str(row.get("digest", "")))
    if not digest.startswith(table["id"]):
        raise AdapterError(f"ollama: the digest {digest} of {tag} does not start with the manifest's id {table['id']}")
    runner = (row.get("details") or {}).get("runner")
    if runner != table["runner"]:
        raise AdapterError(f"ollama: {tag} runs on the runner {runner!r}; the manifest records {table['runner']!r}")
    return row


def parse_parameters(text: str) -> dict[str, str]:
    """The `parameters` text of `/api/show`: one `name value` per line."""
    parameters: dict[str, str] = {}
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2:
            parameters[parts[0]] = parts[1].strip()
    return parameters


def outcome_of(request: GenerateRequest, reply: Mapping[str, Any]) -> RequestOutcome:
    """One request's outcome from the endpoint's answer."""
    try:
        choice = reply["choices"][0]
        usage = reply["usage"]
        prompt_tokens = usage["prompt_tokens"]
        generated = usage["completion_tokens"]
    except (KeyError, IndexError, TypeError) as error:
        raise AdapterError(f"ollama: the answer to request {request.id} lacks {error}") from error
    finish_reason = choice.get("finish_reason")
    message = choice.get("message") or {}
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    return RequestOutcome(
        request.id,
        prompt_tokens=prompt_tokens,
        generated_tokens=generated,
        stop_cause=stop_cause_of(finish_reason),
        details={
            "finish_reason": finish_reason,
            "cached_prompt_tokens": cached,
            "content_characters": len(message.get("content") or ""),
            "reasoning_characters": len(message.get("reasoning") or message.get("reasoning_content") or ""),
        },
    )


def checked_cached_tokens(outcomes: Sequence[RequestOutcome], run: int, bound: int | None) -> int:
    """The cached prompt tokens of a run against the bound, and the bound the
    run leaves. Run 1 sets it: on a fresh runner its first request shares
    nothing and reports 0, and its largest figure is what the requests share,
    the system message. Every later run is held to that bound; a request
    above it was served from the cache, which the protocol forbids."""
    figures = []
    for outcome in outcomes:
        cached = outcome.details.get("cached_prompt_tokens")
        if type(cached) is not int or cached < 0:
            raise AdapterError(
                f"ollama: the answer to request {outcome.request_id} in run {run} reports no cached prompt tokens "
                f"({cached!r}); without the figure a cache hit could enter the record unseen"
            )
        figures.append((outcome.request_id, cached))
    if bound is None:
        first_id, first = figures[0]
        if first != 0:
            raise AdapterError(
                f"ollama: request {first_id}, the first of the session's first run, reports {first} cached prompt "
                "tokens; the runner held a cache before the session, so the run does not measure what the "
                "requests share"
            )
        return max(cached for _, cached in figures)
    for request_id, cached in figures:
        if cached > bound:
            raise AdapterError(
                f"ollama: request {request_id} in run {run} reports {cached} cached prompt tokens, more than the "
                f"{bound} the shared system message takes (the largest figure of run 1); the runner served the "
                "prompt from its cache, which the protocol forbids (issue 261112-0706)"
            )
    return bound


def runner_process(rows: Sequence[ProcessRow], server_pid: int) -> ProcessRow:
    """The single child of the server: the runner that holds the loaded model."""
    children = [row for row in rows if row.ppid == server_pid]
    if len(children) != 1:
        raise AdapterError(
            f"ollama: the server (pid {server_pid}) has {len(children)} child process(es), not the one runner: "
            + "; ".join(f"{row.pid} {row.command}" for row in children)
        )
    return children[0]


def blob_path(modelfile: str, digest: str) -> str | None:
    """The `FROM` line of the modelfile that names the blob with this digest."""
    suffix = "sha256-" + digest_hex(digest)
    for path in _FROM_LINE.findall(modelfile):
        if path.endswith(suffix):
            return path
    return None


# --- The adapter -------------------------------------------------------------------


class OllamaAdapter(Adapter):
    project = PROJECT
    configuration = DEFAULT_CONFIGURATION

    def __init__(self, *, table: Mapping[str, Any], model_name: str, host: Any) -> None:
        self._table = table
        self._tag = table["tag"]
        self._model_name = model_name
        self._host = host
        self._loaded: Mapping[str, Any] | None = None
        self._runner: ProcessRow | None = None
        # The runs taken so far, and the bound the first one sets: the most
        # cached prompt tokens a request may report, the shared system message.
        self._runs = 0
        self._cached_bound: int | None = None

    # --- Loading ------------------------------------------------------------------

    def load(self) -> float:
        if self._loaded is not None:
            raise AdapterContractError("ollama: load called while the model is loaded")
        # A runner the server still holds for the tag would serve the prompts
        # it cached in an earlier session; every load starts a new one.
        if self._listed():
            self._unload_runner()
        started = time.perf_counter()
        reply = self._host.json(
            "POST", "/api/generate", {"model": self._tag, "keep_alive": LOAD_KEEP_ALIVE}, CALL_TIMEOUT_SECONDS
        )
        seconds = time.perf_counter() - started
        if reply.get("done_reason") != "load":
            raise AdapterError(f"ollama: loading {self._tag} answered {reply}, not done_reason load")
        self._loaded = self._loaded_entry()
        server_pid = self._host.listener_pid()
        if server_pid is None:
            raise AdapterError(f"ollama: no process listens on the endpoint {self._host.endpoint}")
        self._runner = runner_process(self._host.processes(), server_pid)
        return seconds

    def _loaded_entry(self) -> Mapping[str, Any]:
        """The entry of `/api/ps` for the tag, checked against the manifest
        and the server setting of the class."""
        reply = self._host.json("GET", "/api/ps", None, CALL_TIMEOUT_SECONDS)
        entries = [entry for entry in reply.get("models", []) if entry.get("name") == self._tag]
        if len(entries) != 1:
            raise AdapterError(f"ollama: /api/ps lists {self._tag} {len(entries)} times after the load")
        entry = entries[0]
        wanted = self._table.get("variant_digest")
        digest = digest_hex(str(entry.get("digest", "")))
        if wanted is not None and digest != digest_hex(wanted):
            raise AdapterError(
                f"ollama: the loaded variant of {self._tag} has the digest {digest}; the manifest names {wanted}"
            )
        if not digest.startswith(self._table["id"]):
            raise AdapterError(
                f"ollama: the loaded digest {digest} of {self._tag} does not start with the manifest's id {self._table['id']}"
            )
        if entry.get("runner") != self._table["runner"]:
            raise AdapterError(
                f"ollama: {self._tag} is loaded on the runner {entry.get('runner')!r}; the manifest records {self._table['runner']!r}"
            )
        if entry.get("context_length") != CONTEXT_LENGTH:
            raise AdapterError(
                f"ollama: {self._tag} is loaded with the context {entry.get('context_length')!r}, not "
                f"{CONTEXT_LENGTH} as ax-k2-1's class sets it; restart the server with {SERVER_TARGET}"
            )
        return entry

    def process_id(self) -> int:
        if self._runner is None:
            raise AdapterContractError("ollama: process identifier asked while no model is loaded")
        return self._runner.pid

    def unload(self) -> int | None:
        if self._loaded is None:
            raise AdapterContractError("ollama: unload called while no model is loaded")
        self._loaded = None
        self._runner = None
        self._unload_runner()
        return None

    def fresh_start(self) -> None:
        """A new runner for the next run: the old one goes with its prompt
        cache. Outside the timed window; the runner's loading time is not
        recorded."""
        if self._loaded is None:
            raise AdapterContractError("ollama: fresh start asked while no model is loaded")
        self.unload()
        self.load()

    def _unload_runner(self) -> None:
        """Send `keep_alive` 0 and wait until `/api/ps` no longer lists the tag."""
        reply = self._host.json(
            "POST", "/api/generate", {"model": self._tag, "keep_alive": 0}, CALL_TIMEOUT_SECONDS
        )
        if reply.get("done_reason") != "unload":
            raise AdapterError(f"ollama: unloading {self._tag} answered {reply}, not done_reason unload")
        deadline = time.monotonic() + UNLOAD_WAIT_SECONDS
        while self._listed():
            if time.monotonic() >= deadline:
                raise AdapterError(f"ollama: {self._tag} is still loaded {UNLOAD_WAIT_SECONDS:.0f} s after the unload")
            time.sleep(0.2)

    def _listed(self) -> bool:
        """Whether `/api/ps` lists the tag as loaded."""
        listed = self._host.json("GET", "/api/ps", None, CALL_TIMEOUT_SECONDS).get("models", [])
        return any(entry.get("name") == self._tag for entry in listed)

    # --- What the server reports -----------------------------------------------------

    def info(self) -> ProjectInfo:
        if self._loaded is None or self._runner is None:
            raise AdapterContractError("ollama: info asked while no model is loaded")
        version = self._host.json("GET", "/api/version", None, CALL_TIMEOUT_SECONDS).get("version")
        if not isinstance(version, str) or not version:
            raise AdapterError("ollama: /api/version names no version")
        tags = self._host.json("GET", "/api/tags", None, CALL_TIMEOUT_SECONDS).get("models", [])
        variant = select_variant(tags, self._table)
        show = self._host.json("POST", "/api/show", {"model": self._tag}, CALL_TIMEOUT_SECONDS)
        show_details = show.get("details") or {}
        if show_details.get("runner") != self._table["runner"]:
            raise AdapterError(
                f"ollama: /api/show names the runner {show_details.get('runner')!r} for {self._tag}; "
                f"the manifest records {self._table['runner']!r}"
            )
        if show_details.get("quantization_level") != self._table["quantisation"]:
            raise AdapterError(
                f"ollama: /api/show names the quantisation {show_details.get('quantization_level')!r} for "
                f"{self._tag}; the manifest records {self._table['quantisation']!r}"
            )
        show_text = self._host.command(["ollama", "show", self._tag])
        ps_text = self._host.command(["ollama", "ps"])
        digest = digest_hex(str(variant["digest"]))
        model_files = [ModelFile(path=self._tag, sha256=digest)]
        blob = self._table.get("model_blob_digest")
        if blob is not None:
            path = blob_path(show.get("modelfile") or "", blob)
            if path is None:
                raise AdapterError(f"ollama: no FROM line of the modelfile of {self._tag} names the blob {blob}")
            size = self._host.file_size(path)
            if size != self._table["model_blob_size"]:
                raise AdapterError(
                    f"ollama: the blob {path} has {size} bytes; the manifest records {self._table['model_blob_size']}"
                )
            model_files.append(ModelFile(path=path, sha256=digest_hex(blob)))
        loaded = self._loaded
        settings = {
            "endpoint": self._host.endpoint + CHAT_PATH,
            "stream": False,
            "request_fields": list(REQUEST_FIELDS),
            "temperature": 0,
            "reasoning_effort": REASONING_EFFORT,
            "response_format": None,
            "template_vars": "no field of the endpoint; enable_thinking=false is expressed by reasoning_effort none",
            "server": {
                "OLLAMA_CONTEXT_LENGTH": CONTEXT_LENGTH,
                "context_length_applied": loaded.get("context_length"),
                "class": "local-32gb",
                "prompt_cache": {
                    "server": "on, the server's default; the cached prompt tokens of every answer are recorded",
                    "between_runs": (
                        "dropped: before every timed run and before the streamed pass the runner is unloaded "
                        "(keep_alive 0) and loaded again (keep_alive -1), outside the timed window, so that "
                        "every timed run processes its prompts as the other projects do; the user's ruling of "
                        "2026-11-12, issue 261112-0706"
                    ),
                    "bound": (
                        "a request that reports more cached prompt tokens than the largest figure of the "
                        "session's first run, which is the shared system message, stops the session"
                    ),
                },
                "keep_alive": {
                    "load": LOAD_KEEP_ALIVE,
                    "unload": 0,
                    "requests": "no field; the runner keeps the keep-alive the load set",
                },
            },
            "stored_parameters": parse_parameters(show.get("parameters") or ""),
            "show": {
                "text": show_text,
                "details": dict(show_details),
                "capabilities": list(show.get("capabilities") or []),
                "parameters": show.get("parameters") or "",
            },
            "ps": {"text": ps_text, "api": dict(loaded)},
            "timing": "wall time around the HTTP calls over the loopback interface; the endpoint reports no duration",
        }
        details = {
            "runner": loaded.get("runner"),
            "variant_digest": _DIGEST_PREFIX + digest,
            "variants": [
                {"digest": _DIGEST_PREFIX + digest_hex(str(row.get("digest", ""))), "runner": (row.get("details") or {}).get("runner")}
                for row in tags
                if row.get("name") == self._tag
            ],
            "quantisation": show_details.get("quantization_level"),
            "size": loaded.get("size"),
            "size_vram": loaded.get("size_vram"),
            "context_length": loaded.get("context_length"),
            "runner_process": {
                "pid": self._runner.pid,
                "command": self._runner.command,
                "note": "the runner of the session's first load; every fresh start before a timed run replaces it",
            },
            "next_token_scores": (
                f"not readable through {CHAT_PATH}; the closeness of this file is measured through a candidate of "
                "llama.cpp or MLX that stands in for Ollama (plan steps 15 and 17)"
            ),
        }
        return ProjectInfo(version=version, settings=settings, model_files=tuple(model_files), details=details)

    # --- The requests -------------------------------------------------------------------

    def run(self, requests: Sequence[Request]) -> RunResult:
        if self._loaded is None:
            raise AdapterContractError("ollama: run called while no model is loaded")
        outcomes = []
        started = time.perf_counter()
        for request in requests:
            reply = self._host.json("POST", CHAT_PATH, chat_body(_generation(request), self._tag), REQUEST_TIMEOUT_SECONDS)
            outcomes.append(outcome_of(request, reply))
        seconds = time.perf_counter() - started
        self._runs += 1
        self._cached_bound = checked_cached_tokens(outcomes, self._runs, self._cached_bound)
        return RunResult(seconds=seconds, outcomes=tuple(outcomes))

    def first_piece_times(self, requests: Sequence[Request]) -> Sequence[float]:
        if self._loaded is None:
            raise AdapterContractError("ollama: streamed pass called while no model is loaded")
        times = []
        for request in requests:
            body = {**chat_body(_generation(request), self._tag), "stream": True}
            started = time.perf_counter()
            first: float | None = None
            for line in self._host.stream(CHAT_PATH, body, REQUEST_TIMEOUT_SECONDS):
                if not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
                if first is not None:
                    continue
                try:
                    chunk = json.loads(payload)
                    delta = chunk["choices"][0].get("delta") or {}
                except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
                    raise AdapterError(f"ollama: a streamed chunk for request {request.id} is malformed: {error}") from error
                if delta.get("content"):
                    first = time.perf_counter() - started
            if first is None:
                raise AdapterError(f"ollama: the streamed answer to request {request.id} carried no text")
            times.append(first)
        return times


def _generation(request: Request) -> GenerateRequest:
    if not isinstance(request, GenerateRequest):
        raise AdapterContractError(f"ollama: a request of the kind {request.kind} cannot be sent to the chat endpoint")
    return request
