"""The Ollama adapter without a server: the request body, the finish-reason
mapping, the variant selection, the `DoesNotTakePart` path, and a dry
session over a fake host that answers as Ollama 0.40.0 did on 2026-11-10."""

from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import protocol, readers, records
from bench.harness.adapters import ollama
from bench.harness.adapters.base import (
    AdapterContext,
    AdapterContractError,
    AdapterError,
    CannotRun,
    DoesNotTakePart,
    ModelFile,
)
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import (
    GENERATE_LINES,
    FakeSampler,
    generate_set,
    ready_machine,
    request_bytes,
)

TAG = "tiny:1b"
VARIANT = "129e04c05b56" + "a" * 52
OTHER_VARIANT = "ea48518bc8c1" + "b" * 52
BLOB = "ed0048213f90" + "c" * 52
BLOB_PATH = f"/Users/someone/.ollama/models/blobs/sha256-{BLOB}"

TWO_VARIANTS = {
    "tag": TAG,
    "id": "129e04c05b56",
    "runner": "llamacpp",
    "quantisation": "Q4_K_M",
    "variant_digest": "sha256:" + VARIANT,
    "model_blob_digest": "sha256:" + BLOB,
    "model_blob_size": 8236880608,
}
ONE_VARIANT = {"tag": "small:9b", "id": "d63f830f28d5", "runner": "mlx", "quantisation": "nvfp4"}

GENERATIVE_MODEL = {"name": TAG, "dir": "tiny-1b", "kind": "generate", "ollama": TWO_VARIANTS}
ENCODER_MODEL = {"name": "tiny-embedder", "dir": "tiny-embedder", "kind": "embed"}


def tags_row(name: str, digest: str, runner: str) -> dict:
    return {"name": name, "model": name, "digest": digest, "details": {"runner": runner, "quantization_level": "Q4_K_M"}}


def chat_reply(prompt_tokens: int, completion_tokens: int, finish_reason: str, cached: int = 0) -> dict:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": TAG,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "x" * completion_tokens}, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


class FakeHost:
    """Answers as the server and the machine did; records every call."""

    endpoint = "http://127.0.0.1:11434"

    def __init__(self, *, context_length: int = ollama.CONTEXT_LENGTH, children: int = 1) -> None:
        self.calls: list[tuple] = []
        self.loaded = False
        self.context_length = context_length
        self.children = children
        # Every load starts a new runner with a new process identifier.
        self.loads = 0
        # One scripted chat answer per request, in order; `length` by default.
        self.chat_replies: list[dict] = []

    def json(self, method: str, path: str, body: Mapping[str, Any] | None, timeout: float) -> Any:
        self.calls.append((method, path, None if body is None else json.loads(json.dumps(body))))
        if (method, path) == ("GET", "/api/version"):
            return {"version": "0.40.0"}
        if (method, path) == ("GET", "/api/tags"):
            return {
                "models": [
                    tags_row("other:7b", "9" * 64, "ggml"),
                    tags_row(TAG, VARIANT, "llamacpp"),
                    tags_row(TAG, OTHER_VARIANT, "ggml"),
                ]
            }
        if (method, path) == ("POST", "/api/show"):
            return {
                "modelfile": f"# Modelfile\nFROM {BLOB_PATH}\nFROM /Users/someone/.ollama/models/blobs/sha256-595d\n",
                "parameters": "temperature                    0.15",
                "details": {"format": "gguf", "quantization_level": "Q4_K_M", "runner": "llamacpp"},
                "capabilities": ["completion", "vision", "tools"],
            }
        if (method, path) == ("GET", "/api/ps"):
            if not self.loaded:
                return {"models": []}
            return {
                "models": [
                    {
                        "name": TAG,
                        "model": TAG,
                        "size": 13644458884,
                        "digest": VARIANT,
                        "details": {"format": "gguf", "quantization_level": "Q4_K_M"},
                        "expires_at": "2026-11-10T14:03:29+01:00",
                        "size_vram": 13644458884,
                        "context_length": self.context_length,
                        "runner": "llamacpp",
                    }
                ]
            }
        if (method, path) == ("POST", "/api/generate"):
            assert body is not None and body["model"] == TAG
            if body.get("keep_alive") == 0:
                self.loaded = False
                return {"model": TAG, "response": "", "done": True, "done_reason": "unload"}
            if not self.loaded:
                self.loads += 1
            self.loaded = True
            return {"model": TAG, "response": "", "done": True, "done_reason": "load"}
        if (method, path) == ("POST", ollama.CHAT_PATH):
            assert self.loaded, "a chat request before the load"
            if self.chat_replies:
                return self.chat_replies.pop(0)
            return chat_reply(100, body["max_tokens"], "length")
        raise AssertionError(f"unexpected call {method} {path}")

    def stream(self, path: str, body: Mapping[str, Any], timeout: float):
        self.calls.append(("STREAM", path, json.loads(json.dumps(body))))
        chunks = [
            {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": None}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]},
        ]
        for chunk in chunks:
            yield "data: " + json.dumps(chunk)
            yield ""
        yield "data: [DONE]"

    def command(self, arguments: Sequence[str]) -> str:
        self.calls.append(("COMMAND", " ".join(arguments), None))
        if arguments[:2] == ["ollama", "show"]:
            return "  Model\n    runner    llamacpp\n  Parameters\n    temperature    0.15\n"
        if arguments[:2] == ["ollama", "ps"]:
            return "NAME    ID    SIZE    PROCESSOR    CONTEXT    RUNNER    UNTIL\ntiny:1b 129e04c05b56 13 GB 100% GPU 32768 llamacpp 4 minutes from now\n"
        raise AssertionError(f"unexpected command {arguments}")

    def processes(self) -> Sequence[ollama.ProcessRow]:
        rows = [ollama.ProcessRow(1, 0, "/sbin/launchd"), ollama.ProcessRow(700, 1, "ollama serve")]
        first = 800 + 10 * max(self.loads - 1, 0)
        for index in range(self.children):
            rows.append(ollama.ProcessRow(first + index, 700, f"llama-server --model {BLOB_PATH} --port {5000 + index}"))
        return rows

    def listener_pid(self) -> int | None:
        return 700

    def file_size(self, path: str) -> int | None:
        return 8236880608 if path == BLOB_PATH else None


class StubReaders:
    """Readers for a process the harness did not start."""

    def gpu_time_ns(self, pid: int) -> int:
        return 5_000

    def memory(self, pid: int) -> readers.ProcessMemory:
        return readers.ProcessMemory(peak_footprint_bytes=2**30, footprint_bytes=2**30, resident_bytes=2**29)

    def start_system_gpu_sampler(self) -> FakeSampler:
        return FakeSampler((10.0, 20.0))


def context(model: Mapping[str, Any], configuration: str | None = None, request_set=None) -> AdapterContext:
    return AdapterContext(
        model=model,
        manifest=None,
        request_set=request_set or generate_set(),
        repository_root=Path("."),
        configuration=configuration,
    )


class CreateTest(unittest.TestCase):
    def test_a_model_without_an_ollama_table_does_not_take_part(self):
        with self.assertRaises(DoesNotTakePart) as raised:
            ollama.create(context(ENCODER_MODEL))
        self.assertIn("tiny-embedder", str(raised.exception))

    def test_an_encoder_with_a_table_does_not_take_part_either(self):
        with self.assertRaises(DoesNotTakePart):
            ollama.create(context({**ENCODER_MODEL, "ollama": ONE_VARIANT}))

    def test_the_single_configuration_is_default(self):
        adapter = ollama.create(context(GENERATIVE_MODEL))
        self.assertEqual(adapter.project, "ollama")
        self.assertEqual(adapter.configuration, "default")
        self.assertEqual(ollama.create(context(GENERATIVE_MODEL, "default")).configuration, "default")
        with self.assertRaises(CannotRun):
            ollama.create(context(GENERATIVE_MODEL, "q8"))
        self.assertFalse(hasattr(ollama, "candidates"))

    def test_template_vars_the_endpoint_cannot_express_refuse_the_model(self):
        def with_vars(template_vars: dict):
            lines = [{**line, "template_vars": template_vars} for line in GENERATE_LINES]
            return parse_request_bytes(request_bytes(lines), "generate/requests.jsonl")

        ollama.create(context(GENERATIVE_MODEL, request_set=with_vars({"enable_thinking": False})))
        with self.assertRaises(CannotRun) as raised:
            ollama.create(context(GENERATIVE_MODEL, request_set=with_vars({"enable_thinking": True})))
        self.assertIn("template_vars", str(raised.exception))

    def test_the_scores_calls_are_not_implemented(self):
        adapter = ollama.create(context(GENERATIVE_MODEL))
        with self.assertRaises(NotImplementedError):
            adapter.results(generate_set().requests)
        with self.assertRaises(NotImplementedError):
            adapter.most_likely_tokens([[1, 2, 3]])


class RequestBodyTest(unittest.TestCase):
    def test_exactly_the_fields_ax_k2_1_sends(self):
        request = generate_set().requests[0]
        body = ollama.chat_body(request, TAG)
        self.assertEqual(
            body,
            {
                "model": TAG,
                "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u1"}],
                "max_tokens": 5,
                "temperature": 0,
                "reasoning_effort": "none",
            },
        )
        self.assertEqual(tuple(body), ollama.REQUEST_FIELDS)
        self.assertIs(type(body["temperature"]), int)
        self.assertNotIn("response_format", body)
        self.assertNotIn("stream", body)


class FinishReasonTest(unittest.TestCase):
    def test_length_is_the_limit_and_stop_the_end_token(self):
        self.assertEqual(ollama.stop_cause_of("length"), "limit")
        self.assertEqual(ollama.stop_cause_of("stop"), "end_token")

    def test_any_other_value_is_refused_rather_than_mapped(self):
        for value in ("tool_calls", None, "content_filter"):
            with self.assertRaises(AdapterError):
                ollama.stop_cause_of(value)

    def test_the_outcome_carries_the_endpoints_own_values(self):
        request = generate_set().requests[0]
        outcome = ollama.outcome_of(request, chat_reply(29, 8, "length", cached=24))
        self.assertEqual(outcome.request_id, "g-001")
        self.assertEqual((outcome.prompt_tokens, outcome.generated_tokens, outcome.stop_cause), (29, 8, "limit"))
        self.assertEqual(outcome.details["finish_reason"], "length")
        self.assertEqual(outcome.details["cached_prompt_tokens"], 24)
        self.assertEqual(outcome.details["content_characters"], 8)
        self.assertEqual(outcome.details["reasoning_characters"], 0)
        early = ollama.outcome_of(request, chat_reply(29, 3, "stop"))
        self.assertEqual((early.generated_tokens, early.stop_cause), (3, "end_token"))

    def test_an_answer_without_usage_is_refused(self):
        with self.assertRaises(AdapterError):
            ollama.outcome_of(generate_set().requests[0], {"choices": [{"message": {}, "finish_reason": "stop"}]})


class VariantSelectionTest(unittest.TestCase):
    rows = [tags_row(TAG, VARIANT, "llamacpp"), tags_row(TAG, OTHER_VARIANT, "ggml")]

    def test_the_variant_the_manifest_names_is_chosen_and_never_the_first_row(self):
        reversed_rows = list(reversed(self.rows))
        self.assertEqual(ollama.select_variant(reversed_rows, TWO_VARIANTS)["digest"], VARIANT)
        self.assertEqual(ollama.select_variant(self.rows, TWO_VARIANTS)["digest"], VARIANT)

    def test_two_variants_without_a_named_digest_are_refused(self):
        table = {key: value for key, value in TWO_VARIANTS.items() if key != "variant_digest"}
        with self.assertRaises(AdapterError):
            ollama.select_variant(self.rows, table)

    def test_a_single_variant_must_carry_the_manifests_id(self):
        row = tags_row("small:9b", "d63f830f28d5" + "e" * 52, "mlx")
        self.assertEqual(ollama.select_variant([row], ONE_VARIANT), row)
        with self.assertRaises(AdapterError):
            ollama.select_variant([tags_row("small:9b", "f" * 64, "mlx")], ONE_VARIANT)

    def test_the_runner_must_match_the_manifest(self):
        with self.assertRaises(AdapterError):
            ollama.select_variant([tags_row(TAG, VARIANT, "ggml")], TWO_VARIANTS)

    def test_a_tag_the_server_does_not_hold_cannot_run(self):
        with self.assertRaises(CannotRun):
            ollama.select_variant([tags_row("other:7b", "9" * 64, "ggml")], TWO_VARIANTS)

    def test_the_blob_is_found_by_its_digest_in_the_modelfile(self):
        modelfile = f"FROM {BLOB_PATH}\nFROM /x/blobs/sha256-595d\n"
        self.assertEqual(ollama.blob_path(modelfile, "sha256:" + BLOB), BLOB_PATH)
        self.assertIsNone(ollama.blob_path(modelfile, "sha256:" + "0" * 64))

    def test_the_runner_is_the_single_child_of_the_server(self):
        host = FakeHost()
        self.assertEqual(ollama.runner_process(host.processes(), 700).pid, 800)
        with self.assertRaises(AdapterError):
            ollama.runner_process(FakeHost(children=2).processes(), 700)
        with self.assertRaises(AdapterError):
            ollama.runner_process(FakeHost(children=0).processes(), 700)

    def test_the_first_run_sets_the_bound_on_cached_tokens(self):
        requests = generate_set().requests
        first = [ollama.outcome_of(requests[0], chat_reply(100, 5, "length", cached=0)),
                 ollama.outcome_of(requests[1], chat_reply(101, 7, "length", cached=30))]
        self.assertEqual(ollama.checked_cached_tokens(first, 1, None), 30)
        self.assertEqual(ollama.checked_cached_tokens(first, 2, 30), 30)
        hit = [ollama.outcome_of(requests[0], chat_reply(100, 5, "length", cached=99)), first[1]]
        with self.assertRaises(AdapterError) as raised:
            ollama.checked_cached_tokens(hit, 5, 30)
        self.assertIn("g-001", str(raised.exception))
        self.assertIn("run 5", str(raised.exception))

    def test_a_first_run_on_a_runner_that_held_a_cache_is_refused(self):
        requests = generate_set().requests
        stale = [ollama.outcome_of(requests[0], chat_reply(100, 5, "length", cached=99)),
                 ollama.outcome_of(requests[1], chat_reply(101, 7, "length", cached=30))]
        with self.assertRaises(AdapterError) as raised:
            ollama.checked_cached_tokens(stale, 1, None)
        self.assertIn("first run", str(raised.exception))

    def test_an_answer_without_the_cached_figure_is_refused(self):
        request = generate_set().requests[0]
        reply = chat_reply(100, 5, "length")
        del reply["usage"]["prompt_tokens_details"]
        outcome = ollama.outcome_of(request, reply)
        self.assertIsNone(outcome.details["cached_prompt_tokens"])
        with self.assertRaises(AdapterError):
            ollama.checked_cached_tokens([outcome], 1, None)

    def test_stored_parameters_are_parsed_by_line(self):
        self.assertEqual(
            ollama.parse_parameters("top_k                20\npresence_penalty     1.5\n"),
            {"top_k": "20", "presence_penalty": "1.5"},
        )


class AdapterOverFakeHostTest(unittest.TestCase):
    def setUp(self):
        self.host = FakeHost()
        self.adapter = ollama.OllamaAdapter(table=TWO_VARIANTS, model_name=TAG, host=self.host)

    def test_load_info_run_and_unload(self):
        seconds = self.adapter.load()
        self.assertGreaterEqual(seconds, 0.0)
        self.assertEqual(self.adapter.process_id(), 800)
        info = protocol.checked_info("ollama", self.adapter.info())
        self.assertEqual(info.version, "0.40.0")
        self.assertEqual(
            info.model_files,
            (ModelFile(path=TAG, sha256=VARIANT), ModelFile(path=BLOB_PATH, sha256=BLOB)),
        )
        self.assertEqual(info.details["runner"], "llamacpp")
        self.assertEqual(info.details["variant_digest"], "sha256:" + VARIANT)
        self.assertEqual(info.details["size_vram"], 13644458884)
        self.assertEqual(info.details["runner_process"]["pid"], 800)
        self.assertIn("not readable", info.details["next_token_scores"])
        self.assertEqual(info.settings["server"]["OLLAMA_CONTEXT_LENGTH"], 32768)
        self.assertEqual(info.settings["server"]["context_length_applied"], 32768)
        self.assertEqual(info.settings["stored_parameters"], {"temperature": "0.15"})
        self.assertFalse(info.settings["stream"])

        self.host.chat_replies = [chat_reply(100, 5, "length", cached=0), chat_reply(101, 4, "stop", cached=3)]
        result = self.adapter.run(generate_set().requests)
        self.assertEqual([outcome.generated_tokens for outcome in result.outcomes], [5, 4])
        self.assertEqual([outcome.stop_cause for outcome in result.outcomes], ["limit", "end_token"])
        self.assertEqual(result.outcomes[1].details["cached_prompt_tokens"], 3)
        sent = [body for method, path, body in self.host.calls if path == ollama.CHAT_PATH and method == "POST"]
        self.assertEqual(sent[0], ollama.chat_body(generate_set().requests[0], TAG))

        times = self.adapter.first_piece_times(generate_set().requests)
        self.assertEqual(len(times), 2)
        streamed = [body for method, path, body in self.host.calls if method == "STREAM"]
        self.assertTrue(all(body["stream"] is True for body in streamed))
        self.assertEqual(set(streamed[0]) - {"stream"}, set(ollama.REQUEST_FIELDS))

        self.assertIsNone(self.adapter.unload())
        self.assertFalse(self.host.loaded)
        unload = [body for method, path, body in self.host.calls if path == "/api/generate" and body.get("keep_alive") == 0]
        self.assertEqual(unload, [{"model": TAG, "keep_alive": 0}])

    def test_the_load_keeps_the_runner_for_the_session_and_the_requests_carry_no_keep_alive(self):
        self.adapter.load()
        loads = [body for method, path, body in self.host.calls if path == "/api/generate"]
        self.assertEqual(loads, [{"model": TAG, "keep_alive": -1}])
        self.assertEqual(self.adapter.info().settings["server"]["keep_alive"]["load"], -1)
        self.assertEqual(self.adapter.info().settings["server"]["keep_alive"]["unload"], 0)
        self.adapter.run(generate_set().requests)
        sent = [body for method, path, body in self.host.calls if path == ollama.CHAT_PATH]
        self.assertTrue(sent)
        for body in sent:
            self.assertEqual(set(body), set(ollama.REQUEST_FIELDS))

    def generate_calls(self):
        return [body["keep_alive"] for method, path, body in self.host.calls if path == "/api/generate"]

    def test_a_fresh_start_replaces_the_runner(self):
        self.adapter.load()
        self.assertEqual(self.adapter.process_id(), 800)
        self.adapter.fresh_start()
        self.assertTrue(self.host.loaded)
        self.assertEqual(self.adapter.process_id(), 810)
        self.assertEqual(self.generate_calls(), [-1, 0, -1])
        with self.assertRaises(AdapterContractError):
            ollama.OllamaAdapter(table=TWO_VARIANTS, model_name=TAG, host=FakeHost()).fresh_start()

    def test_a_runner_the_server_still_holds_is_unloaded_before_the_load(self):
        self.host.loaded = True
        self.host.loads = 1
        self.adapter.load()
        self.assertEqual(self.generate_calls(), [0, -1])
        self.assertEqual(self.adapter.process_id(), 810)

    def test_the_record_states_how_the_cache_is_dropped(self):
        self.adapter.load()
        cache = self.adapter.info().settings["server"]["prompt_cache"]
        self.assertIn("unloaded", cache["between_runs"])
        self.assertIn("261112-0706", cache["between_runs"])
        self.assertIn("stops the session", cache["bound"])
        self.assertIn("fresh start", self.adapter.info().details["runner_process"]["note"])

    def test_a_later_run_above_the_first_runs_bound_stops_the_session(self):
        self.adapter.load()
        requests = generate_set().requests
        self.host.chat_replies = [chat_reply(100, 5, "length", cached=0), chat_reply(101, 7, "length", cached=30)]
        self.adapter.run(requests)
        self.host.chat_replies = [chat_reply(100, 5, "length", cached=0), chat_reply(101, 7, "length", cached=30)]
        self.adapter.run(requests)
        self.host.chat_replies = [chat_reply(100, 5, "length", cached=99), chat_reply(101, 7, "length", cached=30)]
        with self.assertRaises(AdapterError) as raised:
            self.adapter.run(requests)
        self.assertIn("g-001", str(raised.exception))
        self.assertIn("run 3", str(raised.exception))
        self.assertIn("99", str(raised.exception))

    def test_a_timed_session_starts_every_run_on_a_new_runner(self):
        session = protocol.Session(
            model=TAG,
            request_set=generate_set(),
            adapters=[self.adapter],
            started=datetime(2026, 11, 12, 20, 0, tzinfo=timezone.utc),
            reference_prompt_tokens={"g-001": 98, "g-002": 101},
            readers=StubReaders(),
            machine_check=ready_machine,
        )
        record = session.run().records[0]
        records.check(record)
        self.assertEqual(record["status"], "timed")
        # One load for the session, one reload before each of the ten timed
        # runs and one before the streamed pass; the unloads match, the last
        # one ending the session.
        self.assertEqual(self.generate_calls().count(-1), 1 + records.TIMED_RUNS + 1)
        self.assertEqual(self.generate_calls().count(0), records.TIMED_RUNS + 1 + 1)
        self.assertEqual(self.generate_calls()[-1], 0)
        self.assertFalse(self.host.loaded)
        self.assertEqual(record["project_details"]["runner_process"]["pid"], 800)

    def test_a_cache_hit_in_a_timed_run_leaves_no_record(self):
        session = protocol.Session(
            model=TAG,
            request_set=generate_set(),
            adapters=[self.adapter],
            started=datetime(2026, 11, 12, 20, 0, tzinfo=timezone.utc),
            reference_prompt_tokens={"g-001": 98, "g-002": 101},
            readers=StubReaders(),
            machine_check=ready_machine,
        )
        # The warm-up measures the shared prefix; the second run is served from the cache.
        self.host.chat_replies = [
            chat_reply(100, 5, "length", cached=0),
            chat_reply(101, 7, "length", cached=3),
            chat_reply(100, 5, "length", cached=99),
            chat_reply(101, 7, "length", cached=100),
        ]
        with self.assertRaises(AdapterError) as raised:
            session.run()
        self.assertIn("run 2", str(raised.exception))
        self.assertFalse(self.host.loaded)

    def test_a_server_without_the_class_context_is_refused(self):
        adapter = ollama.OllamaAdapter(table=TWO_VARIANTS, model_name=TAG, host=FakeHost(context_length=4096))
        with self.assertRaises(AdapterError) as raised:
            adapter.load()
        self.assertIn("make ollama-serve", str(raised.exception))

    def test_a_dry_session_writes_a_valid_record(self):
        session = protocol.Session(
            model=TAG,
            request_set=generate_set(),
            adapters=[self.adapter],
            dry=True,
            started=datetime(2026, 11, 10, 13, 0, tzinfo=timezone.utc),
            reference_prompt_tokens={"g-001": 98, "g-002": 101},
            readers=StubReaders(),
            machine_check=ready_machine,
        )
        record = session.run().records[0]
        records.check(record)
        self.assertEqual(record["status"], "dry")
        self.assertEqual(record["project"], "ollama")
        self.assertEqual(record["configuration"], "default")
        self.assertEqual(record["memory"]["peak_resident_source"], records.RESIDENT_FROM_SAMPLES)
        first = record["warmup"]["requests"][0]
        self.assertEqual((first["generated_tokens"], first["stop_cause"], first["token_rule_met"]), (5, "limit", True))
        self.assertEqual(first["details"]["finish_reason"], "length")
        self.assertEqual(record["project_details"]["runner"], "llamacpp")
        self.assertFalse(self.host.loaded)


if __name__ == "__main__":
    unittest.main()
