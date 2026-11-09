"""The raw-results format: a file of each kind is written and read back, and
departures from the format are refused."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from bench.harness import raw
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import EMBED_LINES, request_bytes

LABEL_TOKEN_LINES = [
    {"id": "t-001", "kind": "label_tokens", "texts": ["one two", "three"]},
    {"id": "t-002", "kind": "label_tokens", "texts": ["a much longer text"]},
]
LABEL_PAIR_LINES = [
    {"id": "p-001", "kind": "label_pairs", "pairs": [["p1", "h1"], ["p1", "h2"]]},
]

PRODUCER = {"project": "reference", "library": "test"}


def embed_results() -> raw.RawResults:
    check_set = parse_request_bytes(request_bytes(EMBED_LINES), "embed.jsonl")
    results = []
    for number, (request, index) in enumerate(raw.positions(check_set)):
        if number == 5:
            results.append(
                raw.EmbedResult(request, index, raw.STATE_SHORTENED, note="700 tokens, cut to 512", tokens=512, vector=(0.5, 0.25, 0.125))
            )
        else:
            results.append(
                raw.EmbedResult(
                    request, index, raw.STATE_OK, tokens=number + 3,
                    vector=(0.1 * number, -0.3, 1.0 / 3.0),
                    cut_vectors={2: (0.1 * number, -0.3)},
                )
            )
    return raw.RawResults("embed", "model-a", "embed.jsonl", check_set.sha256, PRODUCER, tuple(results))


def token_results() -> raw.RawResults:
    check_set = parse_request_bytes(request_bytes(LABEL_TOKEN_LINES), "tokens.jsonl")
    results = [
        raw.TokenLabelsResult("t-001", 0, raw.STATE_OK, tokens=4, ids=(0, 55, 66, 2), labels=(0, 1, 0, 0)),
        raw.TokenLabelsResult("t-001", 1, raw.STATE_OK, tokens=3, ids=(0, 77, 2), labels=(0, 0, 0)),
        raw.TokenLabelsResult("t-002", 0, raw.STATE_FAILED, note="position 515 is out of range"),
    ]
    return raw.RawResults("label_tokens", "model-t", "tokens.jsonl", check_set.sha256, PRODUCER, tuple(results))


def pair_results() -> raw.RawResults:
    check_set = parse_request_bytes(request_bytes(LABEL_PAIR_LINES), "pairs.jsonl")
    results = [
        raw.PairLabelsResult("p-001", 0, raw.STATE_OK, tokens=9, label=0, probabilities=(0.75, 0.25)),
        raw.PairLabelsResult("p-001", 1, raw.STATE_REFUSED, note="the pair is over the limit"),
    ]
    return raw.RawResults("label_pairs", "model-p", "pairs.jsonl", check_set.sha256, PRODUCER, tuple(results))


class RoundTripTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)

    def round_trip(self, results: raw.RawResults) -> raw.RawResults:
        path = self.directory / "closeness.json"
        raw.write(path, results)
        return raw.read(path)

    def test_embed_results_round_trip_as_32_bit_floats(self):
        results = embed_results()
        read = self.round_trip(results)
        self.assertEqual(read.kind, "embed")
        self.assertEqual(read.model, "model-a")
        self.assertEqual(read.producer, PRODUCER)
        self.assertEqual(len(read.results), 6)
        self.assertEqual(read.results[5].state, raw.STATE_SHORTENED)
        self.assertEqual(read.results[5].note, "700 tokens, cut to 512")
        self.assertEqual(read.results[5].vector, (0.5, 0.25, 0.125))
        # 1/3 is not a 32-bit float; the file holds its nine-digit rounding.
        self.assertEqual(read.results[0].vector[2], 0.333333333)
        self.assertEqual(read.results[2].cut_vectors, {2: (0.2, -0.3)})
        self.assertEqual(read.results[2].tokens, 5)

    def test_token_and_pair_results_round_trip(self):
        read = self.round_trip(token_results())
        self.assertEqual(read.results[0].ids, (0, 55, 66, 2))
        self.assertEqual(read.results[0].labels, (0, 1, 0, 0))
        self.assertEqual(read.results[2].state, raw.STATE_FAILED)
        self.assertIsNone(read.results[2].ids)
        read = self.round_trip(pair_results())
        self.assertEqual(read.results[0].label, 0)
        self.assertEqual(read.results[0].probabilities, (0.75, 0.25))
        self.assertEqual(read.results[1].state, raw.STATE_REFUSED)

    def test_the_file_has_one_result_per_line_and_the_header_first(self):
        path = self.directory / "closeness.json"
        raw.write(path, pair_results())
        lines = path.read_text(encoding="utf-8").split("\n")
        self.assertEqual(lines[0], "{")
        self.assertEqual(lines[1], '  "schema": 1,')
        self.assertEqual(lines[2], '  "kind": "label_pairs",')
        self.assertEqual(lines[6], '  "results": [')
        self.assertTrue(lines[7].startswith('    {"request": "p-001", "index": 0, "state": "ok"'))
        self.assertTrue(lines[8].startswith('    {"request": "p-001", "index": 1, "state": "refused"'))
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["results"][0]["label"], 0)

    def test_positions_and_check_against(self):
        check_set = parse_request_bytes(request_bytes(EMBED_LINES), "embed.jsonl")
        self.assertEqual(
            raw.positions(check_set),
            [("e-001", 0), ("e-001", 1), ("e-001", 2), ("e-002", 0), ("e-002", 1), ("e-003", 0)],
        )
        self.assertEqual(raw.check_against(embed_results(), check_set), [])
        other = parse_request_bytes(request_bytes(EMBED_LINES[:2]), "embed.jsonl")
        problems = raw.check_against(embed_results(), other)
        self.assertEqual(len(problems), 2)
        self.assertIn("SHA-256", problems[0])
        self.assertIn("6 position(s)", problems[1])
        pairs = parse_request_bytes(request_bytes(LABEL_PAIR_LINES), "pairs.jsonl")
        self.assertIn("kind embed", raw.check_against(embed_results(), pairs)[0])


class RefusalTest(unittest.TestCase):
    def object_of(self, results: raw.RawResults) -> dict:
        return raw.to_object(results)

    def assert_problem(self, data, fragment: str):
        problems = raw.problems(data)
        self.assertTrue(any(fragment in problem for problem in problems), problems)

    def test_header(self):
        self.assert_problem([], "not a JSON object")
        data = self.object_of(pair_results())
        data["extra"] = 1
        self.assert_problem(data, "unknown key(s) extra")
        data = self.object_of(pair_results())
        del data["producer"]
        self.assert_problem(data, "missing key(s) producer")
        data = self.object_of(pair_results())
        data["schema"] = 2
        self.assert_problem(data, "schema must be 1")
        data["kind"] = "generate"
        self.assert_problem(data, "kind must be one of")
        data = self.object_of(pair_results())
        data["check_set"] = {"path": "x"}
        self.assert_problem(data, "check_set must be")
        data = self.object_of(pair_results())
        data["results"] = []
        self.assert_problem(data, "results must be a non-empty list")

    def test_results(self):
        data = self.object_of(embed_results())
        data["results"][0]["state"] = "maybe"
        self.assert_problem(data, "state must be one of")
        data = self.object_of(embed_results())
        data["results"][5].pop("note")
        self.assert_problem(data, "needs a note")
        data = self.object_of(embed_results())
        data["results"][0]["ids"] = [1]
        self.assert_problem(data, "unknown key(s) ids")
        data = self.object_of(embed_results())
        data["results"][1]["vector"] = [0.1, 0.2]
        self.assert_problem(data, "has 2 numbers; earlier results have 3")
        data = self.object_of(embed_results())
        data["results"][0]["vector"] = [0.1, 0.2, 0.30000000000000004]
        self.assert_problem(data, "not written as a 32-bit float")
        data = self.object_of(embed_results())
        data["results"][0]["vector"] = [0.1, 0.2, "x"]
        self.assert_problem(data, "not a finite number")
        data = self.object_of(embed_results())
        data["results"][0]["cut_vectors"] = {"2": [0.1, 0.2, 0.3]}
        self.assert_problem(data, "a vector of that many numbers")
        data = self.object_of(token_results())
        data["results"][0]["labels"] = [0, 1]
        self.assert_problem(data, "differ in length")
        data = self.object_of(token_results())
        data["results"][2]["ids"] = [1]
        self.assert_problem(data, "carries no result fields")
        data = self.object_of(pair_results())
        data["results"][0]["label"] = 2
        self.assert_problem(data, "not an index of probabilities")
        data = self.object_of(pair_results())
        data["results"][0]["tokens"] = -1
        self.assert_problem(data, "tokens must be an integer")

    def test_write_refuses_a_bad_record_before_writing(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "closeness.json"
            bad = raw.RawResults("embed", "", "x", "y", {}, (raw.EmbedResult("e", 0, "ok", vector=(1.0,)),))
            with self.assertRaises(raw.RawResultsError):
                raw.write(path, bad)
            self.assertFalse(path.exists())

    def test_the_command_line(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "closeness.json"
            raw.write(path, token_results())
            output, errors = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = raw.main(["--check", str(path)])
            self.assertEqual((code, errors.getvalue()), (0, ""))
            self.assertIn("3 result(s): 2 ok, 1 failed", output.getvalue())
            path.write_text("{}", encoding="utf-8")
            with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
                code = raw.main(["--check", str(path)])
            self.assertEqual(code, 1)
            self.assertIn("missing key(s)", errors.getvalue())


if __name__ == "__main__":
    unittest.main()
