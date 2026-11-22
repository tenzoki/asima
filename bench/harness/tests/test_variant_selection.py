"""The variant selection over a fake adapter on a stand-in M3 Max: the order
by share, a candidate that leads kept, one inside the spread dropped, one
whose closeness fails dropped without a session, the record and its check,
and the refusal on an Apple8 device. No test runs a model."""

from __future__ import annotations

import contextlib
import copy
import io
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from bench.harness import asirl_session, closeness, raw, variant_selection
from bench.harness.requests import parse_request_bytes
from bench.harness.tests.fakes import (
    EMBED_LINES,
    M3_MAX,
    VALID_MANIFEST,
    FakeAdapter,
    FakeReaders,
    embed_set,
    fake_module,
    ready_machine_of,
    request_bytes,
)
from bench.harness.tests.test_configurations import EMBED_CHECK, FAR, REFERENCE_LIMIT, REFERENCE_VECTORS, results_with

STARTED = datetime(2026, 11, 23, 9, 0, 0, tzinfo=timezone.utc)
EMBEDDER = "tiny-embedder"

# The stage pass of the stand-in: attention the largest share among the
# kernels with an Apple9 set, then norm, pool and embed; linear the largest
# of all, without a set.
STAGE_SHARES = {
    "model": EMBEDDER,
    "backend": "own",
    "kernel_variants": "attention=m2,embed=m2,linear=m2,norm=m2,pool=m2",
    "requests": 3,
    "gpu_total_seconds": 2.0,
    "stage_seconds": {"embedding": 0.02, "attention": 0.4, "qkv projection": 1.4, "norm + residual": 0.1, "pooling": 0.08},
    "kernel_shares": {"attention": 0.2, "embed": 0.01, "gate": 0.0, "linear": 0.7, "norm": 0.05, "pool": 0.04},
    "head_share": 0.0,
    "dispatched": ["attention", "embed", "linear", "norm", "pool"],
    "apple9_kernels": ["attention", "embed", "norm", "pool"],
}

# The figures the fake adapter reports per configuration: the base seconds
# of its runs, and whether its results are close to the reference.
SECONDS = {
    "own-f16": 1.0,
    # leads the M2 defaults far beyond the spread: kept
    "own-f16-a9.attention": 0.6,
    # 0.002 s faster, inside the spread of 0.09 s: dropped
    "own-f16-a9.attention.norm": 0.598,
    # fails its closeness: dropped without a session
    "own-f16-a9.attention.pool": 0.1,
    # leads the current set {attention}: kept
    "own-f16-a9.attention.embed": 0.3,
    # the MLX configuration of the routing sessions
    "mlx-f16": 0.2,
}


class Workspace(unittest.TestCase):
    """A temporary workspace with the manifest, the request set, the check
    set and the reference of the fake embedder, and the fake adapter module."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "models.toml").write_text(VALID_MANIFEST, encoding="utf-8")
        (self.root / "requests" / EMBEDDER).mkdir(parents=True)
        (self.root / "requests" / EMBEDDER / "requests.jsonl").write_bytes(request_bytes(EMBED_LINES))
        (self.root / "requests" / "FROZEN.sha256").write_text(f"{embed_set().sha256}  {EMBEDDER}/requests.jsonl\n", encoding="utf-8")
        (self.root / "checksets" / "closeness").mkdir(parents=True)
        check_path = self.root / "checksets" / "closeness" / f"{EMBEDDER}.jsonl"
        check_path.write_bytes(request_bytes(EMBED_CHECK))
        check = parse_request_bytes(check_path.read_bytes(), str(check_path))
        reference = self.root / "reference" / EMBEDDER / "closeness.json"
        reference.parent.mkdir(parents=True)
        raw.write(
            reference,
            raw.RawResults(
                kind="embed",
                model=EMBEDDER,
                check_set_path=str(check_path),
                check_set_sha256=check.sha256,
                producer={"project": "reference", "token_limit": REFERENCE_LIMIT},
                results=tuple(results_with(REFERENCE_VECTORS)[position] for position in raw.positions(check)),
            ),
        )
        self.close = results_with(REFERENCE_VECTORS)
        self.far = results_with({position: FAR for position in REFERENCE_VECTORS})
        self.failing = {"own-f16-a9.attention.pool"}
        self.log: list = []
        self.readers = FakeReaders()
        self.ticks = 0
        self.output = self.errors = ""

    def now(self) -> datetime:
        # Every record of a run has a session id of its own.
        self.ticks += 1
        return STARTED + timedelta(minutes=self.ticks)

    def module(self):
        def create(context):
            name = context.configuration
            adapter = FakeAdapter(
                "asirl",
                self.log,
                configuration=name,
                base_seconds=SECONDS[name],
                results_by_position=self.far if name in self.failing else self.close,
            )
            self.readers.adapters.append(adapter)
            return adapter

        return fake_module(create)

    def places(self) -> list[str]:
        return [
            "--manifest", str(self.root / "models.toml"),
            "--requests", str(self.root / "requests"),
            "--checksets", str(self.root / "checksets"),
            "--reference", str(self.root / "reference"),
            "--raw", str(self.root / "raw"),
            "--closeness", str(self.root / "closeness"),
            "--sessions", str(self.root / "sessions"),
            "--out", str(self.root / "variant-selection"),
        ]

    def run_selection(self, *arguments, chip_class="m3", stage_shares=None):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = variant_selection.main(
                [*self.places(), *arguments],
                find_module=lambda project, part: self.module(),
                readers=self.readers,
                machine_check=ready_machine_of(M3_MAX),
                now=self.now,
                chip_class=lambda: chip_class,
                stage_shares=lambda model: STAGE_SHARES if stage_shares is None else stage_shares,
            )
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def selection_records(self) -> list[Path]:
        return sorted((self.root / "variant-selection" / EMBEDDER).glob("*.json"))


class VariantSelectionTest(Workspace):
    def selected(self) -> dict:
        self.assertEqual(self.run_selection("--model", EMBEDDER), 0, self.errors)
        [path] = self.selection_records()
        return variant_selection.read(path)

    def test_the_candidates_run_by_share_and_each_ends_kept_or_dropped(self):
        record = self.selected()
        self.assertEqual(record["machine"]["id"], "apple-m3-max-128gb")
        self.assertEqual(record["order"], ["attention", "norm", "pool", "embed"])
        verdicts = [(entry["kernel"], entry["current"], entry["extended"], entry["verdict"]) for entry in record["candidates"]]
        self.assertEqual(
            verdicts,
            [
                ("attention", "own-f16", "own-f16-a9.attention", "kept"),
                ("norm", "own-f16-a9.attention", "own-f16-a9.attention.norm", "dropped"),
                ("pool", "own-f16-a9.attention", "own-f16-a9.attention.pool", "dropped"),
                ("embed", "own-f16-a9.attention", "own-f16-a9.attention.embed", "kept"),
            ],
        )
        attention, norm, pool, embed = record["candidates"]
        self.assertTrue(attention["leads"])
        # Inside the spread: the extended set's session does not lead.
        self.assertIs(norm["leads"], False)
        self.assertIn("does not lead", norm["reason"])
        # A failing closeness: no session at all.
        self.assertIsNone(pool["session"])
        self.assertEqual(pool["closeness"]["verdict"], "fail")
        self.assertIn("closeness proof", pool["reason"])
        self.assertLess(embed["extended_median_seconds"], embed["current_median_seconds"])
        self.assertEqual(record["shipped"], ["attention", "embed"])
        self.assertEqual(record["shipped_configuration"], "own-f16-a9.attention.embed")
        self.assertEqual(record["base"]["closeness"]["verdict"], "pass")
        # One session per candidate that passed its closeness, each on file.
        sessions = sorted((self.root / "sessions" / EMBEDDER).glob("*.json"))
        self.assertEqual(len(sessions), 3)
        for entry in (attention, norm, embed):
            session = asirl_session.read(entry["session"]["path"])
            self.assertEqual([c["name"] for c in session["configurations"]], [entry["current"], entry["extended"]])
        # The closeness records: the base and every extended set, without a
        # selection record.
        written = sorted(path.name for path in (self.root / "closeness" / EMBEDDER).glob("*.json"))
        self.assertEqual(len(written), 5)
        self.assertFalse((self.root / "selection").exists())
        self.assertIn("shipped: attention, embed", self.output)

    def test_the_check_holds_a_record_to_the_rule(self):
        record = self.selected()
        self.assertEqual(variant_selection.problems(record), [])
        cases = {
            "kept without a lead": lambda r: r["candidates"][1].update(verdict="kept"),
            "shipped": lambda r: r.update(shipped=["attention"]),
            "order": lambda r: r.update(order=["norm", "attention", "pool", "embed"]),
            "current set": lambda r: r["candidates"][3].update(current="own-f16"),
            "an Apple8 machine": lambda r: r["machine"].update(id="apple-m2-max-64gb"),
            "a median": lambda r: r["candidates"][0].update(extended_median_seconds=0.1),
            "a session without a passing closeness": lambda r: r["candidates"][2]["closeness"].update(verdict="pass"),
        }
        for name, change in cases.items():
            changed = copy.deepcopy(record)
            change(changed)
            with self.subTest(name):
                self.assertNotEqual(variant_selection.problems(changed), [])
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            self.assertEqual(variant_selection.main(["--check", str(self.root / "variant-selection")]), 0, errors.getvalue())
        self.assertIn("apple-m3-max-128gb", output.getvalue())
        broken = copy.deepcopy(record)
        broken["shipped"] = []
        path = self.root / "variant-selection" / EMBEDDER / "broken.json"
        path.write_text(json.dumps(broken), encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(variant_selection.main(["--check", str(path)]), 1)

    def test_it_refuses_to_run_on_an_apple8_device(self):
        self.assertEqual(self.run_selection("--model", EMBEDDER, chip_class="m2"), 1)
        self.assertIn("Apple8", self.errors)
        self.assertIn("C8", self.errors)
        self.assertEqual(self.log, [])
        self.assertFalse((self.root / "closeness").exists())
        self.assertEqual(self.selection_records(), [])

    def test_failing_m2_defaults_stop_the_selection(self):
        self.failing = {"own-f16"}
        self.assertEqual(self.run_selection("--model", EMBEDDER), 1)
        self.assertIn("own-f16 is fail", self.errors)
        self.assertEqual(self.selection_records(), [])
        self.assertFalse((self.root / "sessions").exists())

    def test_a_model_without_candidates_ships_the_m2_defaults(self):
        shares = {**STAGE_SHARES, "dispatched": ["linear"], "apple9_kernels": ["attention"]}
        self.assertEqual(self.run_selection("--model", EMBEDDER, stage_shares=shares), 0, self.errors)
        [path] = self.selection_records()
        record = variant_selection.read(path)
        self.assertEqual((record["order"], record["candidates"], record["shipped"]), ([], [], []))
        self.assertEqual(record["shipped_configuration"], "own-f16")

    def test_the_stage_pass_line_is_parsed_and_held_to_its_fields(self):
        text = f"timers table\n{variant_selection.STAGE_SHARES_LINE}{json.dumps(STAGE_SHARES)}\ntest result: ok\n"
        self.assertEqual(variant_selection.parse_stage_shares(text), STAGE_SHARES)
        with self.assertRaises(variant_selection.VariantSelectionError):
            variant_selection.parse_stage_shares("no line")
        partial = {key: value for key, value in STAGE_SHARES.items() if key != "dispatched"}
        with self.assertRaises(variant_selection.VariantSelectionError):
            variant_selection.parse_stage_shares(variant_selection.STAGE_SHARES_LINE + json.dumps(partial))
        self.assertEqual(variant_selection.order_of(STAGE_SHARES), ["attention", "norm", "pool", "embed"])


if __name__ == "__main__":
    unittest.main()
