"""The routing sessions over a fake adapter on a stand-in M3 Max: the own
path with the set the variant selection ships beside MLX, the lowest median
as the candidate entry, a failing configuration left out of the session,
an own-capable model without a selection record refused, and the refusal on
an Apple8 device. No test runs a model."""

from __future__ import annotations

import contextlib
import io
import unittest

from bench.harness import asirl_session, manifest, routing_sessions
from bench.harness.tests.fakes import M3_MAX, ready_machine_of
from bench.harness.tests.test_variant_selection import EMBEDDER, Workspace


class RoutingSessionsTest(Workspace):
    def run_routing(self, *arguments, chip_class="m3"):
        output, errors = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(errors):
            code = routing_sessions.main(
                ["--part", "encoders", "--model", EMBEDDER, *self.places(), *arguments],
                find_module=lambda project, part: self.module(),
                readers=self.readers,
                machine_check=ready_machine_of(M3_MAX),
                now=self.now,
                chip_class=lambda: chip_class,
            )
        self.output, self.errors = output.getvalue(), errors.getvalue()
        return code

    def sessions(self):
        return sorted((self.root / "sessions" / EMBEDDER).glob("*.json"))

    def test_the_configuration_with_the_lowest_median_is_the_candidate_entry(self):
        self.assertEqual(self.run_selection("--model", EMBEDDER), 0, self.errors)
        before = self.sessions()
        self.assertEqual(self.run_routing(), 0, self.errors)
        [path] = [path for path in self.sessions() if path not in before]
        session = asirl_session.read(path)
        self.assertEqual([entry["name"] for entry in session["configurations"]], ["own-f16-a9.attention.embed", "mlx-f16"])
        self.assertEqual(session["machine"]["id"], "apple-m3-max-128gb")
        self.assertIn("tiny-embedder: candidate entry mlx-f16 (the lowest median of session", self.output)
        self.assertIn("own-f16-a9.attention.embed  closeness pass", self.output)

    def test_a_configuration_whose_closeness_fails_is_left_out_and_a_single_one_needs_no_session(self):
        self.assertEqual(self.run_selection("--model", EMBEDDER), 0, self.errors)
        before = self.sessions()
        self.failing = {"mlx-f16"}
        self.assertEqual(self.run_routing(), 0, self.errors)
        self.assertEqual(self.sessions(), before)
        self.assertIn("candidate entry own-f16-a9.attention.embed (the one configuration", self.output)
        self.assertIn("mlx-f16  closeness fail", self.output)

    def test_an_own_capable_model_without_a_selection_record_stops_the_run(self):
        self.assertEqual(self.run_routing(), 1)
        self.assertIn("make variant-selection MODEL=tiny-embedder", self.errors)
        self.assertEqual(self.log, [])

    def test_it_refuses_to_run_on_an_apple8_device(self):
        self.assertEqual(self.run_routing(chip_class="m2"), 1)
        self.assertIn("Apple8", self.errors)
        self.assertEqual(self.log, [])

    def test_the_configurations_follow_the_capability_list(self):
        models = manifest.load(self.root / "models.toml")
        self.assertEqual(routing_sessions.configurations_of(models.model(EMBEDDER), ["pool"]), ["own-f16-a9.pool", "mlx-f16"])
        self.assertEqual(routing_sessions.configurations_of(models.model("tiny-labels"), []), ["own-f16", "mlx-f16"])
        gte = {**models.model(EMBEDDER), "architecture": "gte"}
        self.assertEqual(routing_sessions.configurations_of(gte, []), ["own-f16"])
        qwen3 = {**models.model(EMBEDDER), "architecture": "qwen3"}
        self.assertEqual(routing_sessions.configurations_of(qwen3, None), ["llamacpp-f16"])
        self.assertEqual([model["name"] for model in routing_sessions.encoders(models, None)], ["tiny-embedder", "tiny-labels"])


if __name__ == "__main__":
    unittest.main()
