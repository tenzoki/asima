"""The closeness verdict of generated text: the bar per model and the one
comparison that decides `pass` or `fail`.

The figure the bar is read against is `most_likely_equal_share` of the
closeness record (`closeness.generation_measurement`): the share of the
positions of the check prompts, 4 096 per model, where the configuration's
most likely next token equals the reference's, the reference's tie positions
counted like every other position, as the records of plan steps 15 and 17
count them. The share outside those positions stands beside it in the record
and decides nothing.

The bar
-------

The user's ruling 3.1 of 2026-11-12 (analysis
`261112-1144-is-a-lead-reachable.md`, `### 3` and `## Addendum after the
ruling of 2026-11-12`): a configuration's equal share is at least that of the
file ax-k2-1 runs through Ollama. The two figures are those of Ollama's files'
closeness records, `bench/results/closeness/qwen3.5-9b/20261111T073431Z-ollama-default.json`
(3 886 of 4 096 positions) and
`bench/results/closeness/ministral-3-14b/20261110T180948Z-ollama-default.json`
(3 865 of 4 096). They are written here as the exact binary fractions those
records carry, so that the comparison is exact.

A share equal to the bar passes (the user's "1 1" of 2026-11-15 on the
analysis `261115-1928-modelopt-nvfp4-global-scale-of-fused-groups.md`, its
second item; spec `261115-1226-spec-asirl-three-backend-layer-v1.md`, C3 and
C7): `passes` compares with `>=`, and it is the only place the comparison is
written. A model without a bar here has no verdict to give; asking for one is
an error, never a silent `none`.

This module imports nothing of the harness, so that `closeness`, which lays
out and checks the records, can read the bar from here.
"""

from __future__ import annotations

from typing import Mapping

# The figure of the closeness record the bar is read against, and the key the
# record's `thresholds` carry the bar under.
SHARE_FIGURE = "most_likely_equal_share"
THRESHOLD_KEY = "most_likely_equal_share_minimum"

# The bar per model, by the model's name in `bench/models.toml`: Ollama's
# file's equal share, 3 886 / 4 096 and 3 865 / 4 096, exactly.
BARS: Mapping[str, float] = {
    "qwen3.5:9b": 0.94873046875,
    "ministral-3:14b": 0.943603515625,
}


class NoBarError(ValueError):
    """No bar is ruled for the model."""


def bar_of(model: str) -> float:
    """The bar of `model`. Raises `NoBarError` for a model without one."""
    try:
        return BARS[model]
    except KeyError:
        raise NoBarError(
            f"no closeness bar for generated text is ruled for {model}; the models with one are {', '.join(sorted(BARS))}"
        ) from None


def thresholds_of(model: str) -> dict[str, float]:
    """The `thresholds` a closeness record of `model` carries."""
    return {THRESHOLD_KEY: bar_of(model)}


def passes(share: float, bar: float) -> bool:
    """Whether an equal share meets the bar: at least the bar, so that a share
    equal to it passes."""
    return share >= bar
