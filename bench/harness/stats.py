"""Statistics of the measurement protocol.

The spec's `## Measurement protocol` fixes all three figures. The median of the
timed runs is a project's time for a model. The spread is the slowest run minus
the fastest. Step 7 of the protocol is the lead test: one project leads another
when its median is lower and the gap between the two medians is larger than the
larger of the two spreads.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class Summary:
    """Median and spread of one project's timed runs, in seconds."""

    runs: int
    median: float
    spread: float
    fastest: float
    slowest: float


@dataclass(frozen=True)
class LeadTest:
    """Outcome of the lead test of one candidate against one competitor."""

    leads: bool
    # Competitor's median minus the candidate's; positive when the candidate is faster.
    gap: float
    # The larger of the two spreads, which the gap has to exceed.
    larger_spread: float


def median(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("no values")
    return float(statistics.median(values))


def spread(values: Sequence[float]) -> float:
    """Slowest minus fastest."""
    if not values:
        raise ValueError("no values")
    return float(max(values) - min(values))


def summarise(run_seconds: Sequence[float]) -> Summary:
    return Summary(
        runs=len(run_seconds),
        median=median(run_seconds),
        spread=spread(run_seconds),
        fastest=float(min(run_seconds)),
        slowest=float(max(run_seconds)),
    )


def lead_test(candidate: Summary, competitor: Summary) -> LeadTest:
    """Apply step 7 of the protocol. The test is strict on both conditions: a
    gap equal to the larger spread is not a lead."""
    gap = competitor.median - candidate.median
    larger_spread = max(candidate.spread, competitor.spread)
    return LeadTest(leads=gap > 0 and gap > larger_spread, gap=gap, larger_spread=larger_spread)
