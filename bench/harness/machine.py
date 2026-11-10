"""Machine state and the checks before a session.

The report `261109-1831-request-sets-and-comparison-protocol.md`, part (d),
"The session", fixes three checks: the machine is on mains power, the
one-minute load average is under 1.0 and the idle GPU reads under 5 percent.
The two thresholds are the report's choice.

The check waits (plan step 12, "Machine checks that wait"). One screening
follows the next directly, and a single reading taken right after a run
would refuse the next candidate: the load average stays up for a while, and
the idle GPU was once read at 98 percent with no harness load running. So the
check reads the load average and the GPU once per second and passes at the
first three consecutive readings in which both are under their thresholds; it
refuses when ten minutes pass without them. Mains power is read once and does
not wait. The report carries the seconds waited and the last readings.

The protocol runner takes the check as a callable, `check` by default. A test
hands it a stand-in, and `read_unchecked` records the state without judging it,
so that neither a test nor a dry run depends on what the machine happens to be
doing.
"""

from __future__ import annotations

import os
import platform
import re
import subprocess
import time
from dataclasses import asdict, dataclass
from typing import Callable

from bench.harness import readers

MAX_LOAD_AVERAGE = 1.0
MAX_IDLE_GPU_PERCENT = 5.0

# The wait: one reading per second, three consecutive passing readings, at
# most ten minutes.
READING_INTERVAL_SECONDS = 1.0
CONSECUTIVE_READINGS = 3
WAIT_LIMIT_SECONDS = 600.0

MAINS_POWER = "AC Power"

_POWER_SOURCE = re.compile(r"Now drawing from '([^']*)'")


class MachineError(RuntimeError):
    """The machine state could not be read."""


@dataclass(frozen=True)
class Reading:
    """One reading of the two figures the check waits on."""

    load_average_1m: float
    gpu_utilisation_percent: float

    @property
    def idle(self) -> bool:
        return self.load_average_1m < MAX_LOAD_AVERAGE and self.gpu_utilisation_percent < MAX_IDLE_GPU_PERCENT


@dataclass(frozen=True)
class MachineState:
    chip: str
    memory_bytes: int
    os_version: str
    power_source: str
    load_average_1m: float
    gpu_utilisation_percent: float


@dataclass(frozen=True)
class Wait:
    """What the waiting check did: the seconds it waited, whether the three
    readings came, and the last readings it took, at most three."""

    seconds: float
    passed: bool
    last_readings: tuple[Reading, ...]

    def as_record(self) -> dict:
        return {
            "seconds": self.seconds,
            "passed": self.passed,
            "last_readings": [asdict(reading) for reading in self.last_readings],
        }


@dataclass(frozen=True)
class MachineReport:
    """The state at the start of a session and what the checks made of it.
    `state` carries the last reading of the load average and the GPU."""

    state: MachineState
    # False when the state was recorded without being checked.
    checked: bool
    failures: tuple[str, ...]
    # None when the check did not wait: a stand-in, or `read_unchecked`.
    wait: Wait | None = None

    @property
    def ready(self) -> bool:
        return self.checked and not self.failures

    def as_record(self) -> dict:
        return {
            **asdict(self.state),
            "checked": self.checked,
            "failures": list(self.failures),
            "wait": None if self.wait is None else self.wait.as_record(),
        }


def parse_power_source(pmset_output: str) -> str:
    """Take the power source from the first line of `pmset -g batt`."""
    match = _POWER_SOURCE.search(pmset_output)
    if match is None:
        raise MachineError("pmset -g batt names no power source")
    return match.group(1)


def read_reading() -> Reading:
    return Reading(
        load_average_1m=os.getloadavg()[0],
        gpu_utilisation_percent=readers.system_gpu().utilisation_percent,
    )


def read_state(reading: Reading | None = None) -> MachineState:
    reading = reading or read_reading()
    return MachineState(
        chip=_command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").strip(),
        memory_bytes=int(_command("/usr/sbin/sysctl", "-n", "hw.memsize")),
        os_version=platform.mac_ver()[0],
        power_source=parse_power_source(_command("/usr/bin/pmset", "-g", "batt")),
        load_average_1m=reading.load_average_1m,
        gpu_utilisation_percent=reading.gpu_utilisation_percent,
    )


def failures(state: MachineState) -> tuple[str, ...]:
    """Name every check one state fails. Each check is independent of the others."""
    found = []
    if state.power_source != MAINS_POWER:
        found.append(f"not on mains power: drawing from {state.power_source}")
    if not state.load_average_1m < MAX_LOAD_AVERAGE:
        found.append(
            f"one-minute load average {state.load_average_1m:.2f} is not under {MAX_LOAD_AVERAGE}"
        )
    if not state.gpu_utilisation_percent < MAX_IDLE_GPU_PERCENT:
        found.append(
            f"GPU reads {state.gpu_utilisation_percent:.0f} percent, not under {MAX_IDLE_GPU_PERCENT:.0f}"
        )
    return tuple(found)


def wait_for_idle(
    read: Callable[[], Reading] = read_reading,
    *,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    interval_seconds: float = READING_INTERVAL_SECONDS,
    consecutive: int = CONSECUTIVE_READINGS,
    limit_seconds: float = WAIT_LIMIT_SECONDS,
) -> Wait:
    """Read once per interval until `consecutive` readings in a row are idle,
    or until the limit passes. The first reading is taken at once, so a
    machine that is idle costs two intervals of waiting and no more."""
    started = clock()
    readings: list[Reading] = []
    while True:
        readings.append(read())
        if len(readings) >= consecutive and all(reading.idle for reading in readings[-consecutive:]):
            return Wait(seconds=clock() - started, passed=True, last_readings=tuple(readings[-consecutive:]))
        if clock() - started >= limit_seconds:
            return Wait(seconds=clock() - started, passed=False, last_readings=tuple(readings[-consecutive:]))
        sleep(interval_seconds)


def check() -> MachineReport:
    """Read the power source once, wait for the idle readings, and judge."""
    wait = wait_for_idle()
    state = read_state(wait.last_readings[-1])
    # A passed wait ends on an idle reading, so `failures` can then name the
    # power source only; a failed wait adds the line that says it timed out.
    found = list(failures(state))
    if not wait.passed:
        found.append(
            f"no {CONSECUTIVE_READINGS} consecutive idle readings within {wait.seconds:.0f} seconds"
        )
    return MachineReport(state=state, checked=True, failures=tuple(found), wait=wait)


def read_unchecked() -> MachineReport:
    """Read the state once and record it without checking or waiting."""
    return MachineReport(state=read_state(), checked=False, failures=())


def _command(*arguments: str) -> str:
    try:
        completed = subprocess.run(arguments, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MachineError(f"{arguments[0]} could not be run: {error}") from error
    if completed.returncode != 0:
        raise MachineError(f"{arguments[0]} exited {completed.returncode}: {completed.stderr.strip()}")
    return completed.stdout
