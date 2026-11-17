"""Machine state and the checks before a session.

The report `261109-1831-request-sets-and-comparison-protocol.md`, part (d),
"The session", fixes three checks: the machine is on mains power, the
one-minute load average is under a bar and the idle GPU reads under 5
percent. The report put the load bar at 1.0. On the reference machine that
bar is not reached while a session runs (step 12 waited out six of seven dry
sessions on it, and step 14's screening waited ten minutes on it on
2026-11-10), so the user ruled on 2026-11-10 that the load bar is a parameter
with the default 3.0, a quarter of the twelve cores; the GPU bar stays at 5
percent. The environment variable `ASIRL_BENCH_LOAD_MAX` overrides the
default (the `Makefile` passes `LOAD_MAX` through to it), and every machine
record carries the bars in force (`load_max`, `gpu_max_percent`) so that a
result record names the limit it ran under.

The check waits (plan step 12, "Machine checks that wait"). One screening
follows the next directly, and a single reading taken right after a run
would refuse the next candidate: the load average stays up for a while, and
the idle GPU was once read at 98 percent with no harness load running. So the
check reads the load average and the GPU once per second and passes at the
first three consecutive readings in which both are under their bars; it
refuses when ten minutes pass without them. Mains power is read once and does
not wait. The report carries the seconds waited and the last readings.

The protocol runner takes the check as a callable, `check` by default. A test
hands it a stand-in, and `read_unchecked` records the state without judging it,
so that neither a test nor a dry run depends on what the machine happens to be
doing.

The machine's identity
----------------------

The project has two measurement machines (spec, measurement protocol step 11),
and every record the harness writes names the one it was measured on (plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`, step
30). The id is `<cpu brand, lowercased, spaces as hyphens>-<memory in GiB>gb`,
from `machdep.cpu.brand_string` and `hw.memsize` and nothing else: no host
name, user or account enters it, so two checkouts on one Mac name the same
machine and the id says nothing about who ran the session. The M2 Max with
64 GB is `apple-m2-max-64gb`, the M3 Max with 128 GB `apple-m3-max-128gb`.
`MEASUREMENT_MACHINES` maps each to the chip class whose routing entries it
measures (step 9 of the protocol); any other Mac has an id and no class.

`identify` reads the two figures without waiting or judging, for the records
that rest on no machine check (closeness, not-run, a selection without a
screening); a `MachineReport` carries the same identity in its record. The
records written before step 30 carry no id; `records.machine_of` reads them
as the M2 Max's (the legacy rule).

    python3 -B -m bench.harness.machine --id
"""

from __future__ import annotations

import argparse
import os
import platform
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Sequence

from bench.harness import readers

# The load bar of the report, kept for the record of where the default came from.
REPORT_MAX_LOAD_AVERAGE = 1.0
# The bars in force unless the environment overrides the load bar.
DEFAULT_MAX_LOAD_AVERAGE = 3.0
MAX_IDLE_GPU_PERCENT = 5.0
LOAD_MAX_VARIABLE = "ASIRL_BENCH_LOAD_MAX"

# The wait: one reading per second, three consecutive passing readings, at
# most ten minutes.
READING_INTERVAL_SECONDS = 1.0
CONSECUTIVE_READINGS = 3
WAIT_LIMIT_SECONDS = 600.0

MAINS_POWER = "AC Power"

_POWER_SOURCE = re.compile(r"Now drawing from '([^']*)'")


# The measurement machines and the chip class each one measures (spec,
# measurement protocol steps 9 and 11; runtime/src/device.rs names the classes).
MEASUREMENT_MACHINES = {"apple-m2-max-64gb": "m2", "apple-m3-max-128gb": "m3"}

GIB = 2**30


class MachineError(RuntimeError):
    """The machine state could not be read, or the environment names no usable bar."""


def machine_id(chip: str, memory_bytes: int) -> str:
    """The id of a machine with this CPU brand and this much memory (module
    header, "The machine's identity"). The memory is rounded to whole GiB."""
    name = "-".join(chip.lower().split())
    if not name:
        raise MachineError("the CPU brand is empty, so the machine has no id")
    if type(memory_bytes) is not int or memory_bytes <= 0:
        raise MachineError(f"the memory size {memory_bytes!r} is not a positive number of bytes")
    return f"{name}-{round(memory_bytes / GIB)}gb"


def chip_class_of(identifier: str) -> str | None:
    """The chip class a measurement machine measures, None for any other machine."""
    return MEASUREMENT_MACHINES.get(identifier)


@dataclass(frozen=True)
class Identity:
    """What names a machine in a record: the CPU brand and the memory, and
    the id and chip class that follow from them."""

    chip: str
    memory_bytes: int

    @property
    def id(self) -> str:
        return machine_id(self.chip, self.memory_bytes)

    @property
    def chip_class(self) -> str | None:
        return chip_class_of(self.id)

    def as_record(self) -> dict:
        return {"id": self.id, "chip": self.chip, "memory_bytes": self.memory_bytes, "chip_class": self.chip_class}


def identify() -> Identity:
    """The identity of the machine the harness runs on, read without waiting."""
    return Identity(
        chip=_command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").strip(),
        memory_bytes=int(_command("/usr/sbin/sysctl", "-n", "hw.memsize")),
    )


def identity_reader(
    identify_: Callable[[], Identity] | None, check_: Callable[[], MachineReport] | None
) -> Callable[[], Identity]:
    """What a command reads the machine's identity with: the one it was
    handed; else, where it was handed a stand-in machine check, the identity
    of the state that stand-in reports, so that a test reads no machine; else
    `identify`."""
    if identify_ is not None:
        return identify_
    if check_ is not None:
        return lambda: check_().identity
    return identify


@dataclass(frozen=True)
class Bars:
    """The two bars a reading is held to."""

    load_max: float = DEFAULT_MAX_LOAD_AVERAGE
    gpu_max_percent: float = MAX_IDLE_GPU_PERCENT

    def as_record(self) -> dict:
        return {"load_max": self.load_max, "gpu_max_percent": self.gpu_max_percent}


def bars_in_force(environment: dict[str, str] | None = None) -> Bars:
    """The default bars, with the load bar overridden by the environment
    variable where it is set. A value that is not a positive number is an error."""
    environment = os.environ if environment is None else environment
    value = environment.get(LOAD_MAX_VARIABLE)
    if value is None:
        return Bars()
    try:
        load_max = float(value)
    except ValueError as error:
        raise MachineError(f"{LOAD_MAX_VARIABLE}={value!r} is not a number") from error
    if not load_max > 0:
        raise MachineError(f"{LOAD_MAX_VARIABLE}={value!r} is not a positive number")
    return Bars(load_max=load_max)


@dataclass(frozen=True)
class Reading:
    """One reading of the two figures the check waits on."""

    load_average_1m: float
    gpu_utilisation_percent: float

    def idle(self, bars: Bars) -> bool:
        return self.load_average_1m < bars.load_max and self.gpu_utilisation_percent < bars.gpu_max_percent


@dataclass(frozen=True)
class MachineState:
    chip: str
    memory_bytes: int
    os_version: str
    power_source: str
    load_average_1m: float
    gpu_utilisation_percent: float

    @property
    def identity(self) -> Identity:
        return Identity(chip=self.chip, memory_bytes=self.memory_bytes)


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
    `state` carries the last reading of the load average and the GPU, `bars`
    the bars it was held to."""

    state: MachineState
    # False when the state was recorded without being checked.
    checked: bool
    failures: tuple[str, ...]
    # None when the check did not wait: a stand-in, or `read_unchecked`.
    wait: Wait | None = None
    bars: Bars = field(default_factory=Bars)

    @property
    def ready(self) -> bool:
        return self.checked and not self.failures

    @property
    def identity(self) -> Identity:
        return self.state.identity

    def as_record(self) -> dict:
        identity = self.identity
        return {
            "id": identity.id,
            **asdict(self.state),
            "chip_class": identity.chip_class,
            **self.bars.as_record(),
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


def failures(state: MachineState, bars: Bars | None = None) -> tuple[str, ...]:
    """Name every check one state fails under the bars. Each check is
    independent of the others."""
    bars = bars or bars_in_force()
    found = []
    if state.power_source != MAINS_POWER:
        found.append(f"not on mains power: drawing from {state.power_source}")
    if not state.load_average_1m < bars.load_max:
        found.append(
            f"one-minute load average {state.load_average_1m:.2f} is not under {bars.load_max}"
        )
    if not state.gpu_utilisation_percent < bars.gpu_max_percent:
        found.append(
            f"GPU reads {state.gpu_utilisation_percent:.0f} percent, not under {bars.gpu_max_percent:.0f}"
        )
    return tuple(found)


def wait_for_idle(
    read: Callable[[], Reading] = read_reading,
    *,
    bars: Bars | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
    interval_seconds: float = READING_INTERVAL_SECONDS,
    consecutive: int = CONSECUTIVE_READINGS,
    limit_seconds: float = WAIT_LIMIT_SECONDS,
) -> Wait:
    """Read once per interval until `consecutive` readings in a row are idle
    under the bars, or until the limit passes. The first reading is taken at
    once, so a machine that is idle costs two intervals of waiting and no more."""
    bars = bars or bars_in_force()
    started = clock()
    readings: list[Reading] = []
    while True:
        readings.append(read())
        if len(readings) >= consecutive and all(reading.idle(bars) for reading in readings[-consecutive:]):
            return Wait(seconds=clock() - started, passed=True, last_readings=tuple(readings[-consecutive:]))
        if clock() - started >= limit_seconds:
            return Wait(seconds=clock() - started, passed=False, last_readings=tuple(readings[-consecutive:]))
        sleep(interval_seconds)


def check(bars: Bars | None = None) -> MachineReport:
    """Read the power source once, wait for the idle readings under the bars
    in force, and judge."""
    bars = bars or bars_in_force()
    wait = wait_for_idle(bars=bars)
    state = read_state(wait.last_readings[-1])
    # A passed wait ends on an idle reading, so `failures` can then name the
    # power source only; a failed wait adds the line that says it timed out.
    found = list(failures(state, bars))
    if not wait.passed:
        found.append(
            f"no {CONSECUTIVE_READINGS} consecutive idle readings within {wait.seconds:.0f} seconds"
        )
    return MachineReport(state=state, checked=True, failures=tuple(found), wait=wait, bars=bars)


def read_unchecked(bars: Bars | None = None) -> MachineReport:
    """Read the state once and record it, with the bars in force, without
    checking or waiting."""
    return MachineReport(state=read_state(), checked=False, failures=(), bars=bars or bars_in_force())


def _command(*arguments: str) -> str:
    try:
        completed = subprocess.run(arguments, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MachineError(f"{arguments[0]} could not be run: {error}") from error
    if completed.returncode != 0:
        raise MachineError(f"{arguments[0]} exited {completed.returncode}: {completed.stderr.strip()}")
    return completed.stdout


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.machine",
        description="Name the machine the harness runs on.",
    )
    parser.add_argument("--id", action="store_true", required=True, help="print the machine id the records carry")
    parser.parse_args(arguments)
    try:
        print(identify().id)
    except MachineError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
