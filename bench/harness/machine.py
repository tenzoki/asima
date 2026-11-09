"""Machine state and the checks before a session.

The report `261109-1831-request-sets-and-comparison-protocol.md`, part (d),
"The session", fixes three checks: the machine is on mains power, the
one-minute load average is under 1.0 and the idle GPU reads under 5 percent.
The two thresholds are the report's choice.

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
from dataclasses import asdict, dataclass

from bench.harness import readers

MAX_LOAD_AVERAGE = 1.0
MAX_IDLE_GPU_PERCENT = 5.0

MAINS_POWER = "AC Power"

_POWER_SOURCE = re.compile(r"Now drawing from '([^']*)'")


class MachineError(RuntimeError):
    """The machine state could not be read."""


@dataclass(frozen=True)
class MachineState:
    chip: str
    memory_bytes: int
    os_version: str
    power_source: str
    load_average_1m: float
    gpu_utilisation_percent: float


@dataclass(frozen=True)
class MachineReport:
    """The state at the start of a session and what the checks made of it."""

    state: MachineState
    # False when the state was recorded without being checked.
    checked: bool
    failures: tuple[str, ...]

    @property
    def ready(self) -> bool:
        return self.checked and not self.failures

    def as_record(self) -> dict:
        return {**asdict(self.state), "checked": self.checked, "failures": list(self.failures)}


def parse_power_source(pmset_output: str) -> str:
    """Take the power source from the first line of `pmset -g batt`."""
    match = _POWER_SOURCE.search(pmset_output)
    if match is None:
        raise MachineError("pmset -g batt names no power source")
    return match.group(1)


def read_state() -> MachineState:
    return MachineState(
        chip=_command("/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string").strip(),
        memory_bytes=int(_command("/usr/sbin/sysctl", "-n", "hw.memsize")),
        os_version=platform.mac_ver()[0],
        power_source=parse_power_source(_command("/usr/bin/pmset", "-g", "batt")),
        load_average_1m=os.getloadavg()[0],
        gpu_utilisation_percent=readers.system_gpu().utilisation_percent,
    )


def failures(state: MachineState) -> tuple[str, ...]:
    """Name every check the state fails. Each check is independent of the others."""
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


def check() -> MachineReport:
    """Read the state and check it."""
    state = read_state()
    return MachineReport(state=state, checked=True, failures=failures(state))


def read_unchecked() -> MachineReport:
    """Read the state and record it without checking."""
    return MachineReport(state=read_state(), checked=False, failures=())


def _command(*arguments: str) -> str:
    try:
        completed = subprocess.run(arguments, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise MachineError(f"{arguments[0]} could not be run: {error}") from error
    if completed.returncode != 0:
        raise MachineError(f"{arguments[0]} exited {completed.returncode}: {completed.stderr.strip()}")
    return completed.stdout
