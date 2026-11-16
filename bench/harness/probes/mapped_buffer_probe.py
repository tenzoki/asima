"""Probe of the mapped-buffer case: how do the two memory figures count a GPU
buffer created without a copy over a mapped file?

    python3 -B -m bench.harness.probes.mapped_buffer_probe --out bench/results/probes/mapped_buffer.json

The probe of step 4 (`readers_probe`) established that the peak footprint
counts GPU allocations and leaves out the clean pages of a mapped file, and
that the resident size counts those pages and leaves out a GPU buffer the CPU
never touched. It left one case out, the one asirl's weights are held in: a
file mapped read-only and wrapped as a GPU buffer without a copy. This probe
measures that case and, for contrast, a buffer Metal allocates.

The child is the runtime's example program `mapped_buffer_probe`
(runtime/examples/mapped_buffer_probe.rs), built with cargo before the run. The
probe writes a file of 1 GiB under build/, starts the child on it and sends it
one stage at a time: open the device, map the file, wrap the mapping as a GPU
buffer, read every word of it on the GPU, allocate a Metal buffer of 1 GiB,
fill it on the GPU. At that point the child holds asirl's layout, both buffers
touched by the GPU alone. For contrast the CPU then reads every word of the
mapping and every word of the Metal buffer. After each stage the probe takes
the footprint and the resident size of the child with `bench.harness.readers`,
and when the child ends its peak resident size from `wait4`. Once, in asirl's
layout, it runs `footprint` and `vmmap --summary` on the child and records
whether each works without `sudo` and what it reports for the mapped file and
for the GPU buffer.

The result file states per stage the growth of both figures against the sizes
the stage is known to hold, and for asirl's layout whether the footprint, the
resident size, the larger of the two and their sum match the known sizes,
undercount them or overcount them; the same four readings are stated after
the CPU reads. If the wrap of the read-only mapping fails, the failure is
recorded and the GPU read of the mapping is skipped.

Exit status: 0 when every reading was taken, whatever the readings show. 1 when
a reading could not be taken, the child failed a stage other than the wrap, or
the child did not end with status 0.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import select
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from bench.harness import machine, readers

SCHEMA = 1

ROOT = Path(__file__).resolve().parents[3]
PROGRAM = ROOT / "target" / "release" / "examples" / "mapped_buffer_probe"
MAPPED_FILE = ROOT / "build" / "probes" / "mapped_buffer.bin"

MAPPED_FILE_BYTES = 2**30
GPU_BUFFER_BYTES = 2**30

# A figure matches a known size when its growth lies within this share of it.
MATCH_TOLERANCE = 0.1
MATCHES = "matches"
UNDERCOUNTS = "undercounts"
OVERCOUNTS = "overcounts"

REPLY_TIMEOUT_SECONDS = 300

# The stages in order, each with what the child holds after it: whether the
# mapped file is mapped and whether the Metal buffer is allocated.
STAGES = (
    ("open", False, False),
    ("map", True, False),
    ("wrap", True, False),
    ("gpu_read_mapping", True, False),
    ("alloc", True, True),
    ("gpu_fill", True, True),
    ("cpu_read_mapping", True, True),
    ("cpu_read_alloc", True, True),
)
WRAP = "wrap"
GPU_READ_MAPPING = "gpu_read_mapping"
# The stage after which the child holds asirl's layout: the mapping wrapped as
# a GPU buffer and a Metal buffer, both touched by the GPU alone. The system
# tools are run there.
ASIRL_LAYOUT_AFTER = "gpu_fill"


class ProbeError(RuntimeError):
    """A reading could not be taken."""


# --- Pure parts, tested without a GPU -------------------------------------------


def parse_reply(line: str) -> dict[str, str]:
    """A reply of the child: `ok`, then tab-separated `key=value` fields, or
    `error`, a tab and the message. Returns the fields; an error reply raises."""
    parts = line.rstrip("\n").split("\t")
    if parts[0] == "ok":
        fields = {}
        for part in parts[1:]:
            key, separator, value = part.partition("=")
            if not separator:
                raise ProbeError(f"the child answered with a field without a value: {part!r}")
            fields[key] = value
        return fields
    if parts[0] == "error":
        raise ChildStageError("\t".join(parts[1:]) or "no message")
    raise ProbeError(f"the child answered with something else than ok or error: {line!r}")


class ChildStageError(ProbeError):
    """The child reports that a stage failed."""


def reading_verdict(growth_bytes: int, known_bytes: int) -> str:
    """Whether a figure's growth matches the known size, undercounts it or
    overcounts it. With nothing known, any growth within the tolerance of a
    page's worth of bookkeeping counts as a match."""
    if known_bytes == 0:
        return MATCHES if abs(growth_bytes) <= MATCH_TOLERANCE * 2**20 else OVERCOUNTS
    share = growth_bytes / known_bytes
    if share < 1 - MATCH_TOLERANCE:
        return UNDERCOUNTS
    if share > 1 + MATCH_TOLERANCE:
        return OVERCOUNTS
    return MATCHES


def figures_against(known_bytes: int, footprint_growth: int, resident_growth: int) -> dict[str, dict[str, Any]]:
    """The four candidate readings against the known size: the two figures,
    the larger of the two and their sum."""
    candidates = {
        "footprint": footprint_growth,
        "resident": resident_growth,
        "larger": max(footprint_growth, resident_growth),
        "sum": footprint_growth + resident_growth,
    }
    return {
        name: {"growth_bytes": growth, "verdict": reading_verdict(growth, known_bytes)}
        for name, growth in candidates.items()
    }


def memory_record(memory: readers.ProcessMemory) -> dict[str, int]:
    return {
        "footprint_bytes": memory.footprint_bytes,
        "peak_footprint_bytes": memory.peak_footprint_bytes,
        "resident_bytes": memory.resident_bytes,
    }


def stage_record(
    stage: str,
    known: dict[str, int],
    reply: dict[str, str] | None,
    error: str | None,
    start: readers.ProcessMemory,
    before: readers.ProcessMemory,
    after: readers.ProcessMemory,
) -> dict[str, Any]:
    """One stage of the result: what the child holds after it, what it
    answered, the readings and the growth since the start against the known
    sizes."""
    known_total = sum(known.values())
    return {
        "stage": stage,
        "known_bytes": {**known, "total": known_total},
        "reply": reply,
        "error": error,
        "memory": memory_record(after),
        "growth_in_stage": {
            "footprint_bytes": after.footprint_bytes - before.footprint_bytes,
            "resident_bytes": after.resident_bytes - before.resident_bytes,
        },
        "growth_since_start": figures_against(
            known_total, after.footprint_bytes - start.footprint_bytes, after.resident_bytes - start.resident_bytes
        ),
    }


def tool_report(name: str, completed: subprocess.CompletedProcess | None, error: str | None) -> dict[str, Any]:
    """What a system tool reported about the child, with the lines that name
    the mapped file or the GPU memory."""
    if completed is None:
        return {"tool": name, "works_without_sudo": False, "error": error}
    output = completed.stdout
    keywords = ("mapped file", "iokit", "ioaccelerator", "metal", "gpu", "footprint", "physical footprint")
    lines = [line.rstrip() for line in output.splitlines() if any(word in line.lower() for word in keywords)]
    return {
        "tool": name,
        "works_without_sudo": completed.returncode == 0,
        "returncode": completed.returncode,
        "stderr": completed.stderr.strip(),
        "lines_about_mapped_file_and_gpu": lines,
        "output": output,
    }


# --- The child -------------------------------------------------------------------


class _Child:
    """The child process and the line protocol with it."""

    def __init__(self, program: Path, mapped_file: Path, gpu_buffer_bytes: int) -> None:
        self.process = subprocess.Popen(
            [str(program), str(mapped_file), str(gpu_buffer_bytes)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )

    @property
    def pid(self) -> int:
        return self.process.pid

    def stage(self, name: str) -> dict[str, str]:
        assert self.process.stdin is not None and self.process.stdout is not None
        self.process.stdin.write(name + "\n")
        self.process.stdin.flush()
        readable, _, _ = select.select([self.process.stdout], [], [], REPLY_TIMEOUT_SECONDS)
        if not readable:
            raise ProbeError(f"the child did not answer stage {name} within {REPLY_TIMEOUT_SECONDS} s")
        line = self.process.stdout.readline()
        if not line:
            raise ProbeError(f"the child ended without an answer to stage {name}")
        return parse_reply(line)

    def end(self) -> readers.ChildExit:
        assert self.process.stdin is not None
        self.process.stdin.write("quit\n")
        self.process.stdin.close()
        return readers.reap_child(self.process)

    def kill(self) -> None:
        if self.process.returncode is None:
            if self.process.stdin is not None and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def build_program() -> None:
    """Builds the child with cargo, offline, in the release profile."""
    command = ["cargo", "build", "--release", "--offline", "-p", "asirl", "--example", "mapped_buffer_probe"]
    try:
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    except OSError as error:
        raise ProbeError(f"cargo could not be run: {error}") from error
    if completed.returncode != 0:
        raise ProbeError(f"cargo build exited {completed.returncode}:\n{completed.stderr}")
    if not PROGRAM.exists():
        raise ProbeError(f"cargo built nothing at {PROGRAM}")


def write_mapped_file(path: Path, size: int) -> None:
    """A file of `size` bytes of a repeated random block, so that no page is a
    zero page the system could share."""
    path.parent.mkdir(parents=True, exist_ok=True)
    block = os.urandom(2**20)
    with open(path, "wb") as file:
        written = 0
        while written < size:
            chunk = block[: min(len(block), size - written)]
            file.write(chunk)
            written += len(chunk)
        file.flush()
        os.fsync(file.fileno())


def run_tool(command: Sequence[str]) -> tuple[subprocess.CompletedProcess | None, str | None]:
    try:
        return subprocess.run(list(command), capture_output=True, text=True, timeout=120, check=False), None
    except (OSError, subprocess.TimeoutExpired) as error:
        return None, f"{command[0]} could not be run: {error}"


def system_tools(pid: int) -> dict[str, dict[str, Any]]:
    report = {}
    for name, command in (("footprint", ["/usr/bin/footprint", str(pid)]), ("vmmap_summary", ["/usr/bin/vmmap", "--summary", str(pid)])):
        completed, error = run_tool(command)
        report[name] = tool_report(name, completed, error)
    return report


def probe(mapped_file_bytes: int = MAPPED_FILE_BYTES, gpu_buffer_bytes: int = GPU_BUFFER_BYTES) -> dict[str, Any]:
    """Take every reading and return the result. Raises `ProbeError` or
    `readers.ReaderError` when a reading could not be taken."""
    state = machine.read_unchecked().as_record()
    build_program()
    write_mapped_file(MAPPED_FILE, mapped_file_bytes)
    try:
        child = _Child(PROGRAM, MAPPED_FILE, gpu_buffer_bytes)
        try:
            result = _run_stages(child, mapped_file_bytes, gpu_buffer_bytes)
            ended = child.end()
        finally:
            child.kill()
    finally:
        MAPPED_FILE.unlink(missing_ok=True)
    if ended.returncode != 0:
        raise ProbeError(f"the child exited {ended.returncode}")
    result["wait4_peak_resident_bytes"] = ended.peak_resident_bytes

    layout = next(stage for stage in result["stages"] if stage["stage"] == ASIRL_LAYOUT_AFTER)
    last = result["stages"][-1]
    return {
        "probe": "mapped_buffer",
        "schema": SCHEMA,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": state,
        "python": platform.python_version(),
        "program": str(PROGRAM.relative_to(ROOT)),
        "device": result.pop("device"),
        "mapped_file_bytes": mapped_file_bytes,
        "gpu_buffer_bytes": gpu_buffer_bytes,
        "wrap_of_read_only_mapping": result.pop("wrap"),
        "asirl_layout": {
            "description": "a read-only file mapping wrapped as a GPU buffer without a copy and read by the GPU, beside a Metal buffer of the same size filled by the GPU; the CPU has touched neither",
            "known_bytes": layout["known_bytes"]["total"],
            "readings": layout["growth_since_start"],
        },
        "after_cpu_reads": {
            "description": "the same two buffers after the CPU read every word of both",
            "known_bytes": last["known_bytes"]["total"],
            "readings": last["growth_since_start"],
        },
        **result,
    }


def _run_stages(child: _Child, mapped_file_bytes: int, gpu_buffer_bytes: int) -> dict[str, Any]:
    stages: list[dict[str, Any]] = []
    wrap: dict[str, Any] = {"succeeded": False, "error": "the wrap stage did not run"}
    device: dict[str, str] = {}
    tools: dict[str, Any] | None = None
    start = readers.process_memory(child.pid)
    before = start
    wrap_failed = False
    for name, mapped, allocated in STAGES:
        known = {"mapped_file": mapped_file_bytes if mapped else 0, "gpu_buffer": gpu_buffer_bytes if allocated else 0}
        reply: dict[str, str] | None = None
        error: str | None = None
        if name == GPU_READ_MAPPING and wrap_failed:
            error = "skipped: the wrap of the mapping failed"
        else:
            started = time.perf_counter()
            try:
                reply = child.stage(name)
                reply["wall_seconds"] = f"{time.perf_counter() - started:.6f}"
            except ChildStageError as failure:
                if name != WRAP:
                    raise
                error = str(failure)
                wrap_failed = True
        if name == "open" and reply is not None:
            device = {"name": reply.get("device", ""), "gpu_family": int(reply.get("gpu_family", "0")), "page_size": int(reply.get("page_size", "0"))}
            # The device and the compiled library are part of the child's
            # baseline, so the start reading is taken after the open stage.
            start = readers.process_memory(child.pid)
            before = start
        if name == WRAP:
            wrap = {"succeeded": error is None, "error": error}
        after = readers.process_memory(child.pid)
        stages.append(stage_record(name, known, reply, error, start, before, after))
        before = after
        if name == ASIRL_LAYOUT_AFTER:
            tools = system_tools(child.pid)
    return {"device": device, "wrap": wrap, "stages": stages, "system_tools": tools}


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.probes.mapped_buffer_probe",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--out", metavar="FILE", required=True, help="where the result is written")
    options = parser.parse_args(arguments)

    try:
        result = probe()
    except (ProbeError, readers.ReaderError, machine.MachineError) as error:
        print(f"mapped-buffer probe: a reading could not be taken: {error}", file=sys.stderr)
        return 1
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    wrap = result["wrap_of_read_only_mapping"]
    print(f"wrap of the read-only mapping: {'succeeded' if wrap['succeeded'] else 'failed: ' + str(wrap['error'])}")
    for stage in result["stages"]:
        readings = stage["growth_since_start"]
        print(
            f"{stage['stage']:<18}known {stage['known_bytes']['total']:>11}  footprint {readings['footprint']['growth_bytes']:>11} {readings['footprint']['verdict']:<11} resident {readings['resident']['growth_bytes']:>11} {readings['resident']['verdict']}"
        )
    for key, label in (("asirl_layout", "asirl's layout, GPU reads only"), ("after_cpu_reads", "after the CPU reads")):
        readings = result[key]["readings"]
        print(f"{label}: " + ", ".join(f"{name} {reading['verdict']}" for name, reading in readings.items()))
    for name, tool in (result["system_tools"] or {}).items():
        print(f"{name}: {'works without sudo' if tool['works_without_sudo'] else 'does not work: ' + str(tool.get('error') or tool.get('stderr'))}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
