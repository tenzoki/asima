"""Probe of the readers: what do the GPU time and the memory figures measure?

    python3 -m bench.harness.probes.readers_probe --out bench/results/probes/readers.json

The report `261109-1831-request-sets-and-comparison-protocol.md`, part (f),
marks two statements as inference. This probe confirms or refutes them on the
machine it runs on.

1. The unit of `accumulatedGPUTime` is nanoseconds. A worker process keeps the
   GPU busy for a known time, twice. If the unit is nanoseconds, the growth of
   the worker's GPU time divided by the wall time in nanoseconds is the share
   of that time the GPU was busy, and it has to agree with the system-wide
   reading sampled during the same load.
2. The memory footprint counts GPU allocations and leaves out clean pages of a
   mapped file, which the resident size counts. The worker allocates a GPU
   buffer of known size, then maps a file of known size read-only and reads
   every page of it. The growth of both figures is set against the two sizes.

Each statement gets the verdict `confirmed`, `refuted` or `inconclusive`. The
probe also notes whether the resident size counts the GPU buffer, which the
report does not state.

The probe reads the worker through `bench.harness.readers`, so it exercises the
readers on a child of the harness. It then reads one process it did not start
with each reader: the GPU time of another process that holds a GPU connection,
and the memory of the probe's parent process.

The worker is this module run with `--worker`. It alone imports `mlx`, from
the Python that runs the probe; nothing else in the harness does. Its mapped
file lives in a temporary directory outside the repository, and the worker
removes both before it ends.

Exit status: 0 when the readings for both statements and both foreign readings
were taken, whatever they show. 1 when a reading could not be taken.
"""

from __future__ import annotations

import argparse
import json
import mmap
import os
import platform
import select
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from bench.harness import machine, readers

SCHEMA = 1

LOAD_SECONDS = (3.0, 6.0)
GPU_BUFFER_BYTES = 512 * 2**20
MAPPED_FILE_BYTES = 256 * 2**20

CONFIRMED = "confirmed"
REFUTED = "refuted"
INCONCLUSIVE = "inconclusive"

# The unit. With nanoseconds the quotient of the GPU share by the system-wide
# reading is near 1. The neighbouring units lie far outside the band: ticks of
# the machine's time base (125/3 ns) give about 0.024, microseconds 0.001.
UNIT_AGREES = (0.75, 1.25)
UNIT_DISAGREES_OUTSIDE = (0.2, 5.0)
# A load the system-wide reading shows at less than this is no known load.
MINIMUM_LOAD_PERCENT = 20.0

# Memory. A figure counts an allocation when it grows by at least this share of
# the allocation's size, and leaves it out when it grows by at most that share.
COUNTED_AT_LEAST = 0.9
LEFT_OUT_AT_MOST = 0.1

REPLY_TIMEOUT_SECONDS = 120


class ProbeError(RuntimeError):
    """A reading could not be taken."""


# --- Verdicts ----------------------------------------------------------------


def unit_verdict(loads: Sequence[dict]) -> str:
    """Judge "the unit is nanoseconds" from the loads. Each load carries
    `gpu_share_if_nanoseconds` and `system_utilisation_mean_percent`."""
    quotients = []
    for load in loads:
        mean = load["system_utilisation_mean_percent"]
        if mean is None or mean < MINIMUM_LOAD_PERCENT:
            return INCONCLUSIVE
        quotients.append(load["gpu_share_if_nanoseconds"] / (mean / 100.0))
    if not quotients:
        return INCONCLUSIVE
    if all(UNIT_AGREES[0] <= quotient <= UNIT_AGREES[1] for quotient in quotients):
        return CONFIRMED
    low, high = UNIT_DISAGREES_OUTSIDE
    if all(quotient < low or quotient > high for quotient in quotients):
        return REFUTED
    return INCONCLUSIVE


def counts_verdict(growth_bytes: int, size_bytes: int) -> str:
    """Judge "this figure counts the allocation" from the figure's growth."""
    share = growth_bytes / size_bytes
    if share >= COUNTED_AT_LEAST:
        return CONFIRMED
    if share <= LEFT_OUT_AT_MOST:
        return REFUTED
    return INCONCLUSIVE


def leaves_out_verdict(growth_bytes: int, size_bytes: int) -> str:
    """Judge "this figure leaves the allocation out": the mirror of `counts_verdict`."""
    return {CONFIRMED: REFUTED, REFUTED: CONFIRMED, INCONCLUSIVE: INCONCLUSIVE}[
        counts_verdict(growth_bytes, size_bytes)
    ]


# --- The probe ---------------------------------------------------------------


class _Worker:
    """The worker process and the line protocol with it: one JSON object per
    line in each direction."""

    def __init__(self) -> None:
        # The worker writes bytecode caches exactly when the probe itself does.
        no_bytecode = ["-B"] if sys.dont_write_bytecode else []
        self.process = subprocess.Popen(
            [sys.executable, *no_bytecode, "-m", "bench.harness.probes.readers_probe", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        try:
            self.ready = self._reply()
        except BaseException:
            self.kill()
            raise

    @property
    def pid(self) -> int:
        return self.process.pid

    def ask(self, **command: Any) -> dict:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()
        return self._reply()

    def _reply(self) -> dict:
        assert self.process.stdout is not None
        readable, _, _ = select.select([self.process.stdout], [], [], REPLY_TIMEOUT_SECONDS)
        if not readable:
            raise ProbeError(f"the worker did not answer within {REPLY_TIMEOUT_SECONDS} s")
        line = self.process.stdout.readline()
        if not line:
            raise ProbeError("the worker ended without an answer")
        try:
            reply = json.loads(line)
        except json.JSONDecodeError as error:
            raise ProbeError(f"the worker answered with something else than JSON: {line!r}") from error
        if "error" in reply:
            raise ProbeError(f"the worker reports: {reply['error']}")
        return reply

    def end(self) -> readers.ChildExit:
        """Tell the worker to end and reap it with its peak resident size."""
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps({"do": "quit"}) + "\n")
        self.process.stdin.close()
        return readers.reap_child(self.process)

    def kill(self) -> None:
        if self.process.returncode is None:
            # Closing its input makes the worker remove its file and end.
            if self.process.stdin is not None and not self.process.stdin.closed:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


def _memory_as_record(memory: readers.ProcessMemory) -> dict:
    return {
        "footprint_bytes": memory.footprint_bytes,
        "peak_footprint_bytes": memory.peak_footprint_bytes,
        "resident_bytes": memory.resident_bytes,
    }


def _growth(size: int, before: readers.ProcessMemory, after: readers.ProcessMemory) -> dict:
    return {
        "bytes": size,
        "footprint_growth_bytes": after.footprint_bytes - before.footprint_bytes,
        "resident_growth_bytes": after.resident_bytes - before.resident_bytes,
        "before": _memory_as_record(before),
        "after": _memory_as_record(after),
    }


def _probe_gpu_time(worker: _Worker) -> dict:
    loads = []
    for seconds in LOAD_SECONDS:
        before = readers.gpu_time(worker.pid)
        sampler = readers.SystemGpuSampler().start()
        try:
            reply = worker.ask(do="gpu_load", seconds=seconds)
        finally:
            samples = sampler.stop()
        after = readers.gpu_time(worker.pid)
        growth = after.nanoseconds - before.nanoseconds
        loads.append(
            {
                "requested_seconds": seconds,
                "wall_ns": reply["wall_ns"],
                "iterations": reply["iterations"],
                "gpu_connections": after.connections,
                "accumulated_gpu_time_growth": growth,
                "gpu_share_if_nanoseconds": growth / reply["wall_ns"],
                "system_utilisation_samples_percent": list(samples),
                "system_utilisation_mean_percent": sum(samples) / len(samples) if samples else None,
            }
        )
    return {"loads": loads}


def _probe_memory(worker: _Worker) -> dict:
    start = readers.process_memory(worker.pid)
    worker.ask(do="gpu_buffer", bytes=GPU_BUFFER_BYTES)
    with_buffer = readers.process_memory(worker.pid)
    worker.ask(do="file_create", bytes=MAPPED_FILE_BYTES)
    with_file = readers.process_memory(worker.pid)
    worker.ask(do="file_map_and_read")
    with_mapping = readers.process_memory(worker.pid)
    worker.ask(do="file_remove")
    return {
        "gpu_buffer": _growth(GPU_BUFFER_BYTES, start, with_buffer),
        "mapped_file": _growth(MAPPED_FILE_BYTES, with_file, with_mapping),
        "largest_resident_reading_bytes": max(
            reading.resident_bytes for reading in (start, with_buffer, with_file, with_mapping)
        ),
        "peak_footprint_bytes": with_mapping.peak_footprint_bytes,
    }


def _probe_foreign(worker_pid: int) -> dict:
    """Read one process the probe did not start with each reader."""
    foreign: dict[str, dict] = {}
    try:
        others = {
            pid: time
            for pid, time in readers.gpu_times().items()
            if pid not in (worker_pid, os.getpid())
        }
        if not others:
            raise readers.ReaderError("no other process holds a GPU connection")
        busiest = max(others.values(), key=lambda time: time.nanoseconds)
        foreign["gpu_time"] = {
            "taken": True,
            "process": "the process with the largest GPU time among the others",
            "connections": busiest.connections,
            "accumulated_gpu_time": busiest.nanoseconds,
        }
    except readers.ReaderError as error:
        foreign["gpu_time"] = {"taken": False, "error": str(error)}
    try:
        memory = readers.process_memory(os.getppid())
        foreign["memory"] = {
            "taken": True,
            "process": "the parent process of the probe",
            **_memory_as_record(memory),
        }
    except readers.ReaderError as error:
        foreign["memory"] = {"taken": False, "error": str(error)}
    return foreign


def probe() -> dict:
    """Take every reading and return the result. Raises `ProbeError` or
    `readers.ReaderError` when a reading for one of the two statements fails."""
    state = machine.read_unchecked().as_record()
    worker = _Worker()
    try:
        gpu_time = _probe_gpu_time(worker)
        memory = _probe_memory(worker)
        foreign = _probe_foreign(worker.pid)
        ended = worker.end()
    finally:
        worker.kill()
    if ended.returncode != 0:
        raise ProbeError(f"the worker exited {ended.returncode}")
    memory["wait4_peak_resident_bytes"] = ended.peak_resident_bytes

    buffer, mapped = memory["gpu_buffer"], memory["mapped_file"]
    return {
        "probe": "readers",
        "schema": SCHEMA,
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": state,
        "python": platform.python_version(),
        "mlx": worker.ready["mlx"],
        "statements": {
            "the unit of accumulatedGPUTime is nanoseconds": unit_verdict(gpu_time["loads"]),
            "the footprint counts GPU allocations": counts_verdict(
                buffer["footprint_growth_bytes"], buffer["bytes"]
            ),
            "the footprint leaves out clean pages of a mapped file": leaves_out_verdict(
                mapped["footprint_growth_bytes"], mapped["bytes"]
            ),
            "the resident size counts clean pages of a mapped file": counts_verdict(
                mapped["resident_growth_bytes"], mapped["bytes"]
            ),
        },
        "observations": {
            "the resident size counts GPU allocations": counts_verdict(
                buffer["resident_growth_bytes"], buffer["bytes"]
            ),
        },
        "gpu_time": gpu_time,
        "memory": memory,
        "foreign_process": foreign,
    }


# --- The worker --------------------------------------------------------------


def _worker() -> int:
    """Serve the probe's commands until `quit` or the end of the input."""
    replies = sys.stdout
    # Anything a library prints must not land in the line protocol.
    sys.stdout = sys.stderr

    def reply(**fields: Any) -> None:
        replies.write(json.dumps(fields) + "\n")
        replies.flush()

    try:
        import mlx.core as mx
    except ImportError as error:
        reply(error=f"mlx cannot be imported: {error}")
        return 1

    side = 2048
    left = mx.random.normal((side, side))
    right = mx.random.normal((side, side))
    mx.eval(left, right)
    mx.eval(left @ right)
    mx.synchronize()

    held: list[Any] = []
    directory: str | None = None
    mapping: mmap.mmap | None = None
    try:
        reply(ready=True, mlx=mx.__version__, device=str(mx.default_device()))
        for line in sys.stdin:
            command = json.loads(line)
            action = command["do"]
            if action == "quit":
                break
            if action == "gpu_load":
                start = time.perf_counter_ns()
                iterations = 0
                while time.perf_counter_ns() - start < command["seconds"] * 1e9:
                    product = left @ right
                    for _ in range(7):
                        # The factor keeps the values finite along the chain.
                        product = (product @ right) * 1e-3
                    mx.eval(product)
                    iterations += 1
                mx.synchronize()
                reply(wall_ns=time.perf_counter_ns() - start, iterations=iterations)
            elif action == "gpu_buffer":
                buffer = mx.full((command["bytes"],), 7, dtype=mx.uint8)
                mx.eval(buffer)
                mx.synchronize()
                held.append(buffer)
                reply(bytes=command["bytes"])
            elif action == "file_create":
                directory = tempfile.mkdtemp(prefix="asirl-readers-probe-")
                block = os.urandom(2**20)
                with open(os.path.join(directory, "mapped.bin"), "wb") as file:
                    for _ in range(command["bytes"] // len(block)):
                        file.write(block)
                    file.flush()
                    os.fsync(file.fileno())
                reply(bytes=command["bytes"])
            elif action == "file_map_and_read":
                assert directory is not None
                with open(os.path.join(directory, "mapped.bin"), "rb") as file:
                    mapping = mmap.mmap(file.fileno(), 0, flags=mmap.MAP_PRIVATE, prot=mmap.PROT_READ)
                checksum = 0
                for offset in range(0, len(mapping), mmap.PAGESIZE):
                    checksum += mapping[offset]
                reply(bytes=len(mapping), pages=len(mapping) // mmap.PAGESIZE, checksum=checksum)
            elif action == "file_remove":
                if mapping is not None:
                    mapping.close()
                    mapping = None
                assert directory is not None
                shutil.rmtree(directory)
                directory = None
                reply(removed=True)
            else:
                reply(error=f"unknown command {action}")
    finally:
        if mapping is not None:
            mapping.close()
        if directory is not None:
            shutil.rmtree(directory, ignore_errors=True)
    return 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.probes.readers_probe",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", metavar="FILE", help="where the result is written")
    group.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args(arguments)
    if options.worker:
        return _worker()

    try:
        result = probe()
    except (ProbeError, readers.ReaderError, machine.MachineError) as error:
        print(f"readers probe: a reading could not be taken: {error}", file=sys.stderr)
        return 1
    out = Path(options.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for group_name in ("statements", "observations"):
        for statement, verdict in result[group_name].items():
            print(f"{verdict:<13}{statement}")
    print(f"written to {out}")
    not_taken = [name for name, reading in result["foreign_process"].items() if not reading["taken"]]
    if not_taken:
        print(
            f"readers probe: no reading of a foreign process for: {', '.join(not_taken)}",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
