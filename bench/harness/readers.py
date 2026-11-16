"""Readers for the GPU time of a process, the system-wide GPU use and the peak
memory of a process.

The readings are those of the report
`261109-1831-request-sets-and-comparison-protocol.md`, part (f). None needs
`sudo`. Each reads a child of the harness and equally a process the harness did
not start, as long as that process belongs to the same user.

    GPU time of a process   `ioreg -r -c AGXDeviceUserClient -a`: the sum of
                            `accumulatedGPUTime` over the process's entries
    system-wide GPU use     `ioreg -r -d 1 -c IOAccelerator -a`: `Device
                            Utilization %` of `PerformanceStatistics`
    peak footprint          `proc_pid_rusage`, `ri_lifetime_max_phys_footprint`
    resident size           `ri_resident_size` of the same call, which is the
                            size now; the peak of a child is `ru_maxrss` from
                            `wait4`, taken by `reap_child`

What the probe established
--------------------------

The report marks two statements of part (f) as inference. The probe
`bench.harness.probes.readers_probe` checked both on the reference machine
(Apple M2 Max, macOS 27.2) on 2026-11-09, and its result file is
`bench/results/probes/readers.json`. Both are confirmed; nothing was refuted,
so no reader had to be corrected.

1. Confirmed: the unit of `accumulatedGPUTime` is nanoseconds. A worker kept
   the GPU busy for 3 s and for 6 s. The growth of its GPU time, divided by
   the wall time in nanoseconds, lay within a few percent of the system-wide
   reading sampled during the same load, and it doubled with the duration.
   A tick of the machine's time base or a microsecond would have put the
   quotient at 0.02 or 0.001 of that reading.
2. Confirmed: the footprint counts GPU allocations. A GPU buffer of 512 MiB
   raised the footprint by 512 MiB.
3. Confirmed: the footprint leaves out the clean pages of a mapped file, and
   the resident size counts them. Reading every page of a file of 256 MiB that
   was mapped read-only raised the resident size by 256 MiB and the footprint
   by less than 1 MiB.

One finding goes beyond the report: the resident size did not count the GPU
buffer. The same 512 MiB raised it by less than 1 MiB; the buffer was filled on
the GPU and never touched from the CPU. Neither figure alone is therefore the
memory of a process that both maps files and holds GPU buffers: the footprint
misses the clean mapped pages, and the resident size misses GPU buffers the CPU
did not touch. The larger of the two can undercount such a process, and their
sum counts ordinary memory twice. The readers return both figures and the
record carries both. One place combines them: the session-mode rule of
`protocol` takes the larger.

The case step 4 left out, a GPU buffer created without a copy over a mapped
file, which is how asirl holds its weights, was probed in step 20 on the same
machine on 2026-11-12 (`bench.harness.probes.mapped_buffer_probe`, result file
`bench/results/probes/mapped_buffer.json`). Metal wraps a read-only private
mapping of a file of 1 GiB without a copy, and a shader reads every word of
it (its checksum equals the CPU's). After that read neither figure counts the
mapping: the footprint grew by 5 636 120 bytes and the resident size by
5 226 496 bytes. A Metal buffer of 1 GiB filled on the GPU raised the
footprint by 1 073 856 512 bytes and the resident size by 131 072 bytes, as in
step 4. In asirl's layout, both buffers touched by the GPU alone, the
footprint therefore counts the Metal buffers and not the mapped weights, the
resident size counts neither, and the larger of the two and their sum both
undercount by the weights. Once the CPU has read every word of both buffers,
each figure counts both in full (footprint 2 154 284 568 bytes above the
start, resident size 2 152 841 216) and their sum counts them twice.
`footprint` and `vmmap --summary` both work without `sudo` and read the
file-backed pages apart: while only the GPU has read the mapping, `vmmap`
lists "mapped file" as 1.1 GiB virtual and 528 KiB resident, and `footprint`
lists the Metal buffer as 1029 MB dirty under "IOAccelerator (graphics)" and
the mapped file as 528 KB clean. So no reading of the process counts weights
the GPU alone reads: a figure for asirl's layout takes them from the size of
the mapped files, or from the virtual size of the "mapped file" regions
`vmmap` reports, beside the footprint.

A probe result is a fact about one machine and one macOS version. After a
system update the probes are cheap to run again.
"""

from __future__ import annotations

import ctypes
import functools
import os
import plistlib
import re
import subprocess
import threading
from dataclasses import dataclass
from typing import Callable, Mapping

IOREG = "/usr/sbin/ioreg"
LIBPROC = "/usr/lib/libproc.dylib"

# <sys/resource.h>: the flavor of `struct rusage_info_v4`.
_RUSAGE_INFO_V4 = 4
# The 64-bit fields of `struct rusage_info_v4` after its 16-byte `ri_uuid`, in
# the order of <sys/resource.h> of the macOS 27.2 SDK.
_RUSAGE_INFO_V4_FIELDS = (
    "ri_user_time",
    "ri_system_time",
    "ri_pkg_idle_wkups",
    "ri_interrupt_wkups",
    "ri_pageins",
    "ri_wired_size",
    "ri_resident_size",
    "ri_phys_footprint",
    "ri_proc_start_abstime",
    "ri_proc_exit_abstime",
    "ri_child_user_time",
    "ri_child_system_time",
    "ri_child_pkg_idle_wkups",
    "ri_child_interrupt_wkups",
    "ri_child_pageins",
    "ri_child_elapsed_abstime",
    "ri_diskio_bytesread",
    "ri_diskio_byteswritten",
    "ri_cpu_time_qos_default",
    "ri_cpu_time_qos_maintenance",
    "ri_cpu_time_qos_background",
    "ri_cpu_time_qos_utility",
    "ri_cpu_time_qos_legacy",
    "ri_cpu_time_qos_user_initiated",
    "ri_cpu_time_qos_user_interactive",
    "ri_billed_system_time",
    "ri_serviced_system_time",
    "ri_logical_writes",
    "ri_lifetime_max_phys_footprint",
    "ri_instructions",
    "ri_cycles",
    "ri_billed_energy",
    "ri_serviced_energy",
    "ri_interval_max_phys_footprint",
    "ri_runnable_time",
)

_CREATOR = re.compile(r"^pid (\d+),")


class ReaderError(RuntimeError):
    """A reading could not be taken."""


@dataclass(frozen=True)
class GpuTime:
    """Accumulated GPU time of one process over all its GPU connections."""

    connections: int
    nanoseconds: int


@dataclass(frozen=True)
class SystemGpu:
    """The system-wide reading of the GPU driver."""

    utilisation_percent: float
    in_use_bytes: int
    allocated_bytes: int


@dataclass(frozen=True)
class ProcessMemory:
    """Memory figures of one process, in bytes."""

    # `ri_lifetime_max_phys_footprint`: the peak footprint since the process started.
    peak_footprint_bytes: int
    # `ri_phys_footprint`: the footprint now.
    footprint_bytes: int
    # `ri_resident_size`: the resident size now. It is not a peak.
    resident_bytes: int


@dataclass(frozen=True)
class ChildExit:
    """What `wait4` returned for a child of the harness."""

    returncode: int
    # `ru_maxrss`, which macOS states in bytes.
    peak_resident_bytes: int


# --- GPU time of one process -------------------------------------------------


def parse_gpu_clients(plist: bytes) -> dict[int, GpuTime]:
    """Sum `accumulatedGPUTime` per process identifier over the entries of
    `ioreg -r -c AGXDeviceUserClient -a`."""
    totals: dict[int, list[int]] = {}
    for entry in _load_plist(plist):
        match = _CREATOR.match(entry.get("IOUserClientCreator", ""))
        if match is None:
            continue
        total = totals.setdefault(int(match.group(1)), [0, 0])
        total[0] += 1
        total[1] += sum(usage.get("accumulatedGPUTime", 0) for usage in entry.get("AppUsage", ()))
    return {pid: GpuTime(connections, time) for pid, (connections, time) in totals.items()}


def gpu_times() -> dict[int, GpuTime]:
    """The GPU time of every process that holds a GPU connection."""
    return parse_gpu_clients(_ioreg("-r", "-c", "AGXDeviceUserClient", "-a", "-w", "0"))


def gpu_time(pid: int) -> GpuTime:
    """The GPU time of one process. A process without a GPU connection reads as
    zero connections and zero time, which is the true reading for a project
    that computes on the CPU. The entries vanish with the process, so the
    reading is taken while it lives."""
    return gpu_times().get(pid, GpuTime(connections=0, nanoseconds=0))


# --- System-wide GPU use -----------------------------------------------------


def parse_system_gpu(plist: bytes) -> SystemGpu:
    """Read `PerformanceStatistics` from `ioreg -r -d 1 -c IOAccelerator -a`."""
    statistics = [
        entry["PerformanceStatistics"]
        for entry in _load_plist(plist)
        if "PerformanceStatistics" in entry
    ]
    if len(statistics) != 1:
        raise ReaderError(
            f"expected one GPU with PerformanceStatistics in the I/O registry, found {len(statistics)}"
        )
    try:
        return SystemGpu(
            utilisation_percent=float(statistics[0]["Device Utilization %"]),
            in_use_bytes=int(statistics[0]["In use system memory"]),
            allocated_bytes=int(statistics[0]["Alloc system memory"]),
        )
    except KeyError as error:
        raise ReaderError(f"PerformanceStatistics lacks the key {error}") from error


def system_gpu() -> SystemGpu:
    return parse_system_gpu(_ioreg("-r", "-d", "1", "-w", "0", "-c", "IOAccelerator", "-a"))


class SystemGpuSampler:
    """Samples the system-wide GPU use at a fixed interval on a thread of its
    own, from `start` to `stop`. The first sample is taken one interval after
    the start, so a load shorter than the interval yields no sample."""

    def __init__(
        self, interval_seconds: float = 1.0, read: Callable[[], SystemGpu] = system_gpu
    ) -> None:
        self._interval = interval_seconds
        self._read = read
        self._samples: list[float] = []
        self._error: BaseException | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="system-gpu-sampler", daemon=True)

    def start(self) -> "SystemGpuSampler":
        self._thread.start()
        return self

    def stop(self) -> tuple[float, ...]:
        """End the sampling and return the utilisation samples in percent. A
        reading that failed on the thread is raised here."""
        self._stop.set()
        self._thread.join()
        if self._error is not None:
            raise ReaderError("system-wide GPU sampling failed") from self._error
        return tuple(self._samples)

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self._samples.append(self._read().utilisation_percent)
            except BaseException as error:  # handed to the caller of `stop`
                self._error = error
                return


# --- Peak memory of one process ----------------------------------------------


def process_memory(pid: int) -> ProcessMemory:
    """Footprint and resident size of a process of the same user, own child or not."""
    info = _RusageInfoV4()
    if _libproc().proc_pid_rusage(pid, _RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        error = ctypes.get_errno()
        raise ReaderError(f"proc_pid_rusage for process {pid} failed: {os.strerror(error)}")
    return ProcessMemory(
        peak_footprint_bytes=info.ri_lifetime_max_phys_footprint,
        footprint_bytes=info.ri_phys_footprint,
        resident_bytes=info.ri_resident_size,
    )


def reap_child(process: subprocess.Popen) -> ChildExit:
    """Wait for a child that was told to end and return its exit code with its
    peak resident size. This call replaces `process.wait()`: the resource usage
    of a child can be collected once only, at the moment it is reaped."""
    if process.returncode is not None:
        raise ReaderError(
            f"process {process.pid} was already reaped; its peak resident size is lost"
        )
    _, status, usage = os.wait4(process.pid, 0)
    returncode = os.waitstatus_to_exitcode(status)
    # The `Popen` object would otherwise wait again for a child that is gone.
    process.returncode = returncode
    return ChildExit(returncode=returncode, peak_resident_bytes=usage.ru_maxrss)


# --- The readers as the protocol runner takes them ---------------------------


class SystemReaders:
    """The three readers behind the interface `protocol.Readers`. Tests hand
    the runner a stand-in instead, so no test reads the machine."""

    def gpu_time_ns(self, pid: int) -> int:
        return gpu_time(pid).nanoseconds

    def memory(self, pid: int) -> ProcessMemory:
        return process_memory(pid)

    def start_system_gpu_sampler(self) -> SystemGpuSampler:
        return SystemGpuSampler().start()


# --- Internals ---------------------------------------------------------------


class _RusageInfoV4(ctypes.Structure):
    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64) for name in _RUSAGE_INFO_V4_FIELDS
    ]


@functools.lru_cache(maxsize=1)
def _libproc() -> ctypes.CDLL:
    library = ctypes.CDLL(LIBPROC, use_errno=True)
    library.proc_pid_rusage.argtypes = (ctypes.c_int, ctypes.c_int, ctypes.c_void_p)
    library.proc_pid_rusage.restype = ctypes.c_int
    return library


def _ioreg(*arguments: str) -> bytes:
    try:
        completed = subprocess.run([IOREG, *arguments], capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ReaderError(f"ioreg could not be run: {error}") from error
    if completed.returncode != 0:
        message = completed.stderr.decode("utf-8", "replace").strip()
        raise ReaderError(f"ioreg exited {completed.returncode}: {message}")
    return completed.stdout


def _load_plist(plist: bytes) -> list[Mapping]:
    # `ioreg -a` prints nothing at all when no entry matches.
    if not plist.strip():
        return []
    try:
        entries = plistlib.loads(plist)
    except Exception as error:
        raise ReaderError(f"ioreg did not print a property list: {error}") from error
    if not isinstance(entries, list):
        raise ReaderError("ioreg printed a property list that is not an array")
    return entries
