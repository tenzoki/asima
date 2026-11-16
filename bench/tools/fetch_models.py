"""Fetch the files the model manifest lists, and verify them.

    python3 -m bench.tools.fetch_models [--model NAME]      # fetch what is missing
    python3 -m bench.tools.fetch_models --verify            # read-only check

Standard library only. The tool fetches exactly the files `bench/models.toml`
lists, each from its repository at its pinned revision, and nothing else. A
file is complete only once its size and every hash its entry carries have been
checked; until then it lies beside its target under the suffix `.part`, and a
rerun resumes it with an HTTP range request. A file already in place and
verified is not downloaded again.

Where a file lies is decided by `bench.harness.manifest.Manifest.location`
and nowhere else: `models/<dir>/<path>` for a file of `files`, also for one
that comes from its own repository; `models/<dir>/ort/<path>` for a fetched
comparison file; and the root's directory for a comparison file read in place,
which is never fetched.

Two hash kinds. `sha256` is checked as the SHA-256 of the file's bytes.
`git_oid` is checked as the git blob id, the SHA-1 over `blob <size>`, a zero
byte and the file's bytes. An entry that carries both passes both.

Source pages. The documents of `[sources]` are fetched once per language into
`bench/vendor/eurlex/<key>-<language>.html`, and `bench/sources/pages.json`
records key, language, URL, path, size, SHA-256 and fetch date per page. A page
whose file is present with the recorded hash is kept, with its date.

`--verify` changes nothing. It checks every fetched file under the hash kinds
its entry carries, every file read in place under a root by size and SHA-256,
and every source page against `pages.json`. A root that does not exist on this
machine is reported by name.

The client identifies itself with a generic name and sends no token. A
repository that demands one answers 401 or 403, and the file is reported as
unfetchable.
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from bench.harness import manifest as manifests
from bench.harness.manifest import FileEntry, Manifest

HUGGING_FACE = "https://huggingface.co"
USER_AGENT = "asirl-fetch/1"
PART_SUFFIX = ".part"
CHUNK = 1 << 20
TIMEOUT_SECONDS = 60
ATTEMPTS = 6
RETRY_PAUSE_SECONDS = 5
PROGRESS_SECONDS = 30
GIB = 1 << 30
# The download stops before it starts when it would leave less than this.
MINIMUM_FREE_BYTES = 60 * GIB

DEFAULT_MANIFEST = "bench/models.toml"
DEFAULT_MODELS_ROOT = "models"
DEFAULT_PAGES_DIR = "bench/vendor/eurlex"
DEFAULT_PAGES_RECORD = "bench/sources/pages.json"

# Called as `opener(request, timeout=seconds)`, the signature of `urlopen`.
Opener = Callable[..., object]


class FetchError(Exception):
    """A file could not be fetched or did not verify. The message says why."""


# --- Hashes ------------------------------------------------------------------


@dataclass(frozen=True)
class Digests:
    size: int
    sha256: str
    git_oid: str


def digests_of(path: Path) -> Digests:
    """Size, SHA-256 and git blob id of a file, read once."""
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    blob = hashlib.sha1(b"blob %d\0" % size)
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(CHUNK), b""):
            sha256.update(block)
            blob.update(block)
    return Digests(size=size, sha256=sha256.hexdigest(), git_oid=blob.hexdigest())


def verification_problems(entry: FileEntry, path: Path) -> list[str]:
    """Everything in which the file at `path` departs from its entry: absent,
    wrong size, or a hash the entry carries that the bytes do not give. An
    empty list means the file is verified."""
    if not path.is_file():
        return ["missing"]
    actual = digests_of(path)
    problems = []
    if entry.size is not None and actual.size != entry.size:
        problems.append(f"size is {actual.size}, the manifest says {entry.size}")
    if entry.sha256 is not None and actual.sha256 != entry.sha256:
        problems.append(f"SHA-256 is {actual.sha256}, the manifest says {entry.sha256}")
    if entry.git_oid is not None and actual.git_oid != entry.git_oid:
        problems.append(f"git blob id is {actual.git_oid}, the manifest says {entry.git_oid}")
    return problems


# --- Download ----------------------------------------------------------------


def resolve_url(entry: FileEntry) -> str:
    return f"{HUGGING_FACE}/{entry.repository}/resolve/{entry.revision}/{entry.path}"


def _request(url: str, start: int | None) -> urllib.request.Request:
    headers = {"User-Agent": USER_AGENT}
    if start:
        headers["Range"] = f"bytes={start}-"
    return urllib.request.Request(url, headers=headers)


_TRANSIENT = (
    urllib.error.URLError,
    http.client.HTTPException,
    socket.timeout,
    TimeoutError,
    ConnectionError,
)


def download(
    url: str,
    target: Path,
    *,
    opener: Opener = urllib.request.urlopen,
    expected_size: int | None = None,
    log: Callable[[str], None] = lambda line: None,
    attempts: int = ATTEMPTS,
    pause: Callable[[float], None] = time.sleep,
) -> int:
    """Fetch `url` into `target`, resuming `target.part` when it exists.
    Returns the number of bytes fetched in this call. The caller verifies."""
    part = target.with_name(target.name + PART_SUFFIX)
    target.parent.mkdir(parents=True, exist_ok=True)
    fetched = 0
    failure: Exception | None = None
    for attempt in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        if expected_size is not None and have >= expected_size:
            break
        try:
            fetched += _download_once(url, part, have, opener, expected_size, log)
            if expected_size is None or part.stat().st_size >= expected_size:
                break
            # The connection ended without an error before the file was
            # complete; the next attempt asks for the rest.
            failure = FetchError(f"the connection ended at {part.stat().st_size} of {expected_size} bytes")
            if attempt < attempts:
                log(f"    {failure}; attempt {attempt} of {attempts}; resuming")
                pause(RETRY_PAUSE_SECONDS)
            continue
        except urllib.error.HTTPError as error:
            if error.code == 416:
                # The server has nothing past what we hold: the part is complete.
                break
            if error.code in (401, 403):
                raise FetchError(f"HTTP {error.code}: the repository demands an access token, and none is sent") from error
            if error.code == 404:
                raise FetchError("HTTP 404: no such file at this revision") from error
            if 500 <= error.code < 600 and attempt < attempts:
                failure = error
                log(f"    HTTP {error.code}, attempt {attempt} of {attempts}; retrying")
                pause(RETRY_PAUSE_SECONDS)
                continue
            raise FetchError(f"HTTP {error.code}: {error.reason}") from error
        except _TRANSIENT as error:
            failure = error
            if attempt < attempts:
                log(f"    {type(error).__name__}: {error}; attempt {attempt} of {attempts}; resuming")
                pause(RETRY_PAUSE_SECONDS)
                continue
    else:
        raise FetchError(f"gave up after {attempts} attempts: {failure}")
    if not part.exists():
        raise FetchError("nothing was downloaded")
    part.replace(target)
    return fetched


def _download_once(url: str, part: Path, have: int, opener: Opener, expected: int | None, log) -> int:
    request = _request(url, have)
    with opener(request, timeout=TIMEOUT_SECONDS) as response:
        status = getattr(response, "status", 200)
        if status == 206:
            mode = "ab"
        elif status == 200:
            if have:
                log("    the server ignored the range request; starting the file again")
            mode = "wb"
            have = 0
        else:
            raise FetchError(f"HTTP {status} on download")
        written = 0
        last_report = time.monotonic()
        with open(part, mode) as file:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                file.write(block)
                written += len(block)
                now = time.monotonic()
                if now - last_report >= PROGRESS_SECONDS:
                    done = have + written
                    share = f", {100 * done / expected:.0f}%" if expected else ""
                    log(f"    {done / GIB:.2f} GiB{share}")
                    last_report = now
        return written


# --- The plan of what to fetch -----------------------------------------------


@dataclass
class Outcome:
    """What happened to one file in a run."""

    label: str
    state: str  # present | fetched | failed | in-place | verified
    bytes: int = 0
    seconds: float = 0.0
    problems: list[str] = field(default_factory=list)


def fetch_entries(loaded: Manifest, model: str | None) -> list[FileEntry]:
    """The entries to fetch: every file that is not read in place."""
    models = [loaded.model(model)] if model else list(loaded.models)
    return [entry for table in models for entry in manifests.file_entries(table) if not entry.in_place]


def in_place_entries(loaded: Manifest, model: str | None) -> list[FileEntry]:
    models = [loaded.model(model)] if model else list(loaded.models)
    return [entry for table in models for entry in manifests.file_entries(table) if entry.in_place]


def label_of(entry: FileEntry) -> str:
    where = f"{entry.model['dir']}/{entry.path}"
    if entry.role != manifests.ROLE_MODEL:
        where = f"{entry.model['dir']}/{manifests.ORT_DIRECTORY}/{entry.path}"
    return where


def bytes_missing(loaded: Manifest, entries: Iterable[FileEntry], models_root: Path) -> int:
    """The sum of the manifest's sizes of entries whose target is not present
    with the right size, less what a part file already holds."""
    total = 0
    for entry in entries:
        target = loaded.location(entry, models_root)
        if target.is_file() and target.stat().st_size == entry.size:
            continue
        part = target.with_name(target.name + PART_SUFFIX)
        have = part.stat().st_size if part.is_file() else 0
        total += max(0, (entry.size or 0) - have)
    return total


class Fetcher:
    def __init__(
        self,
        loaded: Manifest,
        *,
        models_root: Path,
        opener: Opener = urllib.request.urlopen,
        log: Callable[[str], None] = print,
        pause: Callable[[float], None] = time.sleep,
    ) -> None:
        self.manifest = loaded
        self.models_root = models_root
        self.opener = opener
        self.log = log
        self.pause = pause

    def fetch(self, entry: FileEntry) -> Outcome:
        label = label_of(entry)
        target = self.manifest.location(entry, self.models_root)
        if not verification_problems(entry, target):
            return Outcome(label, "present", bytes=0)
        if target.exists():
            # A file in place that does not verify is not trusted; it is fetched again.
            self.log(f"  {label}: present but not verified; fetching again")
            target.unlink()
        self.log(f"  {label}: fetching {entry.size or 0:,} bytes from {entry.repository} at {entry.revision[:8]}")
        started = time.monotonic()
        try:
            fetched = download(
                resolve_url(entry), target, opener=self.opener, expected_size=entry.size, log=self.log, pause=self.pause
            )
        except FetchError as error:
            return Outcome(label, "failed", problems=[str(error)])
        seconds = time.monotonic() - started
        problems = verification_problems(entry, target)
        if problems:
            # The bytes are not the file the manifest names; they are not kept.
            target.unlink()
            return Outcome(label, "failed", bytes=fetched, seconds=seconds, problems=problems)
        rate = fetched / GIB / seconds if seconds else 0.0
        self.log(f"  {label}: verified, {fetched:,} bytes in {seconds:.0f} s ({rate * 1024:.0f} MiB/s)")
        return Outcome(label, "fetched", bytes=fetched, seconds=seconds)

    def verify(self, entry: FileEntry) -> Outcome:
        label = label_of(entry)
        target = self.manifest.location(entry, self.models_root)
        if entry.in_place:
            root = Path(self.manifest.roots[entry.table["root"]])
            label = f"{entry.table['root']}/{entry.path}"
            if not root.is_dir():
                return Outcome(label, "failed", problems=[f"the root {entry.table['root']} ({root}) does not exist on this machine"])
        problems = verification_problems(entry, target)
        if problems:
            return Outcome(label, "failed", problems=problems)
        return Outcome(label, "in-place" if entry.in_place else "verified", bytes=target.stat().st_size)


# --- Source pages ------------------------------------------------------------


def page_jobs(loaded: Manifest, pages_dir: Path) -> list[dict]:
    """One entry per document and language: key, language, URL and path, in
    the order of the manifest."""
    sources = loaded.sources
    jobs = []
    for document in sources["documents"]:
        for language in document["languages"]:
            jobs.append(
                {
                    "key": document["key"],
                    "celex": document["celex"],
                    "language": language,
                    "url": sources["url_pattern"].format(language=language, celex=document["celex"]),
                    "path": str(pages_dir / f"{document['key']}-{language}.html"),
                }
            )
    return jobs


def read_pages_record(path: Path) -> dict[tuple[str, str], dict]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise FetchError(f"{path}: not a JSON file: {error}") from error
    pages = data.get("pages") if isinstance(data, dict) else None
    if not isinstance(pages, list):
        raise FetchError(f'{path}: no list under the key "pages"')
    return {(page["key"], page["language"]): page for page in pages}


def write_pages_record(path: Path, pages: Sequence[Mapping]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps({"pages": list(pages)}, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")


def fetch_pages(
    loaded: Manifest,
    *,
    pages_dir: Path,
    record_path: Path,
    opener: Opener = urllib.request.urlopen,
    log: Callable[[str], None] = print,
    today: Callable[[], str] = lambda: datetime.now(timezone.utc).date().isoformat(),
) -> tuple[list[dict], list[Outcome]]:
    """Fetch each page once and return the record and the outcomes."""
    recorded = read_pages_record(record_path)
    pages: list[dict] = []
    outcomes: list[Outcome] = []
    for job in page_jobs(loaded, pages_dir):
        label = f"{job['key']}-{job['language']}"
        path = Path(job["path"])
        earlier = recorded.get((job["key"], job["language"]))
        if earlier and path.is_file() and digests_of(path).sha256 == earlier.get("sha256"):
            pages.append(_page_record(job, path, earlier["fetched"]))
            outcomes.append(Outcome(label, "present", bytes=path.stat().st_size))
            continue
        log(f"  page {label}: fetching {job['url']}")
        started = time.monotonic()
        try:
            if path.exists():
                path.unlink()
            fetched = download(job["url"], path, opener=opener, log=log)
        except FetchError as error:
            outcomes.append(Outcome(label, "failed", problems=[str(error)]))
            continue
        pages.append(_page_record(job, path, today()))
        outcomes.append(Outcome(label, "fetched", bytes=fetched, seconds=time.monotonic() - started))
        log(f"  page {label}: {fetched:,} bytes")
    return pages, outcomes


def _page_record(job: Mapping, path: Path, fetched: str) -> dict:
    digests = digests_of(path)
    return {
        "key": job["key"],
        "celex": job["celex"],
        "language": job["language"],
        "url": job["url"],
        "path": job["path"],
        "size": digests.size,
        "sha256": digests.sha256,
        "fetched": fetched,
    }


def verify_pages(loaded: Manifest, *, pages_dir: Path, record_path: Path) -> list[Outcome]:
    outcomes = []
    try:
        recorded = read_pages_record(record_path)
    except FetchError as error:
        return [Outcome(str(record_path), "failed", problems=[str(error)])]
    if not recorded:
        return [Outcome(str(record_path), "failed", problems=["missing"])]
    for job in page_jobs(loaded, pages_dir):
        label = f"{job['key']}-{job['language']}"
        page = recorded.get((job["key"], job["language"]))
        if page is None:
            outcomes.append(Outcome(label, "failed", problems=[f"not recorded in {record_path}"]))
            continue
        path = Path(page.get("path", job["path"]))
        if not path.is_file():
            outcomes.append(Outcome(label, "failed", problems=[f"{path}: missing"]))
            continue
        digests = digests_of(path)
        problems = []
        if digests.size != page.get("size"):
            problems.append(f"size is {digests.size}, recorded is {page.get('size')}")
        if digests.sha256 != page.get("sha256"):
            problems.append(f"SHA-256 is {digests.sha256}, recorded is {page.get('sha256')}")
        outcomes.append(Outcome(label, "failed" if problems else "verified", bytes=digests.size, problems=problems))
    return outcomes


# --- Command line ------------------------------------------------------------


def _summary(outcomes: Sequence[Outcome], log: Callable[[str], None]) -> int:
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.state] = counts.get(outcome.state, 0) + 1
    fetched = [outcome for outcome in outcomes if outcome.state == "fetched"]
    failed = [outcome for outcome in outcomes if outcome.state == "failed"]
    parts = [f"{count} {state}" for state, count in sorted(counts.items())]
    log(", ".join(parts))
    if fetched:
        total = sum(outcome.bytes for outcome in fetched)
        seconds = sum(outcome.seconds for outcome in fetched)
        log(f"fetched {total:,} bytes ({total / GIB:.2f} GiB) in {seconds:.0f} s")
    for outcome in failed:
        for problem in outcome.problems:
            log(f"FAILED  {outcome.label}: {problem}")
    return 1 if failed else 0


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.tools.fetch_models",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, metavar="FILE")
    parser.add_argument("--models-root", default=DEFAULT_MODELS_ROOT, metavar="DIR", help="where the fetched files go")
    parser.add_argument("--pages-dir", default=DEFAULT_PAGES_DIR, metavar="DIR", help="where the source pages go")
    parser.add_argument("--pages-record", default=DEFAULT_PAGES_RECORD, metavar="FILE", help="the record of the pages")
    parser.add_argument("--model", metavar="NAME", help="one model by name or directory; the pages are fetched regardless")
    parser.add_argument("--verify", action="store_true", help="check everything and change nothing")
    parser.add_argument(
        "--minimum-free-gib",
        type=float,
        default=MINIMUM_FREE_BYTES / GIB,
        metavar="N",
        help="refuse a download that would leave less free space (default %(default)s)",
    )
    options = parser.parse_args(arguments)

    try:
        loaded = manifests.load(options.manifest)
    except (OSError, manifests.ManifestError) as error:
        print(f"{options.manifest}: {error}", file=sys.stderr)
        return 1
    models_root = Path(options.models_root)
    pages_dir, record_path = Path(options.pages_dir), Path(options.pages_record)

    try:
        if options.verify:
            fetcher = Fetcher(loaded, models_root=models_root)
            outcomes = [fetcher.verify(entry) for entry in fetch_entries(loaded, options.model)]
            outcomes += [fetcher.verify(entry) for entry in in_place_entries(loaded, options.model)]
            outcomes += verify_pages(loaded, pages_dir=pages_dir, record_path=record_path)
            return _summary(outcomes, print)

        entries = fetch_entries(loaded, options.model)
        needed = bytes_missing(loaded, entries, models_root)
        models_root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(models_root).free
        if free - needed < options.minimum_free_gib * GIB:
            print(
                f"refusing to download {needed / GIB:.1f} GiB: {free / GIB:.1f} GiB are free and "
                f"{options.minimum_free_gib:.0f} GiB must remain",
                file=sys.stderr,
            )
            return 1
        print(f"{len(entries)} files to check, {needed / GIB:.2f} GiB to fetch, {free / GIB:.0f} GiB free")
        fetcher = Fetcher(loaded, models_root=models_root)
        outcomes = [fetcher.fetch(entry) for entry in entries]
        pages, page_outcomes = fetch_pages(loaded, pages_dir=pages_dir, record_path=record_path)
        if not any(outcome.state == "failed" for outcome in page_outcomes):
            write_pages_record(record_path, pages)
        return _summary(outcomes + page_outcomes, print)
    except FetchError as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1
    except manifests.ManifestError as error:
        print(str(error), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
