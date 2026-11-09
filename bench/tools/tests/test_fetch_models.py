"""The downloader without network: hashes, places, resuming, the verify run
and the source pages, all against files the tests write and a fake server."""

from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from bench.harness import manifest as manifests
from bench.harness.tests.fakes import VALID_MANIFEST
from bench.tools import fetch_models


def blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


class FakeResponse:
    def __init__(self, status: int, data: bytes) -> None:
        self.status = status
        self._buffer = io.BytesIO(data)
        self.headers = {}

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class FakeServer:
    """Serves `files` by URL, honours range requests unless told to ignore
    them, and logs every request's URL and Range header."""

    def __init__(self, files: dict[str, bytes], *, ignore_range: bool = False, gated: set[str] = frozenset()) -> None:
        self.files = files
        self.ignore_range = ignore_range
        self.gated = set(gated)
        self.requests: list[tuple[str, str | None]] = []
        # Cut every answer after this many bytes, so a test can force a resume.
        self.cut_after: int | None = None

    def __call__(self, request: urllib.request.Request, timeout: float):
        url = request.full_url
        range_header = request.get_header("Range")
        self.requests.append((url, range_header))
        if url in self.gated:
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)
        if url not in self.files:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        data = self.files[url]
        if range_header and not self.ignore_range:
            start = int(range_header.removeprefix("bytes=").rstrip("-"))
            if start >= len(data):
                raise urllib.error.HTTPError(url, 416, "Range Not Satisfiable", {}, None)
            data, status = data[start:], 206
        else:
            status = 200
        if self.cut_after is not None:
            data = data[: self.cut_after]
            self.cut_after = None
        return FakeResponse(status, data)


class HashTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.data = b"weights " * 1000
        self.path = self.directory / "model.safetensors"
        self.path.write_bytes(self.data)
        self.model = {"name": "m", "dir": "m", "repository": "owner/m", "revision": "a" * 40}

    def entry(self, **table) -> manifests.FileEntry:
        return manifests.FileEntry(self.model, manifests.ROLE_MODEL, {"path": "model.safetensors", **table})

    def test_both_hash_kinds_pass_on_the_right_bytes(self):
        sha256 = hashlib.sha256(self.data).hexdigest()
        self.assertEqual(fetch_models.verification_problems(self.entry(size=len(self.data), sha256=sha256), self.path), [])
        self.assertEqual(fetch_models.verification_problems(self.entry(size=len(self.data), git_oid=blob_id(self.data)), self.path), [])
        both = self.entry(size=len(self.data), sha256=sha256, git_oid=blob_id(self.data))
        self.assertEqual(fetch_models.verification_problems(both, self.path), [])

    def test_each_kind_fails_on_other_bytes(self):
        wrong_sha = fetch_models.verification_problems(self.entry(size=len(self.data), sha256="0" * 64), self.path)
        self.assertEqual(len(wrong_sha), 1)
        self.assertIn("SHA-256 is", wrong_sha[0])
        wrong_blob = fetch_models.verification_problems(self.entry(size=len(self.data), git_oid="0" * 40), self.path)
        self.assertEqual(len(wrong_blob), 1)
        self.assertIn("git blob id is", wrong_blob[0])
        wrong_size = fetch_models.verification_problems(self.entry(size=1, git_oid=blob_id(self.data)), self.path)
        self.assertEqual(wrong_size, [f"size is {len(self.data)}, the manifest says 1"])
        self.assertEqual(fetch_models.verification_problems(self.entry(size=1, sha256="0" * 64), self.directory / "none"), ["missing"])

    def test_the_git_blob_id_is_the_one_git_computes(self):
        # `git hash-object` of a file holding "hello\n" is this well-known id.
        self.path.write_bytes(b"hello\n")
        self.assertEqual(fetch_models.digests_of(self.path).git_oid, "ce013625030ba8dba906f756967f9e9ca394464a")


class PlaceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        path = self.directory / "models.toml"
        path.write_text(VALID_MANIFEST, encoding="utf-8")
        self.manifest = manifests.load(path)

    def test_the_entries_to_fetch_leave_out_the_files_read_in_place(self):
        labels = [fetch_models.label_of(entry) for entry in fetch_models.fetch_entries(self.manifest, None)]
        self.assertEqual(
            labels,
            [
                "tiny-embedder/model.safetensors",
                "tiny-embedder/tokenizer.json",
                "tiny-embedder/ort/tokenizer.json",
                "tiny-labels/model.safetensors",
                "tiny-labels/tokenizer.json",
                "tiny-1b/model-00001-of-00002.safetensors",
                "tiny-1b/tokenizer.json",
            ],
        )
        in_place = fetch_models.in_place_entries(self.manifest, None)
        self.assertEqual([entry.path for entry in in_place], ["tiny.onnx"])
        self.assertEqual([fetch_models.label_of(entry) for entry in fetch_models.fetch_entries(self.manifest, "tiny:1b")], ["tiny-1b/model-00001-of-00002.safetensors", "tiny-1b/tokenizer.json"])

    def test_a_file_with_its_own_repository_is_fetched_from_there_into_the_models_directory(self):
        tokenizer = manifests.tokenizer_entry(self.manifest.model("tiny-labels"))
        self.assertEqual(
            fetch_models.resolve_url(tokenizer),
            "https://huggingface.co/owner/base-model/resolve/2123456789abcdef0123456789abcdef01234567/tokenizer.json",
        )
        self.assertEqual(self.manifest.location(tokenizer, self.directory), self.directory / "tiny-labels" / "tokenizer.json")

    def test_a_fetched_comparison_file_lies_in_ort(self):
        [entry] = [entry for entry in fetch_models.fetch_entries(self.manifest, None) if entry.role == manifests.ROLE_ORT_TOKENIZER]
        self.assertEqual(self.manifest.location(entry, self.directory), self.directory / "tiny-embedder" / "ort" / "tokenizer.json")
        self.assertEqual(
            fetch_models.resolve_url(entry),
            "https://huggingface.co/owner/other/resolve/89abcdef0123456789abcdef0123456789abcdef/tokenizer.json",
        )

    def test_a_root_that_does_not_exist_is_reported_by_name(self):
        fetcher = fetch_models.Fetcher(self.manifest, models_root=self.directory, log=lambda line: None)
        [entry] = fetch_models.in_place_entries(self.manifest, None)
        outcome = fetcher.verify(entry)
        self.assertEqual(outcome.state, "failed")
        self.assertEqual(outcome.problems, ["the root ax_models (/somewhere/else/models) does not exist on this machine"])


class DownloadTest(unittest.TestCase):
    URL = "https://huggingface.co/owner/m/resolve/" + "a" * 40 + "/model.bin"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.data = bytes(range(256)) * 5000  # 1.28 MB, more than one chunk
        self.target = self.directory / "m" / "model.bin"

    def test_a_cut_connection_is_resumed_with_a_range_request(self):
        server = FakeServer({self.URL: self.data})
        server.cut_after = 300_000
        fetched = fetch_models.download(self.URL, self.target, opener=server, expected_size=len(self.data), pause=lambda seconds: None)
        # The first answer stopped early, so the file was short and the tool asked for the rest.
        self.assertEqual(fetched, len(self.data))
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual([range_header for _, range_header in server.requests], [None, "bytes=300000-"])
        self.assertFalse(self.target.with_name("model.bin.part").exists())

    def test_an_existing_part_is_continued(self):
        part = self.target.with_name("model.bin.part")
        part.parent.mkdir(parents=True)
        part.write_bytes(self.data[:1000])
        server = FakeServer({self.URL: self.data})
        fetched = fetch_models.download(self.URL, self.target, opener=server, expected_size=len(self.data))
        self.assertEqual(fetched, len(self.data) - 1000)
        self.assertEqual(self.target.read_bytes(), self.data)
        self.assertEqual(server.requests, [(self.URL, "bytes=1000-")])

    def test_a_server_that_ignores_the_range_starts_the_file_again(self):
        part = self.target.with_name("model.bin.part")
        part.parent.mkdir(parents=True)
        part.write_bytes(b"stale bytes")
        server = FakeServer({self.URL: self.data}, ignore_range=True)
        fetch_models.download(self.URL, self.target, opener=server, expected_size=len(self.data))
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_a_complete_part_is_taken_as_it_is(self):
        part = self.target.with_name("model.bin.part")
        part.parent.mkdir(parents=True)
        part.write_bytes(self.data)
        server = FakeServer({self.URL: self.data})
        fetched = fetch_models.download(self.URL, self.target, opener=server, expected_size=len(self.data))
        self.assertEqual((fetched, server.requests), (0, []))
        self.assertEqual(self.target.read_bytes(), self.data)

    def test_a_gated_repository_and_a_missing_file_are_named(self):
        server = FakeServer({}, gated={self.URL})
        with self.assertRaises(fetch_models.FetchError) as caught:
            fetch_models.download(self.URL, self.target, opener=server)
        self.assertIn("demands an access token", str(caught.exception))
        with self.assertRaises(fetch_models.FetchError) as caught:
            fetch_models.download(self.URL + ".missing", self.target, opener=FakeServer({}))
        self.assertIn("404", str(caught.exception))


class FetcherTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.models_root = self.directory / "models"
        self.weights = b"w" * 3000
        self.tokenizer = b'{"model": "tiny"}' + b" " * 13
        text = VALID_MANIFEST.replace(
            'sha256 = "1111111111111111111111111111111111111111111111111111111111111111"',
            f'sha256 = "{hashlib.sha256(self.weights).hexdigest()}"',
        ).replace(
            'sha256 = "2222222222222222222222222222222222222222222222222222222222222222"',
            f'sha256 = "{hashlib.sha256(self.tokenizer).hexdigest()}"',
        )
        path = self.directory / "models.toml"
        path.write_text(text, encoding="utf-8")
        self.manifest = manifests.load(path)
        self.model = self.manifest.model("tiny:1b")
        self.entries = fetch_models.fetch_entries(self.manifest, "tiny:1b")
        base = "https://huggingface.co/owner/tiny-1b/resolve/3123456789abcdef0123456789abcdef01234567/"
        self.server = FakeServer({base + "model-00001-of-00002.safetensors": self.weights, base + "tokenizer.json": self.tokenizer})
        self.lines: list[str] = []
        self.fetcher = fetch_models.Fetcher(self.manifest, models_root=self.models_root, opener=self.server, log=self.lines.append, pause=lambda seconds: None)

    def test_a_file_is_fetched_once_and_then_found_present(self):
        first = [self.fetcher.fetch(entry) for entry in self.entries]
        self.assertEqual([outcome.state for outcome in first], ["fetched", "fetched"])
        self.assertEqual([outcome.bytes for outcome in first], [3000, 30])
        self.assertEqual((self.models_root / "tiny-1b" / "tokenizer.json").read_bytes(), self.tokenizer)
        requests_before = len(self.server.requests)
        second = [self.fetcher.fetch(entry) for entry in self.entries]
        self.assertEqual([outcome.state for outcome in second], ["present", "present"])
        self.assertEqual(len(self.server.requests), requests_before, "a present file was downloaded again")
        self.assertEqual([outcome.state for outcome in (self.fetcher.verify(entry) for entry in self.entries)], ["verified", "verified"])

    def test_bytes_that_do_not_match_are_not_kept(self):
        url = [url for url in self.server.files if url.endswith("tokenizer.json")][0]
        self.server.files[url] = b"something else entirely"
        outcome = self.fetcher.fetch(self.entries[1])
        self.assertEqual(outcome.state, "failed")
        self.assertTrue(any("size is 23" in problem for problem in outcome.problems), outcome.problems)
        self.assertFalse((self.models_root / "tiny-1b" / "tokenizer.json").exists())
        self.assertEqual(self.fetcher.verify(self.entries[1]).problems, ["missing"])

    def test_a_present_file_that_does_not_verify_is_fetched_again(self):
        target = self.models_root / "tiny-1b" / "tokenizer.json"
        target.parent.mkdir(parents=True)
        target.write_bytes(b"x" * 30)
        outcome = self.fetcher.fetch(self.entries[1])
        self.assertEqual(outcome.state, "fetched")
        self.assertEqual(target.read_bytes(), self.tokenizer)

    def test_bytes_missing_counts_what_is_not_there_yet(self):
        self.assertEqual(fetch_models.bytes_missing(self.manifest, self.entries, self.models_root), 3030)
        part = self.models_root / "tiny-1b" / "model-00001-of-00002.safetensors.part"
        part.parent.mkdir(parents=True)
        part.write_bytes(b"w" * 1000)
        self.assertEqual(fetch_models.bytes_missing(self.manifest, self.entries, self.models_root), 2030)


class PagesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        path = self.directory / "models.toml"
        path.write_text(VALID_MANIFEST, encoding="utf-8")
        self.manifest = manifests.load(path)
        self.pages_dir = self.directory / "eurlex"
        self.record_path = self.directory / "pages.json"
        self.server = FakeServer(
            {
                "https://example.invalid/EN/TXT/?uri=CELEX:32014L0024": b"<p class='oj-normal'>D1 EN</p>",
                "https://example.invalid/DE/TXT/?uri=CELEX:32014L0024": b"<p class='oj-normal'>D1 DE</p>",
                "https://example.invalid/EN/TXT/?uri=CELEX:32016R0679": b"<p class='oj-normal'>D2 EN</p>",
                "https://example.invalid/DE/TXT/?uri=CELEX:32016R0679": b"<p class='oj-normal'>D2 DE</p>",
            }
        )

    def fetch(self, today: str) -> tuple[list[dict], list[fetch_models.Outcome]]:
        return fetch_models.fetch_pages(
            self.manifest, pages_dir=self.pages_dir, record_path=self.record_path, opener=self.server, log=lambda line: None, today=lambda: today
        )

    def test_pages_are_fetched_once_and_recorded(self):
        pages, outcomes = self.fetch("2026-11-09")
        self.assertEqual([outcome.state for outcome in outcomes], ["fetched"] * 4)
        fetch_models.write_pages_record(self.record_path, pages)
        record = json.loads(self.record_path.read_text(encoding="utf-8"))
        self.assertEqual([(page["key"], page["language"]) for page in record["pages"]], [("D1", "EN"), ("D1", "DE"), ("D2", "EN"), ("D2", "DE")])
        first = record["pages"][0]
        self.assertEqual(
            (first["url"], first["path"], first["size"], first["fetched"]),
            ("https://example.invalid/EN/TXT/?uri=CELEX:32014L0024", str(self.pages_dir / "D1-EN.html"), 30, "2026-11-09"),
        )
        self.assertEqual(first["sha256"], hashlib.sha256(b"<p class='oj-normal'>D1 EN</p>").hexdigest())
        # A second run on another day fetches nothing and keeps the dates.
        requests_before = len(self.server.requests)
        pages_again, outcomes = self.fetch("2026-11-10")
        self.assertEqual([outcome.state for outcome in outcomes], ["present"] * 4)
        self.assertEqual(len(self.server.requests), requests_before)
        self.assertEqual(pages_again, pages)
        # The verify run passes, and a changed page fails it.
        verified = fetch_models.verify_pages(self.manifest, pages_dir=self.pages_dir, record_path=self.record_path)
        self.assertEqual([outcome.state for outcome in verified], ["verified"] * 4)
        (self.pages_dir / "D2-DE.html").write_bytes(b"edited")
        verified = fetch_models.verify_pages(self.manifest, pages_dir=self.pages_dir, record_path=self.record_path)
        self.assertEqual([outcome.state for outcome in verified], ["verified"] * 3 + ["failed"])
        self.assertTrue(any("SHA-256 is" in problem for problem in verified[3].problems))

    def test_verify_without_a_record_names_it(self):
        [outcome] = fetch_models.verify_pages(self.manifest, pages_dir=self.pages_dir, record_path=self.record_path)
        self.assertEqual((outcome.state, outcome.problems), ("failed", ["missing"]))


if __name__ == "__main__":
    unittest.main()
