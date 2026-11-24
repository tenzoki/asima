"""The foreign bundle over a scratch repository: what it holds, a
deterministic tar named by its hash, one record per distinct tar and list, the
refusals before anything is written, and an unpack that places the files at
their paths and touches no other."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import os
import tarfile
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from bench.harness import machine as machines
from bench.tools import foreign_bundle as bundle

IDENTITY = machines.Identity(chip="Apple M2 Max", memory_bytes=64 * machines.GIB)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def write_json(path: Path, value: object) -> None:
    write(path, (json.dumps(value, indent=2) + "\n").encode("utf-8"))


THE_LIST = {
    "deployment_target": "27.0",
    "cpu_targets": ["apple-m1", "apple-m2"],
    "projects": [
        {
            "name": "mlx-c",
            "checkout": "bench/vendor/mlx-c",
            "build_dir": "bench/vendor/mlx-c/build",
            "build_records": "bench/results/mlxc-build",
            "archives": ["libmlxc.a"],
            "components": [{"name": "mlx", "archives": ["libmlx.a"]}, {"name": "fmt", "archives": []}],
        },
        {
            "name": "llama.cpp",
            "checkout": "bench/vendor/llama.cpp",
            "build_dir": "bench/vendor/llama.cpp/install-lib/lib",
            "build_records": "bench/results/llamacpp-build",
            "archives": ["libllama.a"],
            "components": [],
        },
    ],
}


def build_repository(root: Path) -> None:
    """A repository with both build trees and their build records."""
    write_json(root / "runtime/foreign-libraries.json", THE_LIST)
    mlxc = root / "bench/vendor/mlx-c"
    archives = {"libmlxc.a": b"mlxc archive", "libmlx.a": b"mlx archive"}
    for name, data in archives.items():
        write(mlxc / "build" / name, data)
    write(mlxc / "build/mlx.metallib", b"metallib bytes")
    write(mlxc / "build/.build-stamp", b"mlx-c stamp\n")
    write(mlxc / "mlx/c/array.h", b"/* array */\n")
    write(mlxc / "mlx/c/ops.h", b"/* ops */\n")
    write(mlxc / "mlx/c/ops.cpp", b"// not a header\n")
    write(mlxc / "build/CMakeCache.txt", b"not bundled\n")
    write_json(root / "bench/results/mlxc-build/20261116T000000Z.json", {"status": "failed"})
    write_json(
        root / "bench/results/mlxc-build/20261115T000000Z.json",
        {
            "status": "built",
            "date": "2026-11-15T00:00:00Z",
            "archives": [
                {"name": name, "path": f"bench/vendor/mlx-c/build/{name}", "sha256": sha256(data)}
                for name, data in archives.items()
            ],
            "metallib": {"path": "bench/vendor/mlx-c/build/mlx.metallib", "sha256": sha256(b"metallib bytes")},
        },
    )
    llama = root / "bench/vendor/llama.cpp"
    write(llama / "install-lib/lib/libllama.a", b"llama archive")
    write(llama / "install-lib/include/llama.h", b"/* llama */\n")
    write(llama / "install-lib/.build-stamp", b"llama stamp\n")
    write_json(
        root / "bench/results/llamacpp-build/20261117T000000Z.json",
        {
            "status": "built",
            "date": "2026-11-17T00:00:00Z",
            "archives": [{"name": "libllama.a", "path": "bench/vendor/llama.cpp/install-lib/lib/libllama.a", "sha256": sha256(b"llama archive")}],
            "headers": [{"name": "llama.h", "path": "bench/vendor/llama.cpp/install-lib/include/llama.h", "sha256": sha256(b"/* llama */\n")}],
        },
    )


def clock(second: int):
    return lambda: datetime(2026, 11, 17, 8, 0, second, tzinfo=timezone.utc)


def files_under(root: Path) -> dict[str, bytes]:
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


class PackTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        build_repository(self.root)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def pack(self, second: int = 0):
        return bundle.pack(self.root, identify=lambda: IDENTITY, now=clock(second))

    def test_the_bundle_holds_archives_metallib_headers_and_stamps_checked_against_the_records(self):
        tar_path, record_path = self.pack()
        record = json.loads(record_path.read_text(encoding="utf-8"))
        roles = {entry["path"]: entry["role"] for entry in record["files"]}
        self.assertEqual(
            roles,
            {
                "bench/vendor/llama.cpp/install-lib/.build-stamp": "stamp",
                "bench/vendor/llama.cpp/install-lib/include/llama.h": "header",
                "bench/vendor/llama.cpp/install-lib/lib/libllama.a": "archive",
                "bench/vendor/mlx-c/build/.build-stamp": "stamp",
                "bench/vendor/mlx-c/build/libmlx.a": "archive",
                "bench/vendor/mlx-c/build/libmlxc.a": "archive",
                "bench/vendor/mlx-c/build/mlx.metallib": "metallib",
                "bench/vendor/mlx-c/mlx/c/array.h": "header",
                "bench/vendor/mlx-c/mlx/c/ops.h": "header",
            },
        )
        self.assertEqual(record["kind"], "foreign_bundle")
        self.assertEqual(record["machine"]["id"], "apple-m2-max-64gb")
        self.assertEqual(record["session"]["id"], "20261117T080000Z")
        self.assertEqual(record_path.name, "20261117T080000Z.json")
        self.assertEqual(record["bundle"]["files"], 9)
        self.assertEqual(record["bundle"]["sha256"], sha256(tar_path.read_bytes()))
        self.assertEqual(tar_path.name, f"asirl-foreign-{record['bundle']['sha256'][:12]}.tar")
        self.assertEqual(tar_path.parent, self.root / "build")
        self.assertEqual(record["list"]["sha256"], sha256((self.root / "runtime/foreign-libraries.json").read_bytes()))
        # The failed record is newer and skipped; the built one is named.
        self.assertEqual([reference["path"] for reference in record["build_records"]], ["bench/results/mlxc-build/20261115T000000Z.json", "bench/results/llamacpp-build/20261117T000000Z.json"])
        with tarfile.open(tar_path) as archive:
            members = archive.getmembers()
        self.assertEqual([member.name for member in members], sorted(roles))
        self.assertTrue(all(member.isreg() and member.mtime == 0 and member.mode == 0o644 for member in members))

    def test_the_same_files_give_the_same_tar_and_no_second_record(self):
        tar_path, first = self.pack(0)
        data = tar_path.read_bytes()
        again, second = self.pack(1)
        self.assertEqual(again, tar_path)
        self.assertEqual(again.read_bytes(), data)
        self.assertIsNone(second)
        self.assertEqual(len(list((self.root / bundle.RECORDS).glob("*.json"))), 1)
        self.assertFalse(any(path.name.endswith(".partial.tar") or "partial" in path.name for path in (self.root / "build").iterdir()))
        self.assertIsNotNone(first)

    def test_the_same_tar_under_a_changed_list_gives_a_new_record_with_that_list(self):
        tar_path, first = self.pack(0)
        data = tar_path.read_bytes()
        listed = json.loads(json.dumps(THE_LIST))
        listed["note"] = "a change to the list that changes no file of the bundle"
        write_json(self.root / "runtime/foreign-libraries.json", listed)
        again, second = self.pack(1)
        self.assertEqual(again, tar_path)
        self.assertEqual(again.read_bytes(), data)
        self.assertIsNotNone(second)
        self.assertNotEqual(second, first)
        record = json.loads(second.read_text(encoding="utf-8"))
        self.assertEqual(record["bundle"]["name"], tar_path.name)
        self.assertEqual(record["bundle"]["sha256"], sha256(data))
        self.assertEqual(record["list"]["sha256"], sha256((self.root / "runtime/foreign-libraries.json").read_bytes()))
        self.assertEqual(bundle.tree_differences(self.root, record), [])
        # A third pack under the same list and the same files writes nothing.
        _, third = self.pack(2)
        self.assertIsNone(third)
        self.assertEqual(len(list((self.root / bundle.RECORDS).glob("*.json"))), 2)

    def test_a_changed_file_gives_another_tar_and_a_new_record(self):
        self.pack(0)
        write(self.root / "bench/vendor/mlx-c/build/.build-stamp", b"another stamp\n")
        tar_path, record_path = self.pack(1)
        self.assertIsNotNone(record_path)
        self.assertEqual(len(list((self.root / bundle.RECORDS).glob("*.json"))), 2)
        self.assertIn(tar_path.name, record_path.read_text(encoding="utf-8"))

    def test_an_archive_that_differs_from_its_build_record_stops_the_pack(self):
        write(self.root / "bench/vendor/mlx-c/build/libmlx.a", b"rebuilt after the record")
        with self.assertRaisesRegex(bundle.BundleError, "libmlx.a has the SHA-256 .* its build record names"):
            self.pack()
        self.assertFalse((self.root / bundle.RECORDS).exists())

    def test_a_listed_archive_the_record_does_not_name_stops_the_pack(self):
        listed = json.loads(json.dumps(THE_LIST))
        listed["projects"][0]["components"][1]["archives"] = ["libfmt.a"]
        write_json(self.root / "runtime/foreign-libraries.json", listed)
        with self.assertRaisesRegex(bundle.BundleError, "records no archive libfmt.a"):
            self.pack()

    def test_a_tree_without_a_stamp_stops_the_pack(self):
        (self.root / "bench/vendor/llama.cpp/install-lib/.build-stamp").unlink()
        with self.assertRaisesRegex(bundle.BundleError, "no .build-stamp"):
            self.pack()

    def test_the_tree_check_names_each_difference(self):
        _, record_path = self.pack()
        record = json.loads(record_path.read_text(encoding="utf-8"))
        self.assertEqual(bundle.tree_differences(self.root, record), [])
        write(self.root / "bench/vendor/mlx-c/build/libmlxc.a", b"mlxc archiv!")
        (self.root / "bench/vendor/llama.cpp/install-lib/include/llama.h").unlink()
        problems = bundle.tree_differences(self.root, record)
        self.assertEqual(len(problems), 2)
        self.assertTrue(any("llama.h is missing" in problem for problem in problems))
        self.assertTrue(any("libmlxc.a has the SHA-256" in problem for problem in problems))


class UnpackTest(unittest.TestCase):
    """The bundle made in one repository and unpacked into a scratch copy
    that holds the list and the bundle record only."""

    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        base = Path(self.directory.name)
        self.source = base / "source"
        self.target = base / "target"
        build_repository(self.source)
        self.tar_path, record_path = bundle.pack(self.source, identify=lambda: IDENTITY, now=clock(0))
        self.record = json.loads(record_path.read_text(encoding="utf-8"))
        write(self.target / "runtime/foreign-libraries.json", (self.source / "runtime/foreign-libraries.json").read_bytes())
        write(self.target / bundle.RECORDS / record_path.name, record_path.read_bytes())
        write(self.target / "bench/vendor/llama.cpp/README.md", b"a file of the checkout\n")

    def tearDown(self) -> None:
        self.directory.cleanup()

    def unpack(self, tar_path: Path | None = None):
        return bundle.unpack(self.target, tar_path or self.tar_path)

    def test_the_files_land_at_their_paths_and_nothing_else_is_written(self):
        before = files_under(self.target)
        _, counts = self.unpack()
        after = files_under(self.target)
        bundled = {entry["path"] for entry in self.record["files"]}
        self.assertEqual(set(after), set(before) | bundled)
        self.assertEqual({path: after[path] for path in before}, before)
        for path in bundled:
            self.assertEqual(after[path], (self.source / path).read_bytes(), path)
        self.assertEqual(counts, {"placed": 9, "replaced": 0, "unchanged": 0})
        self.assertEqual(bundle.tree_differences(self.target, self.record), [])

    def test_a_second_unpack_touches_nothing(self):
        self.unpack()
        times = {path: path.stat().st_mtime_ns for path in self.target.rglob("*") if path.is_file()}
        _, counts = self.unpack()
        self.assertEqual(counts, {"placed": 0, "replaced": 0, "unchanged": 9})
        self.assertEqual({path: path.stat().st_mtime_ns for path in self.target.rglob("*") if path.is_file()}, times)

    def test_a_file_that_differs_is_replaced(self):
        write(self.target / "bench/vendor/mlx-c/build/libmlx.a", b"built on this machine")
        _, counts = self.unpack()
        self.assertEqual(counts["replaced"], 1)
        self.assertEqual((self.target / "bench/vendor/mlx-c/build/libmlx.a").read_bytes(), b"mlx archive")

    def assert_refused_and_nothing_written(self, pattern: str, tar_path: Path | None = None) -> None:
        before = files_under(self.target)
        with self.assertRaisesRegex(bundle.BundleError, pattern):
            self.unpack(tar_path)
        self.assertEqual(files_under(self.target), before)

    def test_a_tar_that_differs_from_the_newest_record_is_refused(self):
        other = self.tar_path.with_name("other.tar")
        data = bytearray(self.tar_path.read_bytes())
        data[-1] ^= 1
        other.write_bytes(bytes(data))
        self.assert_refused_and_nothing_written("the newest bundle record .* names", other)

    def test_a_tar_made_under_another_list_is_refused(self):
        listed = json.loads(json.dumps(THE_LIST))
        listed["deployment_target"] = "28.0"
        write_json(self.target / "runtime/foreign-libraries.json", listed)
        before = files_under(self.target)
        with self.assertRaisesRegex(bundle.BundleError, "the bundle was made under"):
            self.unpack()
        self.assertEqual(files_under(self.target), before)

    def test_the_old_tar_unpacks_against_the_record_a_list_only_change_writes(self):
        """The route the M3 Max takes after a list-only change: the M2 Max
        packs again, which writes a record under the new list for the same
        tar, and the tar copied earlier unpacks against it."""
        self.unpack()
        listed = json.loads(json.dumps(THE_LIST))
        listed["note"] = "a change to the list that changes no file of the bundle"
        write_json(self.source / "runtime/foreign-libraries.json", listed)
        write_json(self.target / "runtime/foreign-libraries.json", listed)
        with self.assertRaisesRegex(bundle.BundleError, "the bundle was made under"):
            self.unpack()
        old_tar = self.tar_path.read_bytes()
        tar_path, record_path = bundle.pack(self.source, identify=lambda: IDENTITY, now=clock(1))
        self.assertEqual(tar_path.read_bytes(), old_tar)
        self.assertIsNotNone(record_path)
        write(self.target / bundle.RECORDS / record_path.name, record_path.read_bytes())
        newest, counts = self.unpack()
        self.assertEqual(newest.name, record_path.name)
        self.assertEqual(counts, {"placed": 0, "replaced": 0, "unchanged": 9})
        self.assertEqual(bundle.tree_differences(self.target, json.loads(record_path.read_text(encoding="utf-8"))), [])

    def test_no_bundle_record_is_refused(self):
        for path in (self.target / bundle.RECORDS).glob("*.json"):
            path.unlink()
        with self.assertRaisesRegex(bundle.BundleError, "no bundle record"):
            self.unpack()

    def test_a_member_outside_the_record_is_refused(self):
        extra = self.tar_path.with_name("extra.tar")
        with tarfile.open(self.tar_path) as source, tarfile.open(extra, "w", format=tarfile.USTAR_FORMAT) as output:
            for member in source.getmembers():
                output.addfile(member, source.extractfile(member))
            info = tarfile.TarInfo("bench/vendor/mlx-c/build/surprise.a")
            info.size = 3
            output.addfile(info, io.BytesIO(b"abc"))
        with self.assertRaisesRegex(bundle.BundleError, "surprise.a is not a file of the bundle record"):
            bundle.checked_members(extra, self.record)

    def test_a_member_whose_bytes_differ_from_the_record_is_refused(self):
        record = json.loads(json.dumps(self.record))
        record["files"][0]["sha256"] = "0" * 64
        with self.assertRaisesRegex(bundle.BundleError, "has the SHA-256 .* the record 0000"):
            bundle.checked_members(self.tar_path, record)

    def test_a_record_file_the_tar_lacks_is_refused(self):
        record = json.loads(json.dumps(self.record))
        record["files"].append({"path": "bench/vendor/mlx-c/build/libmissing.a", "role": "archive", "project": "mlx-c", "bytes": 1, "sha256": "0" * 64})
        with self.assertRaisesRegex(bundle.BundleError, "lacks 1 file"):
            bundle.checked_members(self.tar_path, record)

    def test_a_destination_outside_the_listed_checkouts_is_refused(self):
        roots = bundle.allowed_roots(self.target)
        for name in ("runtime/foreign-libraries.json", "../outside.a", "/etc/hosts", "bench/vendor/mlx-c"):
            with self.subTest(name=name), self.assertRaises(bundle.BundleError):
                bundle.safe_destination(self.target, name, roots)
        self.assertEqual(
            bundle.safe_destination(self.target, "bench/vendor/mlx-c/build/libmlx.a", roots),
            (self.target / "bench/vendor/mlx-c/build/libmlx.a").resolve(),
        )


class CommandTest(unittest.TestCase):
    def test_pack_and_unpack_through_the_command(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            build_repository(root)
            output = io.StringIO()
            original = bundle.machines.identify
            bundle.machines.identify = lambda: IDENTITY
            try:
                with contextlib.redirect_stdout(output):
                    self.assertEqual(bundle.main(["--root", str(root), "pack"]), 0)
            finally:
                bundle.machines.identify = original
            self.assertIn("9 files", output.getvalue())
            tar_path = next((root / "build").glob("asirl-foreign-*.tar"))
            with contextlib.redirect_stdout(io.StringIO()) as unpacked:
                self.assertEqual(bundle.main(["--root", str(root), "unpack", "--bundle", str(tar_path)]), 0)
            self.assertIn("9 unchanged", unpacked.getvalue())
            with contextlib.redirect_stderr(io.StringIO()) as error:
                self.assertEqual(bundle.main(["--root", str(root), "unpack", "--bundle", os.devnull]), 1)
            self.assertIn("error:", error.getvalue())


if __name__ == "__main__":
    unittest.main()
