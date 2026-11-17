"""The setup check over a scratch repository and stand-in commands: a
machine set up as the M2 Max passes; each check fails on its own fault and
the others still run; the tree's groups; the strict form for a session of
record; and the record check."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence
from unittest import mock

from bench.harness import machine as machines
from bench.harness import setup_check
from bench.harness.adapters import ort
from bench.harness.setup_check import Completed

STARTED = datetime(2026, 11, 17, 9, 0, 0, tzinfo=timezone.utc)
HEAD = "a" * 40
OTHER = "b" * 40
LLAMACPP_COMMIT = "cd959bae99ff4bed22bef2604f45241c09bbb8c8"
ORT_LIBRARY_BYTES = b"onnxruntime"
M2_MAX = {"id": "apple-m2-max-64gb", "chip": "Apple M2 Max", "memory_bytes": 64 * machines.GIB, "chip_class": "m2"}
LOCK = """# a lock file
mlx==0.32.4 \\
    --hash=sha256:00
mlx-embeddings==0.1.0 \\
    --hash=sha256:00
    # via something
mlx-lm==0.32.2 \\
    --hash=sha256:00
Jinja2==3.1.6 \\
    --hash=sha256:00
"""
INSTALLED = {"mlx": "0.32.4", "mlx_embeddings": "0.1.0", "mlx-lm": "0.32.2", "jinja2": "3.1.6"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write(path: Path, data: bytes | str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data.encode("utf-8") if isinstance(data, str) else data)
    return path


def write_json(path: Path, value: object) -> None:
    write(path, json.dumps(value, indent=2) + "\n")


def build_repository(root: Path) -> None:
    write(root / "rust-toolchain.toml", '[toolchain]\nchannel = "1.97.1"\n')
    the_list = {
        "deployment_target": "27.0",
        "projects": [
            {"name": "mlx-c", "commit": "c" * 40, "checkout": "bench/vendor/mlx-c", "build_records": "bench/results/mlxc-build"},
            {"name": "llama.cpp", "commit": LLAMACPP_COMMIT, "checkout": "bench/vendor/llama.cpp", "build_records": "bench/results/llamacpp-build"},
        ],
    }
    write_json(root / "runtime/foreign-libraries.json", the_list)
    for directory in ("mlxc-build", "llamacpp-build"):
        write_json(root / "bench/results" / directory / "20261116T000000Z.json", {"status": "built", "toolchain": {"sdk": "27.2"}})
    write(root / "bench/harness/requirements.lock", LOCK)
    write(root / "bench/.venv/bin/python", "")
    write(root / "bench/requests/notes/frozen.txt", "frozen\n")
    write(root / "bench/requests/FROZEN.sha256", f"{sha256(b'frozen' + bytes([10]))}  notes/frozen.txt\n")
    write(root / "bench/vendor/llama.cpp/install/.commit", LLAMACPP_COMMIT + "\n")
    write(root / "build/llamacpp/llamacpp-runner", "")
    write(root / ort.LIBRARY, ORT_LIBRARY_BYTES)
    write(root / ort.RUNNER, "")
    archive = write(root / "bench/vendor/mlx-c/build/libmlx.a", b"mlx archive")
    write_json(
        root / "bench/results/foreign-bundle/20261117T080000Z.json",
        {
            "kind": "foreign_bundle",
            "bundle": {"name": "asirl-foreign-0123456789ab.tar", "sha256": "0123456789ab" + "0" * 52, "files": 1},
            "list": {"path": "runtime/foreign-libraries.json", "sha256": sha256((root / "runtime/foreign-libraries.json").read_bytes())},
            "files": [{"path": "bench/vendor/mlx-c/build/libmlx.a", "role": "archive", "project": "mlx-c", "bytes": archive.stat().st_size, "sha256": sha256(b"mlx archive")}],
        },
    )


class Commands:
    """Stand-in commands: each answers by its first words."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.status = ""
        self.installed = dict(INSTALLED)
        self.models = Completed(0, "fetching nothing\n10 in-place, 102 verified\n", "")
        self.ollama = Completed(0, "", "Warning: could not connect to a running Ollama instance\nWarning: client version is 0.40.0\n")
        self.resolved = {HEAD: HEAD, OTHER: OTHER, "a" * 12: HEAD}
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, arguments: Sequence[str]) -> Completed:
        arguments = tuple(arguments)
        self.calls.append(arguments)
        if arguments == ("git", "rev-parse", "HEAD"):
            return Completed(0, HEAD + "\n", "")
        if arguments[:3] == ("git", "rev-parse", "--verify"):
            name = arguments[3].removesuffix("^{commit}")
            if name in self.resolved:
                return Completed(0, self.resolved[name] + "\n", "")
            return Completed(128, "", "fatal: Needed a single revision\n")
        if arguments[:2] == ("git", "status"):
            return Completed(0, self.status, "")
        if arguments == ("rustc", "--version"):
            return Completed(0, "rustc 1.97.1 (8bab26f4f 2026-07-14)\n", "")
        if arguments == ("xcrun", "--show-sdk-version"):
            return Completed(0, "27.2\n", "")
        if arguments[0].endswith("bench/.venv/bin/python"):
            return Completed(0, json.dumps(self.installed), "")
        if arguments[1:] == ("-B", "-m", "bench.tools.fetch_models", "--verify"):
            return self.models
        if arguments == ("ollama", "--version"):
            return self.ollama
        raise AssertionError(f"an unexpected command: {arguments}")


class SetupCheckTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        build_repository(self.root)
        self.commands = Commands(self.root)
        self.chip_class = "m2"
        self.machine = dict(M2_MAX)
        self.free = 41 * machines.GIB
        patch = mock.patch.object(ort, "LIBRARY_SHA256", sha256(ORT_LIBRARY_BYTES))
        patch.start()
        self.addCleanup(patch.stop)

    def tearDown(self) -> None:
        self.directory.cleanup()

    def environment(self) -> setup_check.Environment:
        return setup_check.Environment(
            root=self.root,
            run=self.commands,
            machine_record=lambda: dict(self.machine),
            runtime_chip_class=lambda: self.chip_class,
            free_bytes=lambda path: self.free,
            os_version=lambda: "27.2",
            python="python3",
        )

    def run_checks(self, commit: str | None = None) -> dict:
        return setup_check.run_checks(self.environment(), commit, STARTED)

    def check(self, record: dict, name: str) -> dict:
        return next(check for check in record["checks"] if check["name"] == name)

    def failing(self, record: dict) -> list[str]:
        return [check["name"] for check in record["checks"] if check["status"] != "pass"]

    def test_a_machine_set_up_as_the_m2_max_passes(self):
        record = self.run_checks()
        self.assertEqual(self.failing(record), [], [check["finding"] for check in record["checks"]])
        self.assertEqual(record["verdict"], "pass")
        self.assertEqual(record["machine"]["id"], "apple-m2-max-64gb")
        self.assertEqual(record["chip_class"], "m2")
        self.assertEqual(record["commit"], HEAD)
        self.assertEqual(record["bundle"]["name"], "asirl-foreign-0123456789ab.tar")
        self.assertEqual(record["session"]["id"], "20261117T090000Z")
        self.assertEqual([check["name"] for check in record["checks"]], list(setup_check.CHECK_NAMES))
        self.assertEqual(setup_check.record_problems(record), [])

    def test_the_record_is_written_once(self):
        record = self.run_checks()
        path = setup_check.write_record(self.root, record)
        self.assertEqual(path, self.root / "bench/results/setup-check/20261117T090000Z.json")
        with self.assertRaises(FileExistsError):
            setup_check.write_record(self.root, record)
        count, problems = setup_check.check_records(path.parent)
        self.assertEqual((count, problems), (1, []))

    # --- git ---

    def test_tool_state_and_new_records_are_not_judged(self):
        self.commands.status = "\0".join([
            " M fusion-workbench/orchestrator-events.jsonl",
            "?? .claude/settings.local.json",
            "?? fusion-workbench/.session-marker",
            "?? bench/results/setup-check/20261117T080000Z.json",
            "A  bench/results/foreign-bundle/20261117T080000Z.json",
        ]) + "\0"
        record = self.run_checks(commit=HEAD)
        git = self.check(record, "git")
        self.assertEqual(git["status"], "pass", git["finding"])
        self.assertEqual(git["details"]["tool_state"], 3)
        self.assertEqual(len(git["details"]["new_records"]), 2)
        self.assertEqual(git["details"]["uncommitted"], [])

    def test_uncommitted_paths_are_listed_with_their_hash_and_admitted_without_a_commit(self):
        write(self.root / "bench/harness/new_tool.py", "pass\n")
        self.commands.status = " M Makefile\0?? bench/harness/new_tool.py\0 D bench/old.py\0"
        git = self.check(self.run_checks(), "git")
        self.assertEqual(git["status"], "pass")
        self.assertIn("listed and admitted", git["finding"])
        self.assertEqual(
            git["details"]["uncommitted"],
            [
                {"status": " M", "path": "Makefile", "sha256": None},
                {"status": "??", "path": "bench/harness/new_tool.py", "sha256": sha256(b"pass\n")},
                {"status": " D", "path": "bench/old.py", "sha256": None},
            ],
        )

    def test_a_session_of_record_refuses_uncommitted_paths_and_another_head(self):
        self.commands.status = " M Makefile\0"
        git = self.check(self.run_checks(commit=HEAD), "git")
        self.assertEqual(git["status"], "fail")
        self.assertIn("1 uncommitted path(s), the first Makefile", git["finding"])
        self.commands.status = ""
        record = self.run_checks(commit=OTHER)
        git = self.check(record, "git")
        self.assertEqual(git["status"], "fail")
        self.assertIn(f"the session requires {OTHER}", git["finding"])
        self.assertEqual(record["required_commit"], OTHER)
        self.assertEqual(record["verdict"], "fail")

    def test_a_short_commit_is_resolved(self):
        record = self.run_checks(commit="a" * 12)
        self.assertEqual(self.check(record, "git")["status"], "pass")
        self.assertEqual(record["required_commit"], HEAD)

    def test_a_commit_git_cannot_resolve_fails_the_check(self):
        git = self.check(self.run_checks(commit="nonsense"), "git")
        self.assertEqual(git["status"], "fail")
        self.assertIn("could not be checked", git["finding"])

    def test_a_rewritten_record_fails_in_either_form(self):
        self.commands.status = " M bench/results/closeness/x/20261110T000000Z-asirl-default.json\0"
        git = self.check(self.run_checks(), "git")
        self.assertEqual(git["status"], "fail")
        self.assertIn("committed record(s) changed or removed", git["finding"])

    def test_a_rename_names_its_new_path(self):
        self.assertEqual(setup_check.parse_porcelain("R  new.py\0old.py\0?? x\0"), [("R ", "new.py"), ("??", "x")])

    # --- the other checks ---

    def test_another_rust_version_fails(self):
        write(self.root / "rust-toolchain.toml", '[toolchain]\nchannel = "1.98.0"\n')
        self.assertEqual(self.failing(self.run_checks()), ["rust"])

    def test_another_sdk_or_an_older_macos_fails(self):
        write_json(self.root / "bench/results/llamacpp-build/20261117T000000Z.json", {"status": "built", "toolchain": {"sdk": "27.1"}})
        xcode = self.check(self.run_checks(), "xcode")
        self.assertEqual(xcode["status"], "fail")
        self.assertIn("the build record of llama.cpp names 27.1", xcode["finding"])
        environment = self.environment()
        environment.os_version = lambda: "26.4"
        write_json(self.root / "bench/results/llamacpp-build/20261117T000000Z.json", {"status": "built", "toolchain": {"sdk": "27.2"}})
        self.assertIn("below the deployment target", setup_check.check_xcode(environment).finding)

    def test_the_venv_fails_on_a_missing_an_extra_and_another_version(self):
        self.commands.installed = {"mlx": "0.32.3", "mlx-embeddings": "0.1.0", "mlx-lm": "0.32.2", "numpy": "2.0.0"}
        record = self.run_checks()
        venv = self.check(record, "venv")
        self.assertEqual(venv["status"], "fail")
        self.assertEqual(venv["details"]["missing"], ["jinja2"])
        self.assertEqual(venv["details"]["not_locked"], ["numpy"])
        self.assertEqual(venv["details"]["other_version"], ["mlx 0.32.3 (locked 0.32.4)"])
        # MLX at another version is also the comparison project's fault.
        self.assertEqual(self.failing(record), ["venv", "comparison_projects"])

    def test_a_model_that_fails_verification_fails_the_models_check(self):
        self.commands.models = Completed(1, "", "FAILED  models/x/model.safetensors: size\n")
        models = self.check(self.run_checks(), "models")
        self.assertEqual(models["status"], "fail")
        self.assertIn("FAILED  models/x/model.safetensors", models["finding"])

    def test_a_frozen_file_changed_after_the_freeze_fails(self):
        write(self.root / "bench/requests/notes/frozen.txt", "edited\n")
        self.assertEqual(self.failing(self.run_checks()), ["frozen"])

    def test_the_comparison_projects_fail_each_on_its_own_fault(self):
        write(self.root / "bench/vendor/llama.cpp/install/.commit", "0" * 40 + "\n")
        write(self.root / ort.LIBRARY, b"another library")
        self.commands.ollama = Completed(0, "ollama version is 0.41.0\n", "")
        projects = self.check(self.run_checks(), "comparison_projects")
        self.assertEqual(projects["status"], "fail")
        for fragment in ("comparison install names 0000", "onnxruntime_arm64.dylib has the SHA-256", "ollama --version names 0.41.0"):
            self.assertIn(fragment, projects["finding"])

    def test_a_foreign_file_that_differs_from_the_bundle_fails(self):
        write(self.root / "bench/vendor/mlx-c/build/libmlx.a", b"mlx archivE")
        foreign = self.check(self.run_checks(), "foreign_archives")
        self.assertEqual(foreign["status"], "fail")
        self.assertIn("libmlx.a has the SHA-256", foreign["finding"])

    def test_no_bundle_record_fails_and_names_the_target(self):
        for path in (self.root / "bench/results/foreign-bundle").glob("*.json"):
            path.unlink()
        record = self.run_checks()
        self.assertIn("make foreign-bundle", self.check(record, "foreign_archives")["finding"])
        self.assertIsNone(record["bundle"])

    def test_a_chip_class_other_than_the_machines_fails(self):
        self.chip_class = "m3"
        record = self.run_checks()
        self.assertEqual(self.failing(record), ["chip_class"])
        self.assertEqual(record["chip_class"], "m3")
        self.assertEqual(setup_check.record_problems(record), [])

    def test_a_mac_that_is_no_measurement_machine_fails_the_chip_class(self):
        self.machine = {**M2_MAX, "id": "apple-m4-pro-48gb", "chip_class": None}
        chip = self.check(self.run_checks(), "chip_class")
        self.assertEqual(chip["status"], "fail")
        self.assertIn("not a measurement machine", chip["finding"])

    def test_a_check_that_cannot_run_fails_and_the_others_still_run(self):
        def no_runtime() -> str:
            raise RuntimeError("build/asirl-go/asirl-runner is missing")

        environment = self.environment()
        environment.runtime_chip_class = no_runtime
        record = setup_check.run_checks(environment, None, STARTED)
        chip = self.check(record, "chip_class")
        self.assertIn("could not be checked: build/asirl-go/asirl-runner is missing", chip["finding"])
        self.assertIsNone(record["chip_class"])
        self.assertEqual(self.failing(record), ["chip_class"])
        self.assertEqual(len(record["checks"]), len(setup_check.CHECK_NAMES))

    def test_too_little_free_disk_fails(self):
        self.free = 29 * machines.GIB
        self.assertEqual(self.failing(self.run_checks()), ["disk"])

    # --- the record check ---

    def test_the_record_check_finds_a_verdict_the_checks_do_not_give(self):
        record = self.run_checks()
        record["checks"][3]["status"] = "fail"
        self.assertIn("the checks give fail", " ".join(setup_check.record_problems(record)))
        record = self.run_checks()
        record["checks"].pop()
        self.assertIn("once each in this order", " ".join(setup_check.record_problems(record)))
        record = self.run_checks()
        record["chip_class"] = "m3"
        self.assertIn("is not the class of apple-m2-max-64gb", " ".join(setup_check.record_problems(record)))

    def test_the_record_check_command(self):
        directory = self.root / "bench/results/setup-check"
        setup_check.write_record(self.root, self.run_checks())
        with contextlib.redirect_stdout(io.StringIO()) as output:
            self.assertEqual(setup_check.main(["--check", str(directory)]), 0)
        self.assertIn("ok, 1 setup-check record", output.getvalue())
        write_json(directory / "20261117T100000Z.json", {"kind": "setup_check"})
        with contextlib.redirect_stderr(io.StringIO()) as error:
            self.assertEqual(setup_check.main(["--check", str(directory)]), 1)
        self.assertIn("FAILED", error.getvalue())


if __name__ == "__main__":
    unittest.main()
