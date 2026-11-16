"""The own-code audit (`runtime/audit_own_code.py`) over fake link lines and a
fake object: it admits only the archives `runtime/foreign-libraries.json`
lists, in their listed directories, and fails on an object of asirl's own
that references a forbidden symbol. The audit lives outside the harness and is
loaded from its path; the cargo builds it runs are not run here."""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
AUDIT_PATH = ROOT / "runtime" / "audit_own_code.py"


def load_audit():
    spec = importlib.util.spec_from_file_location("audit_own_code", AUDIT_PATH)
    module = importlib.util.module_from_spec(spec)
    # dataclasses reads the defining module from sys.modules.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit = load_audit()


class ForeignListTest(unittest.TestCase):
    def test_the_list_names_two_projects_their_archives_and_the_forbidden_symbols(self):
        findings: list[str] = []
        listed = audit.load_foreign_list(audit.FOREIGN_LIST, ROOT, findings)
        self.assertEqual(findings, [])
        data = json.loads(audit.FOREIGN_LIST.read_text(encoding="utf-8"))
        self.assertEqual(sorted(project["name"] for project in data["projects"]), ["llama.cpp", "mlx-c"])
        self.assertEqual(listed.projects_of["libmlx.a"], "mlx")
        self.assertEqual(listed.archives["libmlx.a"], (ROOT / "bench/vendor/mlx-c/build").resolve())
        self.assertEqual(listed.archives["libllama.a"], (ROOT / "bench/vendor/llama.cpp/install-lib/lib").resolve())
        self.assertEqual(len(listed.archives), 10)
        self.assertEqual(listed.forbidden, {
            "llama_model_quantize": "C5.11",
            "llama_tokenize": "C4",
            "llama_detokenize": "C4",
            "llama_token_to_piece": "C4",
            "llama_chat_apply_template": "C3, 2c",
        })

    def test_a_licence_without_the_pinned_commit_is_a_finding(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "LICENSES").mkdir()
            (root / "LICENSES/x.txt").write_text("MIT License\n", encoding="utf-8")
            listing = root / "list.json"
            listing.write_text(json.dumps({
                "projects": [{"name": "x", "commit": "abc123", "licence_file": "LICENSES/x.txt", "build_dir": "b", "archives": ["libx.a"]},
                             {"name": "y", "commit": "def456", "licence_file": "LICENSES/y.txt", "build_dir": "c", "archives": ["liby.a"]}],
                "forbidden_symbols": {},
            }), encoding="utf-8")
            findings: list[str] = []
            audit.load_foreign_list(listing, root, findings)
        self.assertEqual(len(findings), 2)
        self.assertIn("does not name the pinned commit abc123", findings[0])
        self.assertIn("LICENSES/y.txt is missing", findings[1])


class LinkLineTest(unittest.TestCase):
    """A fake SDK, a fake target directory and a fake listed build directory,
    so that the classification is read without a build."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        base = Path(self.directory.name).resolve()
        self.sdk = base / "sdk"
        (self.sdk / "System/Library/Frameworks/Metal.framework").mkdir(parents=True)
        (self.sdk / "usr/lib").mkdir(parents=True)
        (self.sdk / "usr/lib/libSystem.tbd").touch()
        self.target = base / "target"
        (self.target / "release/deps").mkdir(parents=True)
        (self.target / "release/deps/libasirl-0.rlib").touch()
        self.listed_dir = base / "vendor/mlx-c/build"
        self.listed_dir.mkdir(parents=True)
        (self.listed_dir / "libmlx.a").touch()
        self.other_dir = base / "elsewhere"
        self.other_dir.mkdir()
        (self.other_dir / "libmlx.a").touch()
        (self.other_dir / "libfoo.a").touch()
        self.listed = audit.ForeignList(archives={"libmlx.a": self.listed_dir}, projects_of={"libmlx.a": "mlx"})

    def tearDown(self):
        self.directory.cleanup()

    def classify(self, *tokens: str, listed_by_name: bool = False) -> dict[str, list[str]]:
        line = ["cc", "-arch", "arm64", str(self.target / "release/deps/libasirl-0.rlib"), "-framework", "Metal", "-lSystem", *tokens]
        return audit.classify_link(line, self.sdk, [self.target], [], self.listed, listed_by_name=listed_by_name)

    def test_own_code_and_the_system_pass(self):
        report = self.classify()
        self.assertEqual(report["foreign"], [])
        self.assertEqual(report["frameworks"], ["Metal"])
        self.assertEqual(report["system_libraries"], ["System"])
        self.assertEqual(audit.own_archives(report["own_objects"]), [str(self.target / "release/deps/libasirl-0.rlib")])

    def test_an_unlisted_archive_fails(self):
        report = self.classify("-L", str(self.other_dir), "-lfoo")
        self.assertEqual(len(report["foreign"]), 2)
        self.assertIn(f"-L{self.other_dir}", report["foreign"])
        self.assertTrue(any("libfoo.a (not in foreign-libraries.json)" in entry for entry in report["foreign"]))
        report = self.classify(str(self.other_dir / "libfoo.a"))
        self.assertEqual(len(report["foreign"]), 1)
        self.assertIn("not in foreign-libraries.json", report["foreign"][0])

    def test_a_listed_archive_in_its_listed_directory_passes(self):
        report = self.classify("-L", str(self.listed_dir), "-lmlx")
        self.assertEqual(report["foreign"], [])
        self.assertEqual(report["listed_archives"], ["libmlx.a"])
        report = self.classify(f"-L{self.listed_dir}", str(self.listed_dir / "libmlx.a"))
        self.assertEqual(report["foreign"], [])
        self.assertEqual(report["listed_archives"], ["libmlx.a"])

    def test_a_listed_archive_at_another_directory_fails(self):
        report = self.classify(str(self.other_dir / "libmlx.a"))
        self.assertEqual(len(report["foreign"]), 1)
        self.assertIn("outside its listed directory", report["foreign"][0])
        # The linker takes the first search directory that holds the archive,
        # so a listed directory later on the line does not admit it.
        report = self.classify("-L", str(self.other_dir), "-L", str(self.listed_dir), "-lmlx")
        self.assertTrue(any("-lmlx resolves to" in entry and "outside its listed directory" in entry for entry in report["foreign"]))

    def test_the_native_static_libs_line_admits_a_listed_archive_by_name_only(self):
        self.assertEqual(self.classify("-lmlx", listed_by_name=True)["foreign"], [])
        self.assertEqual(len(self.classify("-lfoo", listed_by_name=True)["foreign"]), 1)
        self.assertEqual(len(self.classify("-lmlx")["foreign"]), 1)


@unittest.skipUnless(shutil.which("clang") and shutil.which("nm"), "needs the system clang and nm")
class ForbiddenSymbolTest(unittest.TestCase):
    def compile(self, directory: Path, source: str) -> Path:
        (directory / "fake.c").write_text(source, encoding="utf-8")
        subprocess.run(["clang", "-c", str(directory / "fake.c"), "-o", str(directory / "fake.o")], check=True)
        return directory / "fake.o"

    def findings_for(self, source: str) -> list[str]:
        listed = audit.load_foreign_list(audit.FOREIGN_LIST, ROOT, [])
        with tempfile.TemporaryDirectory() as directory:
            fake = self.compile(Path(directory), source)
            findings: list[str] = []
            audit.check_forbidden_symbols([str(fake)], listed, findings)
        return findings

    def test_an_object_referencing_llama_model_quantize_fails(self):
        findings = self.findings_for("extern int llama_model_quantize(const char *, const char *, const void *);\nint convert(void) { return llama_model_quantize(\"a\", \"b\", 0); }\n")
        self.assertEqual(len(findings), 1)
        self.assertIn("fake.o references llama_model_quantize", findings[0])
        self.assertIn("C5.11", findings[0])

    def test_an_object_referencing_an_admitted_symbol_passes(self):
        self.assertEqual(self.findings_for("extern void llama_decode(void);\nvoid run(void) { llama_decode(); }\n"), [])

    def test_the_nm_reading_strips_the_underscore_and_keeps_the_member(self):
        output = "lib.rlib:a.o: _llama_tokenize\nlib.rlib:a.o: _llama_decode\nlib.rlib:b.o: llama_detokenize\n"
        self.assertEqual(audit.forbidden_references(output, {"llama_tokenize": "C4", "llama_detokenize": "C4"}),
                         [("lib.rlib:a.o", "llama_tokenize"), ("lib.rlib:b.o", "llama_detokenize")])


if __name__ == "__main__":
    unittest.main()
