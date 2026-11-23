"""The own-code audit (`runtime/audit_own_code.py`) over fake link lines and a
fake object: it admits only the archives `runtime/foreign-libraries.json`
lists, in their listed directories, and fails on an object of asirl's own
that references a forbidden symbol. The audit lives outside the harness and is
loaded from its path; the cargo builds it runs are not run here."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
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
        mlxc = next(project for project in data["projects"] if project["name"] == "mlx-c")
        self.assertEqual([component["name"] for component in mlxc["components"]], ["mlx", "gguflib", "fmt", "nlohmann-json", "metal-cpp", "pocketfft"])
        llamacpp = next(project for project in data["projects"] if project["name"] == "llama.cpp")
        self.assertEqual([component["name"] for component in llamacpp["components"]], ["llamafile-sgemm", "yarn"])
        self.assertTrue(all(component["commit"] == llamacpp["commit"] for component in llamacpp["components"]))
        self.assertEqual(data["deployment_target"], "27.0")
        self.assertEqual(listed.deployment_target, "27.0")
        self.assertEqual(listed.cpu_targets, ["apple-m1", "apple-m2"])
        self.assertEqual(listed.projects_of["libmlx.a"], "mlx")
        self.assertEqual(listed.projects_of["libgguflib.a"], "gguflib")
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

    def check_components(self, components: list[dict], licences: dict[str, str]) -> list[str]:
        """Loads a list of one project with `components` beside a LICENSES
        directory holding `licences` (file name to text) and returns the
        findings."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "LICENSES").mkdir()
            (root / "LICENSES/p.txt").write_text("Copied from p at commit abc123.\n", encoding="utf-8")
            for name, text in licences.items():
                (root / "LICENSES" / name).write_text(text, encoding="utf-8")
            listing = root / "list.json"
            listing.write_text(json.dumps({
                "projects": [{"name": "p", "commit": "abc123", "licence_file": "LICENSES/p.txt", "build_dir": "b", "archives": ["libp.a"], "components": components}],
                "forbidden_symbols": {},
            }), encoding="utf-8")
            findings: list[str] = []
            audit.load_foreign_list(listing, root, findings)
        return findings

    def test_a_component_fetched_as_an_archive_is_pinned_by_its_sha256(self):
        component = {"name": "h", "archive_sha256": "f00d", "licence_file": "LICENSES/h.txt", "archives": [], "compiled_into": ["libp.a"]}
        self.assertEqual(self.check_components([component], {"h.txt": "Copied from h, archive SHA-256 f00d.\n"}), [])
        findings = self.check_components([component], {"h.txt": "MIT License\n"})
        self.assertEqual(len(findings), 1)
        self.assertIn("does not name the pinned archive SHA-256 f00d", findings[0])

    def test_a_vendored_component_is_pinned_by_its_hosts_commit(self):
        host = {"name": "m", "commit": "beef", "licence_file": "LICENSES/m.txt", "archives": ["libm.a"]}
        vendored = {"name": "v", "commit": "beef", "licence_file": "LICENSES/v.txt", "checkout": "m-src/3rdparty/v.h", "archives": [], "compiled_into": ["libm.a"]}
        licences = {"m.txt": "Copied from m at commit beef.\n", "v.txt": "Copied from v as vendored in m at commit beef.\n"}
        self.assertEqual(self.check_components([host, vendored], licences), [])
        findings = self.check_components([host, vendored], {**licences, "v.txt": "Copied from v at commit cafe.\n"})
        self.assertEqual(len(findings), 1)
        self.assertIn("v: the first line of LICENSES/v.txt does not name the pinned commit beef", findings[0])

    def test_a_component_without_a_pin_is_a_finding(self):
        component = {"name": "h", "licence_file": "LICENSES/h.txt", "archives": [], "compiled_into": ["libp.a"]}
        findings = self.check_components([component], {"h.txt": "MIT License\n"})
        self.assertEqual(len(findings), 1)
        self.assertIn("neither a commit nor an archive_sha256", findings[0])

    def test_a_header_only_component_names_a_listed_archive_it_is_compiled_into(self):
        licences = {"h.txt": "Copied from h at commit beef.\n"}
        unplaced = {"name": "h", "commit": "beef", "licence_file": "LICENSES/h.txt", "archives": []}
        findings = self.check_components([unplaced], licences)
        self.assertEqual(len(findings), 1)
        self.assertIn("neither archives nor compiled_into", findings[0])
        elsewhere = {**unplaced, "compiled_into": ["libq.a"]}
        findings = self.check_components([elsewhere], licences)
        self.assertEqual(len(findings), 1)
        self.assertIn("compiled_into names libq.a", findings[0])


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


class TargetTest(unittest.TestCase):
    """The fourth check over a fake tree of the four kinds of build settings:
    the list's deployment target and an admitted CPU target pass; another
    version in the Makefile, a build-machine target and a target above the
    ceiling fail."""

    CONFIG = '[build]\nrustflags = ["-C", "target-cpu=apple-m1"]\n\n[env]\nMACOSX_DEPLOYMENT_TARGET = "27.0"\n'
    BUILD_RS = 'const CPU_TARGET: &str = "apple-m1";\nfn main() {}\n'
    MAKEFILE = "examples:\n\tclang -mmacosx-version-min=27.0 -c a.c\n"
    GO = "package asirl\n\n/*\n#cgo CFLAGS: -mmacosx-version-min=27.0\n*/\nimport \"C\"\n"

    def findings_for(self, config: str = CONFIG, build_rs: str = BUILD_RS, makefile: str = MAKEFILE, go: str = GO) -> list[str]:
        listed = audit.ForeignList(deployment_target="27.0", cpu_targets=["apple-m1", "apple-m2"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / ".cargo").mkdir()
            (root / "runtime").mkdir()
            (root / "go/asirl").mkdir(parents=True)
            (root / ".cargo/config.toml").write_text(config, encoding="utf-8")
            (root / "runtime/build.rs").write_text(build_rs, encoding="utf-8")
            (root / "Makefile").write_text(makefile, encoding="utf-8")
            (root / "go/asirl/asirl.go").write_text(go, encoding="utf-8")
            findings: list[str] = []
            audit.check_targets(root, listed, findings)
        return findings

    def test_the_lists_targets_pass(self):
        self.assertEqual(self.findings_for(), [])

    def test_a_makefile_line_at_another_version_fails(self):
        findings = self.findings_for(makefile=self.MAKEFILE + "\tclang -mmacosx-version-min=15.0 -c b.c\n")
        self.assertEqual(len(findings), 1)
        self.assertIn("Makefile passes -mmacosx-version-min=15.0", findings[0])

    def test_a_go_line_or_the_cargo_setting_at_another_version_fails(self):
        findings = self.findings_for(go=self.GO.replace("27.0", "26.0"))
        self.assertEqual(len(findings), 1)
        self.assertIn("go/asirl/asirl.go passes -mmacosx-version-min=26.0", findings[0])
        findings = self.findings_for(config=self.CONFIG.replace('"27.0"', '"15.0"'))
        self.assertEqual(len(findings), 1)
        self.assertIn("MACOSX_DEPLOYMENT_TARGET", findings[0])

    def test_a_build_machine_target_fails(self):
        native = "-".join(["target", "cpu=native"])
        findings = self.findings_for(config=self.CONFIG.replace("target-cpu=apple-m1", native))
        self.assertTrue(any("names the build machine" in finding for finding in findings), findings)
        self.assertTrue(any("not among the list's cpu_targets" in finding for finding in findings), findings)
        clang_native = "".join(["-mcpu", "=native"])
        findings = self.findings_for(makefile=self.MAKEFILE + f"\tclang {clang_native} -c b.c\n")
        self.assertEqual(len(findings), 1)
        self.assertIn("Makefile names the build machine", findings[0])

    def test_a_target_above_the_ceiling_fails(self):
        findings = self.findings_for(config=self.CONFIG.replace("apple-m1", "apple-m3"), build_rs=self.BUILD_RS.replace("apple-m1", "apple-m3"))
        self.assertEqual(len(findings), 2)
        self.assertTrue(all("apple-m3, which is not among the list's cpu_targets" in finding for finding in findings), findings)

    def test_the_rust_and_the_clang_target_must_agree(self):
        findings = self.findings_for(build_rs=self.BUILD_RS.replace("apple-m1", "apple-m2"))
        self.assertEqual(len(findings), 1)
        self.assertIn("built for apple-m1 and the Objective-C object for apple-m2", findings[0])


class BuildRecordTest(unittest.TestCase):
    """The fifth check over a fake record directory: the newest `built` record
    of a project must name an admitted CPU target, never the build machine,
    and the list's deployment target."""

    APPLE_M2 = {"target": "apple-m2", "flags": ["-DGGML_NATIVE=OFF", "-DCMAKE_C_FLAGS=-mcpu=apple-m2"], "ggml_native": False, "compile_units": 3, "native": 0}

    def findings_for(self, *records: tuple[str, dict]) -> list[str]:
        """Writes `records` (session id, record) under one project's record
        directory and returns the check's findings."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            records_dir = root / "results" / "p-build"
            records_dir.mkdir(parents=True)
            for session, record in records:
                (records_dir / f"{session}.json").write_text(json.dumps(record), encoding="utf-8")
            listed = audit.ForeignList(deployment_target="27.0", cpu_targets=["apple-m1", "apple-m2"], build_records={"p": records_dir})
            findings: list[str] = []
            audit.check_build_records(root, listed, findings)
        return findings

    def built(self, cpu_target: dict | None) -> dict:
        record = {"status": "built", "deployment_target": "27.0"}
        if cpu_target is not None:
            record["cpu_target"] = cpu_target
        return record

    def test_a_record_naming_apple_m2_passes(self):
        self.assertEqual(self.findings_for(("20261117T100000Z", self.built(self.APPLE_M2))), [])

    def test_the_toolchain_default_as_recorded_by_the_mlx_build_passes(self):
        default = {"commands_read": 135, "admitted": ["apple-m1", "apple-m2"], "target": "apple-m1", "flags": [], "default_of": "Apple clang"}
        self.assertEqual(self.findings_for(("20261117T100000Z", self.built(default))), [])

    def test_a_record_naming_the_build_machine_fails(self):
        native = "".join(["-mcpu", "=native"])
        findings = self.findings_for(("20261117T100000Z", self.built({**self.APPLE_M2, "native": 7})))
        self.assertEqual(len(findings), 1)
        self.assertIn("20261117T100000Z.json names the build machine", findings[0])
        findings = self.findings_for(("20261117T100000Z", self.built({**self.APPLE_M2, "target": "native", "flags": [native]})))
        self.assertEqual(len(findings), 1)
        self.assertIn("names the build machine", findings[0])

    def test_a_record_without_a_cpu_target_fails(self):
        findings = self.findings_for(("20261117T100000Z", self.built(None)))
        self.assertEqual(len(findings), 1)
        self.assertIn("p: the build record results/p-build/20261117T100000Z.json states no cpu_target", findings[0])

    def test_a_record_naming_apple_m3_fails(self):
        findings = self.findings_for(("20261117T100000Z", self.built({**self.APPLE_M2, "target": "apple-m3"})))
        self.assertEqual(len(findings), 1)
        self.assertIn("names the CPU target apple-m3, which is not among the list's cpu_targets", findings[0])

    def test_the_newest_built_record_is_read_and_a_later_failed_one_is_not(self):
        findings = self.findings_for(("20261116T100000Z", self.built(None)), ("20261117T100000Z", self.built(self.APPLE_M2)), ("20261118T100000Z", {"status": "failed", "deployment_target": "27.0"}))
        self.assertEqual(findings, [])
        findings = self.findings_for(("20261116T100000Z", self.built(self.APPLE_M2)), ("20261117T100000Z", self.built(None)))
        self.assertEqual(len(findings), 1)
        self.assertIn("20261117T100000Z.json states no cpu_target", findings[0])

    def test_another_deployment_target_or_no_built_record_fails(self):
        findings = self.findings_for(("20261117T100000Z", {**self.built(self.APPLE_M2), "deployment_target": "26.0"}))
        self.assertEqual(len(findings), 1)
        self.assertIn("names the deployment target 26.0, not the list's 27.0", findings[0])
        findings = self.findings_for(("20261117T100000Z", {"status": "failed"}))
        self.assertEqual(len(findings), 1)
        self.assertIn("no build record with status built", findings[0])
        findings: list[str] = []
        audit.check_build_records(ROOT, audit.ForeignList(deployment_target="27.0", cpu_targets=["apple-m1", "apple-m2"], build_records={"p": None}), findings)
        self.assertEqual(len(findings), 1)
        self.assertIn("names no build_records directory", findings[0])

    def test_the_lists_projects_have_their_record_directories(self):
        listed = audit.load_foreign_list(audit.FOREIGN_LIST, ROOT, [])
        self.assertEqual(listed.build_records, {"mlx-c": (ROOT / "bench/results/mlxc-build").resolve(), "llama.cpp": (ROOT / "bench/results/llamacpp-build").resolve()})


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

    def test_an_object_referencing_a_duplicated_symbol_fails(self):
        listed = audit.load_foreign_list(audit.FOREIGN_LIST, ROOT, [])
        with tempfile.TemporaryDirectory() as directory:
            fake = self.compile(Path(directory), "extern int gguf_get_key(void);\nint read_key(void) { return gguf_get_key(); }\n")
            findings: list[str] = []
            audit.check_forbidden_symbols([str(fake)], listed, findings, {"gguf_get_key"})
        self.assertEqual(len(findings), 1)
        self.assertIn("fake.o references gguf_get_key, which two listed archives define", findings[0])


class SymbolReadingTest(unittest.TestCase):
    """The sixth check's reading of `nm -m -A` lines, without a tool."""

    OUTPUT = (
        "/b/liba.a:a.o: 0000000000000000 (__TEXT,__text) external _key\n"
        "/b/liba.a:a.o: 0000000000000010 (__TEXT,__text) weak private external __ZNSt3__14swapEv\n"
        "/b/liba.a:a.o: 0000000000000020 (__TEXT,__text) weak external automatically hidden __ZN1x1fEv\n"
        "/b/liba.a:a.o: 0000000000000030 (__TEXT,__text) non-external [cold func] _local\n"
        "/b/liba.a:a.o:                  (undefined) external _a_only\n"
        "/b/liba.a:a.o:                  (undefined) weak external _maybe\n"
        "/b/liba.a:a.o: 0000000000000008 (common) (alignment 2^3) external _tentative\n"
        "/b/libb.a:b.o: 0000000000000040 (__DATA,__common) external _zerofill\n"
    )

    def test_definitions_references_and_their_kinds(self):
        table = audit.read_symbols(self.OUTPUT)
        self.assertEqual(table.defined["_key"], {"liba.a(a.o)": "strong"})
        self.assertEqual(table.defined["__ZNSt3__14swapEv"], {"liba.a(a.o)": "weak"})
        self.assertEqual(table.defined["__ZN1x1fEv"], {"liba.a(a.o)": "weak"})
        self.assertEqual(table.defined["_tentative"], {"liba.a(a.o)": "common"})
        self.assertEqual(table.defined["_zerofill"], {"libb.a(b.o)": "strong"})
        self.assertNotIn("_local", table.defined)
        self.assertEqual(table.undefined, {"liba.a(a.o)": {"_a_only", "_maybe"}})

    def test_the_toolchain_pattern_admits_libcxx_and_the_compiler_helper_only(self):
        for symbol in ("__ZNSt3__16vectorIiNS_9allocatorIiEEED1Ev", "__ZNKSt3__14hashIiEclEi", "__ZSt28__throw_bad_array_new_lengthv",
                       "__ZTVNSt3__19basic_iosIcEE", "__ZZNSt3__16vectorIiE12emplace_backIJiEEERiDpOT_ENKUlvE0_clEv", "___clang_call_terminate"):
            self.assertTrue(audit.SHARED_TOOLCHAIN_SYMBOL.match(symbol), symbol)
        for symbol in ("__ZN3mlx4core5arrayD1Ev", "__ZN4ggml1fEv", "_gguf_get_key", "__ZZN3mlx1fEvE1x"):
            self.assertIsNone(audit.SHARED_TOOLCHAIN_SYMBOL.match(symbol), symbol)


@unittest.skipUnless(shutil.which("clang") and shutil.which("ar") and shutil.which("nm"), "needs the system clang, ar and nm")
class DuplicateSymbolTest(unittest.TestCase):
    """The sixth check over two fake projects, A and B, built with the system
    clang and ar: each has an archive defining `key` and a helper only it
    defines, and an archive of a caller of `key`. Nothing here touches a
    listed archive."""

    SOURCES = {
        "liba.a": "int key(void) { return 1; }\nint a_only(void) { return 2; }\n",
        "libb.a": "const char *key(long id) { (void)id; return \"b\"; }\nint b_only(void) { return 3; }\n",
        "libca.a": "extern int key(void);\nextern int a_only(void);\nint call_a(void) { return key() + a_only(); }\n",
        "libcb.a": "extern const char *key(long);\nextern int b_only(void);\nint call_b(void) { return key(0)[0] + b_only(); }\n",
    }
    NAMED = {"key": {"definitions": {"liba.a": "liba.o", "libb.a": "libb.o"},
                     "callers": {"libca.a(libca.o)": "liba.a", "libcb.a(libcb.o)": "libb.a"}}}

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.build = Path(self.directory.name).resolve()

    def tearDown(self):
        self.directory.cleanup()

    def archive(self, name: str, source: str) -> None:
        stem = name.removesuffix(".a")
        (self.build / f"{stem}.c").write_text(source, encoding="utf-8")
        subprocess.run(["clang", "-c", "-O1", str(self.build / f"{stem}.c"), "-o", str(self.build / f"{stem}.o")], check=True)
        (self.build / name).unlink(missing_ok=True)
        subprocess.run(["ar", "rcs", str(self.build / name), str(self.build / f"{stem}.o")], check=True, capture_output=True)

    def findings_for(self, named: dict, sources: dict[str, str] | None = None) -> list[str]:
        sources = {**self.SOURCES, **(sources or {})}
        for name, source in sources.items():
            self.archive(name, source)
        listed = audit.ForeignList(archives=dict.fromkeys(sources, self.build),
                                   top_projects={name: "A" if name in ("liba.a", "libca.a", "libwa.a") else "B" for name in sources},
                                   duplicates=named)
        findings: list[str] = []
        with redirect_stdout(io.StringIO()):
            audit.check_duplicate_symbols(audit.listed_symbols(listed), listed, findings)
        return findings

    def test_an_unnamed_duplicate_fails(self):
        findings = self.findings_for({})
        self.assertEqual(len(findings), 1)
        self.assertIn("key is defined by liba.a(liba.o) (strong), libb.a(libb.o) (strong), so the link order decides", findings[0])
        self.assertIn("does not name it in duplicate_symbols", findings[0])

    def test_a_named_duplicate_whose_callers_are_tied_to_their_own_definition_passes(self):
        self.assertEqual(self.findings_for(self.NAMED), [])

    def test_a_caller_said_to_bind_the_other_projects_definition_fails(self):
        named = {"key": {**self.NAMED["key"], "callers": {"libca.a(libca.o)": "liba.a", "libcb.a(libcb.o)": "liba.a"}}}
        findings = self.findings_for(named)
        self.assertEqual(len(findings), 1)
        self.assertIn("libcb.a(libcb.o) of B is said to bind the definition of A in liba.a", findings[0])

    def test_a_caller_without_a_tie_to_its_definition_fails(self):
        findings = self.findings_for(self.NAMED, {"libcb.a": "extern const char *key(long);\nint call_b(void) { return key(0)[0]; }\n"})
        self.assertEqual(len(findings), 1)
        self.assertIn("libcb.a(libcb.o) references no symbol that libb.a(libb.o) alone defines", findings[0])

    def test_an_unnamed_caller_or_a_wrong_member_fails(self):
        named = {"key": {**self.NAMED["key"], "callers": {"libca.a(libca.o)": "liba.a"}}}
        findings = self.findings_for(named)
        self.assertEqual(len(findings), 1)
        self.assertIn("unnamed callers ['libcb.a(libcb.o)']", findings[0])
        named = {"key": {**self.NAMED["key"], "definitions": {"liba.a": "other.o", "libb.a": "libb.o"}}}
        findings = self.findings_for(named)
        self.assertEqual(len(findings), 1)
        self.assertIn("duplicate_symbols names the definitions", findings[0])

    def test_a_named_symbol_that_is_no_longer_duplicated_fails(self):
        findings = self.findings_for({**self.NAMED, "gone": {"definitions": {}, "callers": {}}})
        self.assertEqual(findings, ["foreign-libraries.json names gone in duplicate_symbols, but no two listed archives define it"])

    def test_a_weak_symbol_shared_across_projects_fails_outside_libcxx(self):
        weak = '__attribute__((weak)) int shared(void) { return 1; }\n__attribute__((weak)) int std_like(void) __asm__("__ZNSt3__13fooEv");\n__attribute__((weak)) int std_like(void) { return 2; }\n'
        findings = self.findings_for(self.NAMED, {"libwa.a": weak, "libwb.a": weak})
        self.assertEqual(len(findings), 1)
        self.assertIn("weak definitions shared across the listed projects", findings[0])
        self.assertIn("_shared (libwa.a(libwa.o), libwb.a(libwb.o))", findings[0])
        self.assertNotIn("__ZNSt3__13fooEv", findings[0])

    def test_the_linker_refuses_a_link_that_loads_both_definitions(self):
        """The premise of the binding the check shows: the system linker fails
        a link in which both strong definitions are loaded, so a link that
        succeeds holds one definition, the one its callers' ties load."""
        for name, source in self.SOURCES.items():
            self.archive(name, source)
        (self.build / "main.c").write_text("int call_a(void);\nint call_b(void);\nint main(void) { return call_a() + call_b(); }\n", encoding="utf-8")
        archives = [str(self.build / name) for name in ("libca.a", "libcb.a", "liba.a", "libb.a")]
        both = subprocess.run(["clang", str(self.build / "main.c"), *archives, "-o", str(self.build / "both")], capture_output=True, text=True)
        self.assertNotEqual(both.returncode, 0)
        self.assertIn("duplicate symbol", both.stderr)
        (self.build / "main.c").write_text("int call_b(void);\nint main(void) { return call_b(); }\n", encoding="utf-8")
        one = subprocess.run(["clang", str(self.build / "main.c"), *archives, "-o", str(self.build / "one"), "-Wl,-map," + str(self.build / "one.map")],
                             capture_output=True, text=True)
        self.assertEqual(one.returncode, 0, one.stderr)
        # liba.a comes first on the line, yet B's caller binds B's definition.
        objects = (self.build / "one.map").read_text(encoding="utf-8")
        self.assertIn("libb.a(libb.o)", objects)
        self.assertNotIn("liba.a(liba.o)", objects)

    def test_the_lists_named_duplicates_hold_over_the_listed_archives(self):
        listed = audit.load_foreign_list(audit.FOREIGN_LIST, ROOT, [])
        self.assertEqual(sorted(listed.duplicates), ["gguf_get_key"])
        if not all((directory / archive).is_file() for archive, directory in listed.archives.items()):
            self.skipTest("the listed archives are not built (make mlxc, make llamacpp)")
        findings: list[str] = []
        with redirect_stdout(io.StringIO()):
            duplicated = audit.check_duplicate_symbols(audit.listed_symbols(listed), listed, findings)
        self.assertEqual(findings, [])
        self.assertEqual(duplicated, {"gguf_get_key"})


if __name__ == "__main__":
    unittest.main()
