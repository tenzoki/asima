"""The harness imports the standard library only. The readers probe may also
import `mlx`, and nothing else may."""

from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

HARNESS = Path(__file__).resolve().parent.parent
PROBE = HARNESS / "probes" / "readers_probe.py"


def imported_top_level_names(path: Path) -> set[str]:
    names = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            # A relative import stays inside the package by construction.
            if node.level == 0 and node.module:
                names.add(node.module.split(".")[0])
    return names


class StandardLibraryOnlyTest(unittest.TestCase):
    def test_every_module_imports_the_standard_library_and_the_harness_only(self):
        files = sorted(HARNESS.rglob("*.py"))
        self.assertIn(PROBE, files)
        self.assertGreater(len(files), 15)
        for path in files:
            allowed = set(sys.stdlib_module_names) | {"bench"}
            if path == PROBE:
                allowed.add("mlx")
            with self.subTest(path=str(path.relative_to(HARNESS))):
                self.assertEqual(imported_top_level_names(path) - allowed, set())

    def test_the_probe_is_the_module_that_imports_mlx(self):
        self.assertIn("mlx", imported_top_level_names(PROBE))


if __name__ == "__main__":
    unittest.main()
