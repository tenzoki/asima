"""Reference runners: the publishers' implementations on the weights as
published, recorded under `bench/reference/<model directory>/`.

    bench/.venv/bin/python -B -m bench.tools.reference.tokenizers [--model NAME]
    bench/.venv/bin/python -B -m bench.tools.reference.encoders [--model NAME | --part encoders] [--check]

The runners import torch, transformers, tokenizers and wtpsplit, so they run
with the environment of bench/.venv and lie outside bench/harness/, whose
modules import the standard library only (plan step 10). What they share
stands here: the offline setting, the record directory, the manifest, hashing
and the completeness record `record.json` that every runner writes last.

Offline. Importing this package switches the network off for the Hugging Face
libraries (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`) and points their home at
`bench/vendor/hf-home` inside the tree, which git ignores, before any of them
is imported. A load that needs a file the manifest does not list therefore
fails by name instead of fetching it, and no cache is written outside the
tree.

Records. Every runner writes its files into `bench/reference/<dir>/` and then
`record.json`, which lists the files it wrote with size and SHA-256 beside the
producer's libraries and settings. A model whose `record.json` names every
file of the runner with a matching hash is complete; `make reference` skips
it, so a run that stops can be taken up again model by model.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
HF_HOME = REPOSITORY_ROOT / "bench" / "vendor" / "hf-home"

# Set before any Hugging Face library is imported: the runners import this
# package first, as `python -m bench.tools.reference.<module>` guarantees.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HOME"] = str(HF_HOME)
# No telemetry, no progress bars, no bytecode in the tree.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.dont_write_bytecode = True

DEFAULT_MANIFEST = "bench/models.toml"
DEFAULT_MODELS_ROOT = "models"
DEFAULT_CHECKSETS = "bench/checksets"
DEFAULT_REQUESTS = "bench/requests"
DEFAULT_REFERENCE = "bench/reference"
RECORD_FILE = "record.json"
SCHEMA = 1


class ReferenceError(Exception):
    """The runner cannot proceed for a model. The message names the model and
    the reason; a missing file is named by its path."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_entries_json(path: Path, data: Mapping[str, Any], entries_key: str) -> None:
    """Write a record whose last key holds a list of entries: the header keys
    one per line, then one entry per line, so that a diff shows one text per
    line and `json.load` reads the whole. `entries_key` must be the last key."""
    keys = list(data)
    if keys[-1] != entries_key:
        raise ValueError(f"{entries_key} must be the last key, found {keys[-1]}")
    lines = ["{"]
    for key in keys[:-1]:
        lines.append(f"  {json.dumps(key)}: {json.dumps(data[key], ensure_ascii=False)},")
    lines.append(f"  {json.dumps(entries_key)}: [")
    rendered = [json.dumps(entry, ensure_ascii=False, separators=(", ", ": ")) for entry in data[entries_key]]
    lines.append(",\n".join("    " + entry for entry in rendered))
    lines.append("  ]")
    lines.append("}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def library_versions(names: Sequence[str]) -> dict[str, str]:
    """The installed version of each named package, read from the import
    system without importing the package."""
    from importlib.metadata import PackageNotFoundError, version

    versions = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    versions["python"] = platform.python_version()
    return versions


@dataclass
class Record:
    """The completeness record of one model's reference directory, written
    last by a runner. `files` maps a file name to its size and SHA-256."""

    model: str
    runner: str
    producer: dict[str, Any]
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)
    date: str = field(default_factory=now)

    def add_file(self, directory: Path, name: str) -> None:
        path = directory / name
        self.files[name] = {"size": path.stat().st_size, "sha256": sha256_of(path)}

    def to_object(self) -> dict:
        return {
            "schema": SCHEMA,
            "model": self.model,
            "runner": self.runner,
            "date": self.date,
            "producer": self.producer,
            "files": self.files,
            "timings": {key: round(value, 3) for key, value in self.timings.items()},
            "notes": self.notes,
        }


def record_path(directory: Path, runner: str) -> Path:
    """One record per runner, so that the tokenizer runner and the encoder
    runner can each be complete on their own."""
    return directory / f"{runner}-{RECORD_FILE}"


def write_record(directory: Path, record: Record) -> None:
    write_json(record_path(directory, record.runner), record.to_object())


def is_complete(directory: Path, runner: str, expected_files: Sequence[str]) -> bool:
    """True when the runner's record exists, names every expected file, and
    every named file lies there with the recorded size and hash."""
    path = record_path(directory, runner)
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    files = data.get("files", {})
    if any(name not in files for name in expected_files):
        return False
    for name, entry in files.items():
        file = directory / name
        if not file.is_file() or file.stat().st_size != entry.get("size") or sha256_of(file) != entry.get("sha256"):
            return False
    return True


def load_manifest(path: str | Path = DEFAULT_MANIFEST):
    from bench.harness import manifest as manifests

    return manifests.load(path)


def select_models(manifest, model: str | None, part: str | None) -> list[Mapping[str, Any]]:
    """The models a command line names: one by `--model`, those of a part by
    `--part`, or all."""
    from bench.harness import manifest as manifests

    if model is not None:
        return [manifest.model(model)]
    models = list(manifest.models)
    if part is not None:
        if part not in manifests.PARTS:
            raise ReferenceError(f"part must be one of {', '.join(manifests.PARTS)}")
        models = [entry for entry in models if manifests.part_of(entry) == part]
    return models


def model_directory(manifest, model: Mapping[str, Any], models_root: str | Path = DEFAULT_MODELS_ROOT) -> Path:
    """The directory step 7 filled for the model: where every entry of its
    `files` lies, the ones from another repository included."""
    from bench.harness import manifest as manifests

    return manifest.location(manifests.tokenizer_entry(model), models_root).parent


def check_model_files(manifest, model: Mapping[str, Any], models_root: str | Path = DEFAULT_MODELS_ROOT) -> list[dict]:
    """Confirm that every file of `files` lies where the manifest puts it with
    the manifest's size, and return the list for the record. A missing or
    differently sized file is a `ReferenceError` naming it; the hashes were
    checked by `make verify-models` and are not computed again here."""
    from bench.harness import manifest as manifests

    listed = []
    for entry in manifests.file_entries(model):
        if entry.role != manifests.ROLE_MODEL:
            continue
        path = manifest.location(entry, models_root)
        if not path.is_file():
            raise ReferenceError(f"{model['name']}: {path} is missing; run make fetch-models")
        size = path.stat().st_size
        if entry.size is not None and size != entry.size:
            raise ReferenceError(f"{model['name']}: {path} has {size} bytes, the manifest states {entry.size}")
        listed.append({"path": entry.path, "size": size, "sha256": entry.sha256, "git_oid": entry.git_oid})
    return listed


def directory_listing(directory: Path) -> set[str]:
    """Every file below a directory, relative, for the check that a load wrote
    nothing into the model's directory."""
    return {str(path.relative_to(directory)) for path in directory.rglob("*") if path.is_file()}


def tree_writes_outside(before: set[str], after: set[str]) -> list[str]:
    return sorted(after - before)
