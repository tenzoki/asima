"""The model manifest `bench/models.toml`: its format, its reader, its check.

    python3 -m bench.harness.manifest --check bench/models.toml

The manifest is hand-authored data and the single statement of which models
the harness knows, where their files come from and how each is to be called.
It is TOML so that the standard library reads it. A key this module does not
name is refused, so a misspelt key cannot pass for an optional one left out.

Format
------

    schema = 1

    [roots]                       # optional: directories outside this tree
    ax_models = "/absolute/path"  # a name and the directory it stands for

    [sources]                     # the source documents of the request sets
    url_pattern = "https://.../{language}/...CELEX:{celex}"   # both placeholders required

    [[sources.documents]]
    key = "D1"                    # unique
    celex = "32014L0024"
    title = "..."
    languages = ["EN", "DE"]      # two upper-case letters each

    [[models]]
    name = "qwen3.5:9b"           # the name in the spec's model set, unique
    dir = "qwen3.5-9b"            # directory name under bench/requests/ and models/, unique
    kind = "generate"             # embed | label_tokens | label_pairs | generate:
                                  # the kind of the model's request set
    repository = "Qwen/Qwen3.5-9B"
    revision = "<40 hexadecimal digits>"       # the pinned commit
    precision = "bf16"            # fp32 | fp16 | bf16, as published
    architecture = "..."          # the architecture family, free text
    token_limit = 32768           # the published limit
    token_cap = 512               # optional: ax-k2-1's lower cap

    # kind = "embed" only; refused on every other kind:
    pooling = "cls"               # mean | cls | last_token
    dimension = 768
    cut_dimensions = [256]        # optional, each below `dimension`
    query_prefix = "query: "      # "" for none
    passage_prefix = ""

    [models.tokenizer]
    family = "unigram"            # wordpiece | unigram | bpe
    file = "tokenizer.json"       # the `path` of one entry of `files`

    [[models.files]]              # the files to fetch, at least one
    path = "model.safetensors"
    size = 1165000000             # bytes
    sha256 = "<64 hexadecimal digits>"   # or git_oid, see below
    repository = "..."            # optional, with `revision`: a file that comes
    revision = "..."              # from another repository than the model's

    [models.ort]                  # optional: the files ONNX Runtime runs
    model_file = { root = "ax_models", path = "x.onnx", size = 1, sha256 = "..." }
    tokenizer_file = { repository = "...", revision = "...", path = "tokenizer.json", sha256 = "..." }

    [models.ollama]               # optional: the tag Ollama runs
    tag = "ministral-3:14b"
    id = "<12 hexadecimal digits>"       # as `ollama list` prints it
    runner = "llamacpp"
    quantisation = "Q4_K_M"
    variant_digest = "sha256:..."        # optional
    model_blob_digest = "sha256:..."     # optional, together with model_blob_size
    model_blob_size = 8236880608

Hashes of the files to fetch. Each entry of `files` carries `sha256`, `git_oid`
or both. `git_oid` is the 40-digit git blob identifier, for a file whose
publisher's file list states no SHA-256.

Where a comparison file lives. `model_file` and `tokenizer_file` of `ort` name
their file in one of two ways: by `root` and `path` for a file that is read in
place under a directory of `[roots]`, or by `repository`, `revision` and `path`
for a file that is fetched. `model_file` needs `size` and `sha256`,
`tokenizer_file` needs `sha256`.

`part_of` derives a model's part from its kind: `generate` is the generation
part, the three other kinds are the encoder part.

Where a file lies on disk is decided here and nowhere else. `file_entries`
enumerates every file a model names, each as a `FileEntry` with its role, and
`location` maps one entry to its path:

    models/<dir>/<path>        a file of `files`, from the model's repository
                               or from its own
    models/<dir>/ort/<path>    a fetched comparison file, in a directory of its
                               own so that its tokenizer.json cannot replace
                               the model's
    <root>/<path>              a comparison file read in place under a
                               directory of `[roots]`

The downloader, the request-set tool and every adapter take their paths from
`location`; `models/` is the `models_root` the caller passes, relative to the
repository root by default.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness.requests import (
    KIND_EMBED,
    KIND_GENERATE,
    KIND_LABEL_PAIRS,
    KIND_LABEL_TOKENS,
)

SCHEMA = 1

PART_ENCODERS = "encoders"
PART_GENERATION = "generation"
PARTS = (PART_ENCODERS, PART_GENERATION)

# The roles a `FileEntry` takes, and the directory of a fetched comparison file.
ROLE_MODEL = "model"
ROLE_ORT_MODEL = "ort.model_file"
ROLE_ORT_TOKENIZER = "ort.tokenizer_file"
ORT_DIRECTORY = "ort"

KINDS = (KIND_EMBED, KIND_LABEL_TOKENS, KIND_LABEL_PAIRS, KIND_GENERATE)
PRECISIONS = ("fp32", "fp16", "bf16")
POOLINGS = ("mean", "cls", "last_token")
TOKENIZER_FAMILIES = ("wordpiece", "unigram", "bpe")

_TOP_KEYS = ("schema", "roots", "sources", "models")
_MODEL_KEYS = (
    "name",
    "dir",
    "kind",
    "repository",
    "revision",
    "precision",
    "architecture",
    "token_limit",
    "token_cap",
    "tokenizer",
    "files",
    "ort",
    "ollama",
)
_EMBED_KEYS = ("pooling", "dimension", "cut_dimensions", "query_prefix", "passage_prefix")

_SHA256 = re.compile(r"[0-9a-f]{64}")
_GIT_HASH = re.compile(r"[0-9a-f]{40}")
_OLLAMA_ID = re.compile(r"[0-9a-f]{12}")
_OLLAMA_DIGEST = re.compile(r"sha256:[0-9a-f]{12,64}")
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*")
_DIRECTORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_LANGUAGE = re.compile(r"[A-Z]{2}")


class ManifestError(ValueError):
    """The manifest cannot be read or breaks the format. `problems` holds one
    entry per finding."""

    def __init__(self, path: str, problems: Sequence[str]) -> None:
        self.path = path
        self.problems = tuple(problems)
        super().__init__(f"{path}: " + "; ".join(self.problems))


@dataclass(frozen=True)
class Manifest:
    """A manifest that passed the check. Entries are the parsed TOML tables."""

    path: str
    data: Mapping[str, Any]

    @property
    def models(self) -> Sequence[Mapping[str, Any]]:
        return self.data["models"]

    @property
    def roots(self) -> Mapping[str, str]:
        return self.data.get("roots", {})

    @property
    def sources(self) -> Mapping[str, Any]:
        return self.data["sources"]

    def model(self, name: str) -> Mapping[str, Any]:
        """Find a model by its name or by its directory name."""
        for model in self.models:
            if name in (model["name"], model["dir"]):
                return model
        raise ManifestError(self.path, [f"no model named {name}"])

    def location(self, entry: FileEntry, models_root: str | Path = "models") -> Path:
        """The one place that decides where a file of the manifest lies."""
        if entry.in_place:
            return Path(self.roots[entry.table["root"]]) / entry.path
        if entry.role == ROLE_MODEL:
            return Path(models_root) / entry.model["dir"] / entry.path
        return Path(models_root) / entry.model["dir"] / ORT_DIRECTORY / entry.path


@dataclass(frozen=True)
class FileEntry:
    """One file a model names: an entry of `files` or one of the two files of
    `ort`. `table` is the parsed TOML table of the entry itself."""

    model: Mapping[str, Any]
    role: str
    table: Mapping[str, Any]

    @property
    def path(self) -> str:
        return self.table["path"]

    @property
    def in_place(self) -> bool:
        """Read where it lies, under a root; never fetched."""
        return "root" in self.table

    @property
    def repository(self) -> str:
        """The repository the file is fetched from: its own, or the model's."""
        return self.table.get("repository", self.model["repository"])

    @property
    def revision(self) -> str:
        return self.table.get("revision", self.model["revision"])

    @property
    def size(self) -> int | None:
        return self.table.get("size")

    @property
    def sha256(self) -> str | None:
        return self.table.get("sha256")

    @property
    def git_oid(self) -> str | None:
        return self.table.get("git_oid")


def file_entries(model: Mapping[str, Any]) -> list[FileEntry]:
    """Every file the model names, `files` first, then the comparison files."""
    entries = [FileEntry(model, ROLE_MODEL, table) for table in model["files"]]
    ort = model.get("ort")
    if ort:
        entries.append(FileEntry(model, ROLE_ORT_MODEL, ort["model_file"]))
        entries.append(FileEntry(model, ROLE_ORT_TOKENIZER, ort["tokenizer_file"]))
    return entries


def tokenizer_entry(model: Mapping[str, Any]) -> FileEntry:
    """The entry of `files` that `tokenizer.file` names."""
    for entry in file_entries(model):
        if entry.role == ROLE_MODEL and entry.path == model["tokenizer"]["file"]:
            return entry
    raise KeyError(f"{model['name']}: tokenizer.file names no entry of files")


def part_of(model: Mapping[str, Any]) -> str:
    return PART_GENERATION if model["kind"] == KIND_GENERATE else PART_ENCODERS


def load(path: str | Path) -> Manifest:
    """Read and check a manifest. Raises `ManifestError` naming every problem."""
    try:
        data = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ManifestError(str(path), [f"not a TOML file: {error}"]) from error
    found = problems(data)
    if found:
        raise ManifestError(str(path), found)
    return Manifest(path=str(path), data=data)


def problems(data: Mapping[str, Any]) -> list[str]:
    """Name everything in which the parsed manifest breaks the format."""
    found: list[str] = []
    _unknown_keys(data, _TOP_KEYS, "the manifest", found)
    if data.get("schema") != SCHEMA or type(data.get("schema")) is not int:
        found.append(f"schema must be {SCHEMA}")

    roots = data.get("roots", {})
    if not isinstance(roots, dict):
        found.append("roots must be a table")
        roots = {}
    for name, directory in roots.items():
        if not isinstance(directory, str) or not directory.startswith("/"):
            found.append(f"roots.{name} must be an absolute path")

    _check_sources(data.get("sources"), found)

    models = data.get("models")
    if not isinstance(models, list) or not models:
        found.append("models must be a non-empty array of tables")
        return found
    for key in ("name", "dir"):
        values = [model.get(key) for model in models if isinstance(model, dict)]
        for value in sorted({value for value in values if isinstance(value, str)}):
            if values.count(value) > 1:
                found.append(f'the {key} "{value}" stands on more than one model')
    for index, model in enumerate(models):
        if not isinstance(model, dict):
            found.append(f"models[{index}] must be a table")
            continue
        name = model.get("name")
        where = f'model "{name}"' if isinstance(name, str) and name else f"models[{index}]"
        _check_model(model, where, roots, found)
    return found


def _check_sources(sources: Any, found: list[str]) -> None:
    if not isinstance(sources, dict):
        found.append("sources must be a table")
        return
    _unknown_keys(sources, ("url_pattern", "documents"), "sources", found)
    pattern = sources.get("url_pattern")
    if not isinstance(pattern, str) or "{language}" not in pattern or "{celex}" not in pattern:
        found.append("sources.url_pattern must be a string with {language} and {celex}")
    else:
        try:
            pattern.format(language="EN", celex="0")
        except (KeyError, IndexError, ValueError):
            found.append("sources.url_pattern has a placeholder other than {language} and {celex}")
    documents = sources.get("documents")
    if not isinstance(documents, list) or not documents:
        found.append("sources.documents must be a non-empty array of tables")
        return
    keys = []
    for index, document in enumerate(documents):
        where = f"sources.documents[{index}]"
        if not isinstance(document, dict):
            found.append(f"{where} must be a table")
            continue
        _unknown_keys(document, ("key", "celex", "title", "languages"), where, found)
        for key in ("key", "celex", "title"):
            _text(document, key, where, found)
        keys.append(document.get("key"))
        languages = document.get("languages")
        if (
            not isinstance(languages, list)
            or not languages
            or not all(isinstance(code, str) and _LANGUAGE.fullmatch(code) for code in languages)
            or len(set(languages)) != len(languages)
        ):
            found.append(f"{where}.languages must be a list of distinct two-letter upper-case codes")
    for key in sorted({key for key in keys if isinstance(key, str)}):
        if keys.count(key) > 1:
            found.append(f'the source key "{key}" stands on more than one document')


def _check_model(model: Mapping[str, Any], where: str, roots: Mapping, found: list[str]) -> None:
    kind = model.get("kind")
    for key in _EMBED_KEYS:
        if key in model and kind != KIND_EMBED:
            found.append(f"{where}: {key} stands on models of kind embed only")
    _unknown_keys(model, _MODEL_KEYS + _EMBED_KEYS, where, found)

    _text(model, "name", where, found)
    _pattern(model, "dir", _DIRECTORY, "a directory name of letters, digits, dot, underscore and hyphen", where, found)
    _choice(model, "kind", KINDS, where, found)
    _pattern(model, "repository", _REPOSITORY, "a repository in the form owner/name", where, found)
    _pattern(model, "revision", _GIT_HASH, "a commit of 40 hexadecimal digits", where, found)
    _choice(model, "precision", PRECISIONS, where, found)
    _text(model, "architecture", where, found)
    _count(model, "token_limit", where, found)
    if "token_cap" in model:
        _count(model, "token_cap", where, found)
        if _is_count(model.get("token_cap")) and _is_count(model.get("token_limit")):
            if model["token_cap"] > model["token_limit"]:
                found.append(f"{where}: token_cap is above token_limit")

    if kind == KIND_EMBED:
        _choice(model, "pooling", POOLINGS, where, found)
        _count(model, "dimension", where, found)
        for key in ("query_prefix", "passage_prefix"):
            if not isinstance(model.get(key), str):
                found.append(f'{where}: {key} must be a string, "" for none')
        if "cut_dimensions" in model:
            cuts = model["cut_dimensions"]
            dimension = model.get("dimension")
            if (
                not isinstance(cuts, list)
                or not cuts
                or not all(_is_count(cut) for cut in cuts)
                or (_is_count(dimension) and not all(cut < dimension for cut in cuts))
            ):
                found.append(f"{where}: cut_dimensions must be a non-empty list of integers below dimension")

    paths = _check_files(model.get("files"), where, found)
    tokenizer = model.get("tokenizer")
    if not isinstance(tokenizer, dict):
        found.append(f"{where}: tokenizer must be a table")
    else:
        _unknown_keys(tokenizer, ("family", "file"), f"{where}: tokenizer", found)
        _choice(tokenizer, "family", TOKENIZER_FAMILIES, f"{where}: tokenizer", found)
        if not isinstance(tokenizer.get("file"), str) or tokenizer["file"] not in paths:
            found.append(f"{where}: tokenizer.file must be the path of one entry of files")

    if "ort" in model:
        _check_ort(model["ort"], where, roots, found)
    if "ollama" in model:
        _check_ollama(model["ollama"], where, found)


def _check_files(files: Any, where: str, found: list[str]) -> list[str]:
    """Check the files to fetch and return their paths."""
    if not isinstance(files, list) or not files:
        found.append(f"{where}: files must be a non-empty array of tables")
        return []
    paths: list[str] = []
    for index, file in enumerate(files):
        here = f"{where}: files[{index}]"
        if not isinstance(file, dict):
            found.append(f"{here} must be a table")
            continue
        _unknown_keys(file, ("path", "size", "sha256", "git_oid", "repository", "revision"), here, found)
        _relative_path(file, here, found)
        _count(file, "size", here, found)
        if "sha256" not in file and "git_oid" not in file:
            found.append(f"{here} needs sha256 or git_oid")
        if "sha256" in file:
            _pattern(file, "sha256", _SHA256, "64 lower-case hexadecimal digits", here, found)
        if "git_oid" in file:
            _pattern(file, "git_oid", _GIT_HASH, "40 lower-case hexadecimal digits", here, found)
        if ("repository" in file) != ("revision" in file):
            found.append(f"{here}: repository and revision stand together or not at all")
        if "repository" in file:
            _pattern(file, "repository", _REPOSITORY, "a repository in the form owner/name", here, found)
        if "revision" in file:
            _pattern(file, "revision", _GIT_HASH, "a commit of 40 hexadecimal digits", here, found)
        if isinstance(file.get("path"), str):
            if file["path"] in paths:
                found.append(f'{here}: the path "{file["path"]}" stands twice')
            paths.append(file["path"])
    return paths


def _check_ort(ort: Any, where: str, roots: Mapping, found: list[str]) -> None:
    if not isinstance(ort, dict):
        found.append(f"{where}: ort must be a table")
        return
    _unknown_keys(ort, ("model_file", "tokenizer_file"), f"{where}: ort", found)
    for key, needs_size in (("model_file", True), ("tokenizer_file", False)):
        here = f"{where}: ort.{key}"
        file = ort.get(key)
        if not isinstance(file, dict):
            found.append(f"{here} must be a table")
            continue
        _unknown_keys(file, ("root", "repository", "revision", "path", "size", "sha256"), here, found)
        in_place = "root" in file
        fetched = "repository" in file or "revision" in file
        if in_place == fetched:
            found.append(f"{here} names its file either by root or by repository and revision")
        elif in_place:
            if not isinstance(file["root"], str) or file["root"] not in roots:
                found.append(f"{here}: root {file['root']!r} is not a name of [roots]")
        else:
            _pattern(file, "repository", _REPOSITORY, "a repository in the form owner/name", here, found)
            _pattern(file, "revision", _GIT_HASH, "a commit of 40 hexadecimal digits", here, found)
        _relative_path(file, here, found)
        _pattern(file, "sha256", _SHA256, "64 lower-case hexadecimal digits", here, found)
        if needs_size or "size" in file:
            _count(file, "size", here, found)


def _check_ollama(ollama: Any, where: str, found: list[str]) -> None:
    here = f"{where}: ollama"
    if not isinstance(ollama, dict):
        found.append(f"{here} must be a table")
        return
    _unknown_keys(
        ollama,
        ("tag", "id", "runner", "quantisation", "variant_digest", "model_blob_digest", "model_blob_size"),
        here,
        found,
    )
    for key in ("tag", "runner", "quantisation"):
        _text(ollama, key, here, found)
    _pattern(ollama, "id", _OLLAMA_ID, "12 hexadecimal digits", here, found)
    for key in ("variant_digest", "model_blob_digest"):
        if key in ollama:
            _pattern(ollama, key, _OLLAMA_DIGEST, "sha256: followed by 12 to 64 hexadecimal digits", here, found)
    if ("model_blob_digest" in ollama) != ("model_blob_size" in ollama):
        found.append(f"{here}: model_blob_digest and model_blob_size stand together or not at all")
    if "model_blob_size" in ollama:
        _count(ollama, "model_blob_size", here, found)


# --- Checks on one key -------------------------------------------------------


def _unknown_keys(table: Mapping, allowed: Sequence[str], where: str, found: list[str]) -> None:
    unknown = [key for key in table if key not in allowed]
    if unknown:
        found.append(f"{where} carries unknown key(s) {', '.join(unknown)}")


def _text(table: Mapping, key: str, where: str, found: list[str]) -> None:
    if not isinstance(table.get(key), str) or not table[key]:
        found.append(f"{where}: {key} must be a non-empty string")


def _pattern(table: Mapping, key: str, pattern: re.Pattern, what: str, where: str, found: list[str]) -> None:
    value = table.get(key)
    if not isinstance(value, str) or not pattern.fullmatch(value):
        found.append(f"{where}: {key} must be {what}")


def _choice(table: Mapping, key: str, choices: Sequence[str], where: str, found: list[str]) -> None:
    value = table.get(key)
    if not isinstance(value, str) or value not in choices:
        found.append(f"{where}: {key} must be one of {', '.join(choices)}")


def _is_count(value: Any) -> bool:
    return type(value) is int and value >= 1


def _count(table: Mapping, key: str, where: str, found: list[str]) -> None:
    if not _is_count(table.get(key)):
        found.append(f"{where}: {key} must be an integer of at least 1")


def _relative_path(table: Mapping, where: str, found: list[str]) -> None:
    path = table.get("path")
    if (
        not isinstance(path, str)
        or not path
        or path.startswith("/")
        or ".." in path.split("/")
    ):
        found.append(f"{where}: path must be a relative path without '..'")


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -m bench.harness.manifest",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--check", required=True, metavar="FILE", help="the manifest to check")
    options = parser.parse_args(arguments)
    try:
        manifest = load(options.check)
    except OSError as error:
        print(f"{options.check}: {error.strerror}", file=sys.stderr)
        return 1
    except ManifestError as error:
        print(f"{error.path}: {len(error.problems)} problem(s)", file=sys.stderr)
        for problem in error.problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    documents = len(manifest.sources["documents"])
    print(f"{options.check}: ok, {len(manifest.models)} models, {documents} source documents")
    return 0


if __name__ == "__main__":
    sys.exit(main())
