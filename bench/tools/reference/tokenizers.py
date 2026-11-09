"""Reference tokenizer records: the ids and the normalised string of every
text of the tokenizer check set, for every model of the manifest.

    bench/.venv/bin/python -B -m bench.tools.reference.tokenizers [--model NAME] [--part PART] [--force]

Every reference tokenizer is built from the `tokenizer.json` the manifest
names, with the `tokenizers` library the publishers' implementations use
(`Tokenizer.from_file`), truncation and padding off. That is the file and the
library the request-set tool counted with, so the ids here are the ids the
request sets were sized by.

Record, `bench/reference/<dir>/tokenizer.json`:

    {
      "schema": 1,
      "model": "all-MiniLM-L6-v2",
      "tokenizer": {"path": "models/all-MiniLM-L6-v2/tokenizer.json", "sha256": "..."},
      "check_set": {"path": "bench/checksets/tokenizer/texts.jsonl", "sha256": "..."},
      "producer": {"library": "tokenizers", "version": "...", "special_tokens": true},
      "texts": [
        {"id": "k-001", "group": "script:Latin", "text": "...",
         "normalized": "...", "ids": [101, ...], "tokens": ["[CLS]", ...]},
        ...
      ]
    }

`ids` are the ids of the text alone as the model receives one text, the
special tokens of the file's post-processor included, so that a check of an
own tokenizer compares what the model sees. `tokens` are the vocabulary
strings of those ids, a readable second column that the ids determine.
`normalized` is the text after the file's normaliser and before
pre-tokenisation; a file without a normaliser gives the text itself. The
record carries the input beside the output so that `tok-check` (plan step 29)
reads this one file and parses no check set.

ministral-3:14b also gets `tekken-agreement.json`: for every text, the ids
of `tokenizer.json` without special tokens beside the ids of the publisher's
own `tekken.json` through `mistral_common` (`Tekkenizer.encode` without
`bos` and `eos`), and whether they agree; the header counts the agreements.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest as manifests
from bench.harness.checksets import TokenizerCheckSet, read_tokenizer_file
from bench.tools import reference
from bench.tools.reference import (
    DEFAULT_CHECKSETS,
    DEFAULT_MANIFEST,
    DEFAULT_MODELS_ROOT,
    DEFAULT_REFERENCE,
    SCHEMA,
    Record,
    ReferenceError,
    sha256_of,
    write_entries_json,
)

RUNNER = "tokenizers"
TOKENIZER_RECORD = "tokenizer.json"
TEKKEN_RECORD = "tekken-agreement.json"
TEKKEN_FILE = "tekken.json"
TOKENIZER_CHECK_SET = "tokenizer/texts.jsonl"


def load_tokenizer(path: Path):
    """The `tokenizers` object of one file, truncation and padding off."""
    from tokenizers import Tokenizer

    try:
        tokenizer = Tokenizer.from_file(str(path))
    except Exception as error:  # the library raises its own exception type
        raise ReferenceError(f"{path}: cannot load the tokenizer: {error}") from error
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def tokenizer_record(model: Mapping[str, Any], tokenizer, tokenizer_path: Path, check_set: TokenizerCheckSet) -> dict:
    from importlib.metadata import version

    texts = []
    for text in check_set.texts:
        encoding = tokenizer.encode(text.text, add_special_tokens=True)
        normalized = tokenizer.normalizer.normalize_str(text.text) if tokenizer.normalizer is not None else text.text
        texts.append(
            {
                "id": text.id,
                "group": text.group,
                "text": text.text,
                "normalized": normalized,
                "ids": list(encoding.ids),
                "tokens": list(encoding.tokens),
            }
        )
    return {
        "schema": SCHEMA,
        "model": model["name"],
        "tokenizer": {"path": str(tokenizer_path), "sha256": sha256_of(tokenizer_path)},
        "check_set": {"path": check_set.source, "sha256": check_set.sha256},
        "producer": {"library": "tokenizers", "version": version("tokenizers"), "special_tokens": True},
        "texts": texts,
    }


def tekken_record(model: Mapping[str, Any], tokenizer, tekken_path: Path, check_set: TokenizerCheckSet) -> dict:
    """The agreement of tokenizer.json and tekken.json on the check set."""
    from importlib.metadata import version

    from mistral_common.tokens.tokenizers.tekken import Tekkenizer

    tekken = Tekkenizer.from_file(str(tekken_path))
    texts = []
    agreements = 0
    for text in check_set.texts:
        json_ids = list(tokenizer.encode(text.text, add_special_tokens=False).ids)
        tekken_ids = list(tekken.encode(text.text, bos=False, eos=False))
        agree = json_ids == tekken_ids
        agreements += agree
        texts.append({"id": text.id, "group": text.group, "tokenizer_json": json_ids, "tekken": tekken_ids, "agree": agree})
    return {
        "schema": SCHEMA,
        "model": model["name"],
        "tekken": {"path": str(tekken_path), "sha256": sha256_of(tekken_path)},
        "check_set": {"path": check_set.source, "sha256": check_set.sha256},
        "producer": {"library": "mistral_common", "version": version("mistral_common"), "special_tokens": False},
        "texts_total": len(texts),
        "texts_agreeing": agreements,
        "texts": texts,
    }


def expected_files(model: Mapping[str, Any]) -> list[str]:
    files = [TOKENIZER_RECORD]
    if has_tekken(model):
        files.append(TEKKEN_RECORD)
    return files


def has_tekken(model: Mapping[str, Any]) -> bool:
    return any(entry["path"] == TEKKEN_FILE for entry in model["files"])


def run_model(manifest, model: Mapping[str, Any], check_set: TokenizerCheckSet, models_root: Path, out_root: Path) -> Record:
    started = time.monotonic()
    directory = out_root / model["dir"]
    tokenizer_path = manifest.location(manifests.tokenizer_entry(model), models_root)
    if not tokenizer_path.is_file():
        raise ReferenceError(f"{model['name']}: {tokenizer_path} is missing; run make fetch-models")
    tokenizer = load_tokenizer(tokenizer_path)
    record = Record(
        model=model["name"],
        runner=RUNNER,
        producer={
            "libraries": reference.library_versions(["tokenizers", "mistral_common"]),
            "tokenizer_file": {"path": str(tokenizer_path), "sha256": sha256_of(tokenizer_path)},
            "family": model["tokenizer"]["family"],
        },
    )
    write_entries_json(directory / TOKENIZER_RECORD, tokenizer_record(model, tokenizer, tokenizer_path, check_set), "texts")
    record.add_file(directory, TOKENIZER_RECORD)
    if has_tekken(model):
        tekken_path = reference.model_directory(manifest, model, models_root) / TEKKEN_FILE
        if not tekken_path.is_file():
            raise ReferenceError(f"{model['name']}: {tekken_path} is missing; run make fetch-models")
        data = tekken_record(model, tokenizer, tekken_path, check_set)
        write_entries_json(directory / TEKKEN_RECORD, data, "texts")
        record.add_file(directory, TEKKEN_RECORD)
        record.notes.append(
            f"tokenizer.json and tekken.json agree on {data['texts_agreeing']} of {data['texts_total']} texts"
        )
    record.timings["total_seconds"] = time.monotonic() - started
    reference.write_record(directory, record)
    return record


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bench/.venv/bin/python -B -m bench.tools.reference.tokenizers",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", help="one model, by name or directory name; default: every model")
    parser.add_argument("--part", choices=manifests.PARTS, help="the models of one part")
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST)
    parser.add_argument("--models-root", default=DEFAULT_MODELS_ROOT)
    parser.add_argument("--checksets", default=DEFAULT_CHECKSETS)
    parser.add_argument("--out", default=DEFAULT_REFERENCE, help="the reference directory")
    parser.add_argument("--force", action="store_true", help="write a complete model's record again")
    options = parser.parse_args(arguments)

    try:
        manifest = reference.load_manifest(options.manifest)
        models = reference.select_models(manifest, options.model, options.part)
        check_set = read_tokenizer_file(Path(options.checksets) / TOKENIZER_CHECK_SET)
    except Exception as error:
        print(f"FAILED  {error}", file=sys.stderr)
        return 1

    failures = 0
    for model in models:
        directory = Path(options.out) / model["dir"]
        if not options.force and reference.is_complete(directory, RUNNER, expected_files(model)):
            print(f"{model['name']}: tokenizer record complete, skipped")
            continue
        try:
            record = run_model(manifest, model, check_set, Path(options.models_root), Path(options.out))
        except ReferenceError as error:
            failures += 1
            print(f"FAILED  {error}", file=sys.stderr)
            continue
        notes = "; ".join(record.notes)
        print(f"{model['name']}: tokenizer record written in {record.timings['total_seconds']:.1f}s" + (f"; {notes}" if notes else ""))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
