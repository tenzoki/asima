"""A manifest with routing entries, the stand-in for bench/models.toml until
layer step 13 writes the entries of the nine encoders (layer plan
`261115-1524-…`, step 12).

    python3 -B -m bench.harness.tests.routing_fixture --write build/routing/fixture-manifest.toml

`make routing` and `make routing-check` write it and generate
runtime/routing.json from it; `test_routing.py` reads the same text. Its
models are invented and its config.json hashes are not the hash of any file,
so no load of a real model is recognised as one of them. It covers what the
generator has to express: every backend, a family served by two backends, a
`model_type` that differs from `architecture` (`xlm-token`), a model whose two
class entries name different backends, an m3 entry with Apple9 kernels, and
a generative model with no routing entry. The foreign versions are read from
runtime/foreign-libraries.json, so the fixture names the pins in force.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from bench.harness import manifest

# The config.json hash of each routed model of the fixture, by name.
CONFIG_SHA256 = {
    "tiny-bert": "a1" * 32,
    "tiny-xlmr": "a2" * 32,
    "tiny-sat": "a3" * 32,
    "tiny-gte": "a4" * 32,
    "tiny-qwen3": "a5" * 32,
}

_HEAD = """\
schema = 1

[sources]
url_pattern = "https://example.invalid/{language}/TXT/?uri=CELEX:{celex}"

[[sources.documents]]
key = "D1"
celex = "32014L0024"
title = "Directive 2014/24/EU on public procurement"
languages = ["EN", "DE"]
"""

_EMBEDDER_KEYS = """\
pooling = "mean"
dimension = 384
query_prefix = ""
passage_prefix = ""
"""


def _model(name: str, kind: str, architecture: str, extra: str, routing: str, revision_digit: str) -> str:
    files = f"""
[models.tokenizer]
family = "wordpiece"
file = "tokenizer.json"

[[models.files]]
path = "model.safetensors"
size = 1000
sha256 = "{"b" + revision_digit}{"0" * 62}"

[[models.files]]
path = "tokenizer.json"
size = 10
git_oid = "{"c" * 40}"
"""
    if name in CONFIG_SHA256:
        files += f"""
[[models.files]]
path = "config.json"
size = 600
git_oid = "{"d" * 40}"
sha256 = "{CONFIG_SHA256[name]}"
"""
    return f"""
[[models]]
name = "{name}"
dir = "{name}"
kind = "{kind}"
repository = "owner/{name}"
revision = "{revision_digit * 40}"
precision = "fp32"
architecture = "{architecture}"
token_limit = 512
{extra}{files}{routing}"""


def _entry(chip_class: str, backend: str, pins: manifest.Pins, session: str = "20261113T211715Z", apple9: str = "") -> str:
    text = f"""
[models.routing.{chip_class}]
backend = "{backend}"
weights = "f16"
machine = "{manifest.CLASS_MACHINES[chip_class]}"
session = "{session}"
{apple9}"""
    project = manifest.FOREIGN_PROJECTS.get(backend)
    if project is not None:
        version, commit = pins[project]
        text += f"""
[models.routing.{chip_class}.versions]
project = "{project}"
version = "{version}"
commit = "{commit}"
"""
    return text


def manifest_text(pins: manifest.Pins | None = None) -> str:
    """The fixture manifest, with the foreign versions of `pins` (by default
    those of runtime/foreign-libraries.json)."""
    pins = manifest.read_pins() if pins is None else pins
    apple9 = 'apple9_kernels = ["linear"]\nvariant_sessions = { linear = "20261120T101500Z" }\n'
    models = [
        _model(
            "tiny-bert", "embed", "bert", _EMBEDDER_KEYS,
            _entry("m2", "own", pins) + _entry("m3", "own", pins, apple9=apple9), "1",
        ),
        _model(
            "tiny-xlmr", "embed", "xlm-roberta", _EMBEDDER_KEYS,
            _entry("m2", "mlx", pins) + _entry("m3", "own", pins, session=""), "2",
        ),
        _model(
            "tiny-sat", "label_tokens", "xlm-roberta", 'model_type = "xlm-token"\n',
            _entry("m2", "mlx", pins) + _entry("m3", "mlx", pins, session=""), "3",
        ),
        _model(
            "tiny-gte", "embed", "gte", _EMBEDDER_KEYS,
            _entry("m2", "own", pins) + _entry("m3", "own", pins, session=""), "4",
        ),
        _model(
            "tiny-qwen3", "embed", "qwen3", _EMBEDDER_KEYS,
            _entry("m2", "llamacpp", pins) + _entry("m3", "llamacpp", pins, session=""), "5",
        ),
        _model("tiny-1b", "generate", "qwen3_5", "", "", "6"),
    ]
    return _HEAD + "".join(models)


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python3 -B -m bench.harness.tests.routing_fixture", description=__doc__)
    parser.add_argument("--write", required=True, metavar="FILE", help="where the fixture manifest is written")
    options = parser.parse_args(arguments)
    path = Path(options.write)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest_text(), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
