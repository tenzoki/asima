"""The routing table the runtime embeds, generated from the manifest's routing
entries (spec C9; layer plan `261115-1524-…`, step 12).

    python3 -B -m bench.harness.routing --write runtime/routing.json
    python3 -B -m bench.harness.routing --check runtime/routing.json
    python3 -B -m bench.harness.routing --release

`--manifest FILE` names the manifest, `bench/models.toml` by default, which
is also what the Makefile passes: the committed runtime/routing.json is the
table of its routing entries (layer step 13 wrote those of the nine encoders).
The fixture of `bench/harness/tests/routing_fixture.py` serves the tests.

What the file holds
-------------------

The runtime is a static library that loads a model directory and never sees
the manifest, so the routing travels inside it: runtime/src/route.rs embeds
this file and parses it with the runtime's own JSON reader (decision
`261115-1524-what-key-does-the-router-read-…`, option 1). Two keys answer a
load, read in this order (decision `261116-2028-how-does-the-runtime-
recognise-…`, option 1):

    {
      "schema": 1,
      "source": "<the manifest it was generated from>",
      "capabilities": {"<backend>": {"model_types": [...], "kinds": [...], "weights": [...]}},
      "pending": {"<backend>": {"<model_type>": {"kind": "generate", "weights": [...], "lifted_by": "L21"}}},
      "classes": {
        "m2": {
          "machine": "apple-m2-max-64gb",
          "members": {"<SHA-256 of config.json>": {"name", "model_type", "backend", "weights", "apple9_kernels"}},
          "families": {"<model_type>": ["<backend>", ...]}
        },
        "m3": {... measured on apple-m3-max-128gb ...}
      }
    }

`members` holds every routed model of the manifest under the SHA-256 the
manifest records for its config.json, with the class's backend and weights
and, on `m3`, the Apple9 kernels that ship for it (always empty on `m2`).
`families` holds, per `model_type` of the class's members, the preference
order of the family rule for a model outside the set: the backend its members
route to first, then every other backend whose capability list or pending
list names the `model_type`, in the order of `manifest.BACKENDS`.
`capabilities` is `manifest.BACKEND_CAPABILITIES`, the static list
runtime/src/route.rs holds the runtime's predicates to. `pending` is
`manifest.BACKEND_PENDING`, one object per backend (empty where it admits
nothing ahead of its model code): what a routing entry may name although this
build has no model code for it, and the plan step that brings it up
(companion plan `261124-2006-…`, step 39). runtime/src/route.rs holds it
disjoint from the predicates and refuses a load it names as not yet
supported.

What it refuses
---------------

The generator refuses a manifest the check of `bench/harness/manifest.py`
refuses, two members sharing one config.json hash, and, per class, a family
whose members route to different backends, naming the members: the family
rule would have no answer for a model outside the set of that family.
`--check` regenerates the table and refuses a committed file that differs
from it. `--release` holds the manifest to what a release needs (C9.4): every
model of the set carries both class entries, every entry and every Apple9
variant names the session that measured it, and every foreign entry names
the pinned versions, so a version bump of a foreign backend fails the release
until both entries are measured anew on their machines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from bench.harness import manifest

SCHEMA = 1
DEFAULT_MANIFEST = "bench/models.toml"


class RoutingError(ValueError):
    """The manifest's routing entries cannot be expressed as a table, or do
    not meet a release. `problems` holds one entry per finding."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def routed_models(loaded: manifest.Manifest) -> list[Mapping[str, Any]]:
    return [model for model in loaded.models if "routing" in model]


def table(loaded: manifest.Manifest) -> dict[str, Any]:
    """The routing table of a checked manifest (module header). Raises
    `RoutingError` naming every member that shares a hash and every split
    family."""
    found: list[str] = []
    models = routed_models(loaded)
    by_key: dict[str, list[str]] = {}
    for model in models:
        by_key.setdefault(str(manifest.config_sha256(model)), []).append(model["name"])
    for key, names in sorted(by_key.items()):
        if len(names) > 1:
            found.append(f"the members {', '.join(names)} share the config.json hash {key}; the runtime could not tell them apart")

    classes: dict[str, Any] = {}
    for chip_class in manifest.ROUTING_CLASSES:
        members: dict[str, Any] = {}
        routes: dict[str, dict[str, list[str]]] = {}
        for model in models:
            entry = model["routing"][chip_class]
            family = manifest.family_of(model)
            members[str(manifest.config_sha256(model))] = {
                "name": model["name"],
                "model_type": family,
                "backend": entry["backend"],
                "weights": entry["weights"],
                "apple9_kernels": list(entry.get("apple9_kernels", [])),
            }
            routes.setdefault(family, {}).setdefault(entry["backend"], []).append(model["name"])
        families: dict[str, list[str]] = {}
        for family, backends in sorted(routes.items()):
            if len(backends) > 1:
                split = "; ".join(f"{', '.join(names)} to {backend}" for backend, names in sorted(backends.items()))
                found.append(
                    f"chip class {chip_class}: the family {family} is split across backends ({split}); "
                    "the family rule has no answer for a model outside the set"
                )
                continue
            (first,) = backends
            capable = [
                backend
                for backend in manifest.BACKENDS
                if backend != first
                and (
                    family in manifest.BACKEND_CAPABILITIES[backend]["model_types"]
                    or family in manifest.BACKEND_PENDING.get(backend, {})
                )
            ]
            families[family] = [first, *capable]
        classes[chip_class] = {
            "machine": manifest.CLASS_MACHINES[chip_class],
            "members": dict(sorted(members.items())),
            "families": families,
        }
    if found:
        raise RoutingError(found)
    capabilities = {
        backend: {key: list(values) for key, values in manifest.BACKEND_CAPABILITIES[backend].items()}
        for backend in manifest.BACKENDS
    }
    pending = {
        backend: {
            family: {"kind": entry["kind"], "weights": list(entry["weights"]), "lifted_by": entry["lifted_by"]}
            for family, entry in manifest.BACKEND_PENDING.get(backend, {}).items()
        }
        for backend in manifest.BACKENDS
    }
    return {"schema": SCHEMA, "source": loaded.path, "capabilities": capabilities, "pending": pending, "classes": classes}


def render(routing: Mapping[str, Any]) -> str:
    """The file's text: sorted keys, two-space indentation, one final newline,
    so that a table generates one text and the check compares bytes."""
    return json.dumps(routing, indent=2, sort_keys=True, ensure_ascii=True) + "\n"


def release_problems(loaded: manifest.Manifest) -> list[str]:
    """What keeps the manifest from a release (module header). The pinned
    versions are the manifest check's, which `load` has already passed."""
    found: list[str] = []
    for model in loaded.models:
        routing = model.get("routing")
        if routing is None:
            found.append(f'model "{model["name"]}": no routing entry; a release names both class entries of every model of the set')
            continue
        for chip_class in manifest.ROUTING_CLASSES:
            entry = routing[chip_class]
            here = f'model "{model["name"]}": routing.{chip_class}'
            if not entry["session"]:
                found.append(f"{here} names no session; it is measured on {entry['machine']} before a release")
            for kernel, session in sorted(entry.get("variant_sessions", {}).items()):
                if not session:
                    found.append(f"{here}: the Apple9 variant {kernel} names no step-11 session")
    return found


def main(arguments: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.routing",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--manifest", default=DEFAULT_MANIFEST, metavar="FILE", help="the manifest the entries are read from")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write", metavar="FILE", help="write the routing table to FILE")
    mode.add_argument("--check", metavar="FILE", help="refuse a FILE that differs from the table the manifest generates")
    mode.add_argument("--release", action="store_true", help="refuse a manifest whose routing entries a release cannot name")
    options = parser.parse_args(arguments)
    try:
        loaded = manifest.load(options.manifest)
        text = render(table(loaded))
        if options.release:
            found = release_problems(loaded)
            if found:
                raise RoutingError(found)
    except OSError as error:
        print(f"{options.manifest}: {error.strerror}", file=sys.stderr)
        return 1
    except manifest.ManifestError as error:
        print(f"{error.path}: {len(error.problems)} problem(s)", file=sys.stderr)
        for problem in error.problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    except RoutingError as error:
        print(f"{options.manifest}: {len(error.problems)} routing problem(s)", file=sys.stderr)
        for problem in error.problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    members = len(routed_models(loaded))
    if options.write:
        Path(options.write).write_text(text, encoding="utf-8")
        print(f"{options.write}: written from {options.manifest}, {members} members per chip class")
    elif options.check:
        try:
            committed = Path(options.check).read_text(encoding="utf-8")
        except OSError as error:
            print(f"{options.check}: {error.strerror}; make routing writes it", file=sys.stderr)
            return 1
        if committed != text:
            print(f"{options.check}: differs from the table {options.manifest} generates; make routing writes it", file=sys.stderr)
            return 1
        print(f"{options.check}: ok, the table of {options.manifest}, {members} members per chip class")
    else:
        print(f"{options.manifest}: ok for a release, {members} members per chip class")
    return 0


if __name__ == "__main__":
    sys.exit(main())
