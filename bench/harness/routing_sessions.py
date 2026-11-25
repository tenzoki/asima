"""The routing sessions of the M3 class's encoders: per encoder, asirl's
configurations with model code timed against each other on the M3 Max, and
the one with the lowest median reported as the candidate entry.

    python3 -B -m bench.harness.routing_sessions --part encoders
    python3 -B -m bench.harness.routing_sessions --part encoders --model bge-m3

The design is step 34 of the plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`
(`## Approach`, "The M3 class's routing"); step 35 runs it after the
variant selection, and step 36 writes the M3 class's entries from what it
measured (spec, measurement protocol steps 8, 9 and 11).

What it does, per encoder
-------------------------

1. It refuses to run unless the runner reports the chip class `m3`: the
   sessions measure the M3 class's routing, on its machine.
2. The configurations: one per backend with model code for the model's
   family and kind and per weights the backend offers that family, read
   from the capability list the routing table carries
   (`manifest.BACKEND_CAPABILITIES`, layer plan step 12) through the group
   of `manifest.BACKEND_MODEL_CODE` that names the family, each named `<backend>-<weights>`. The own path's
   configuration runs the set the newest variant-selection record of the
   model on this machine ships (`bench/harness/variant_selection.py`):
   `own-f16`, or `own-f16-a9.<k>.<k>`. An own-capable model without such a
   record stops the command, naming `make variant-selection MODEL=<m>`.
3. The closeness of each configuration, measured through asirl's adapter
   and written as every closeness record is, without a selection record.
4. With two or more passing configurations, one asirl-only session over
   them (`bench/harness/asirl_session.py`), which writes its record under
   `bench/results/asirl-sessions/<model>/`. The candidate entry is the
   configuration with the lowest median among those timed. A configuration
   whose closeness fails does not enter the session.
5. With one passing configuration there is nothing to time it against, and
   no session runs: it is reported as the only candidate, without a median.
   This is the case of a model with model code on one backend alone
   (snowflake-arctic-embed-m-v2.0 on the own path, Qwen3-Embedding-0.6B on
   llama.cpp). With none, no candidate is reported.

It writes no record of its own: the closeness records and the session
record are the measurement, and the lines it prints name them.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from bench.harness import asirl_session, closeness, machine, manifest, protocol, variant_selection
from bench.harness.adapters import asirl as asirl_adapter
from bench.harness.adapters.base import CannotRun, DoesNotTakePart, NeedsConfiguration
from bench.harness.requests import ENCODER_KINDS

PROJECT = asirl_adapter.PROJECT
PARTS = (manifest.PART_ENCODERS,)


class RoutingSessionsError(RuntimeError):
    """The sessions cannot run as asked."""


@dataclass(frozen=True)
class Outcome:
    """What one encoder's routing measurement found."""

    model: str
    configurations: tuple[str, ...]
    verdicts: Mapping[str, str]
    closeness_paths: Mapping[str, Path]
    session_path: Path | None
    medians: Mapping[str, float | None]
    candidate: str | None
    reason: str


def configurations_of(model: Mapping[str, Any], own_set: Sequence[str] | None) -> list[str]:
    """Point 2 of the module header: the configurations with model code for
    the model, the own path with `own_set`. Raises where the own path has
    model code and `own_set` is None."""
    family = manifest.family_of(model)
    names = []
    for backend in manifest.BACKENDS:
        capability = manifest.model_code(backend, family)
        if capability is None or model["kind"] not in capability["kinds"]:
            continue
        for weights in capability["weights"]:
            if backend == asirl_adapter.BACKEND_OWN:
                if own_set is None:
                    raise RoutingSessionsError(
                        f"{model['name']}: the own path has model code for it and no variant-selection record of this machine names "
                        f"the set it ships; run make variant-selection MODEL={model['dir']} first"
                    )
                names.append(asirl_adapter.apple9_configuration(list(own_set)))
            else:
                names.append(asirl_adapter.configuration_name(backend, weights))
    return names


def own_set_of(root: Path, model: Mapping[str, Any], machine_id: str) -> list[str] | None:
    """The set the newest variant-selection record of `model` on
    `machine_id` ships, or None where there is none."""
    newest = variant_selection.newest_for(root, model, machine_id)
    return None if newest is None else list(newest[1]["shipped"])


def run_model(
    *,
    model: Mapping[str, Any],
    models: manifest.Manifest,
    module: Any,
    places: variant_selection.Places,
    now: Callable[[], datetime],
    readers: protocol.Readers | None,
    machine_check: Callable[[], machine.MachineReport],
    identify: Callable[[], machine.Identity],
) -> Outcome:
    """Points 2 to 5 of the module header for one encoder."""
    machine_id = identify().id
    names = configurations_of(model, own_set_of(places.records, model, machine_id))
    verdicts: dict[str, str] = {}
    paths: dict[str, Path] = {}
    for name in names:
        path, record = variant_selection.measure_closeness(
            model=model, models=models, module=module, configuration=name, places=places,
            started=now(), identify=identify, readers=readers, machine_check=machine_check,
        )
        verdicts[name], paths[name] = record["verdict"], path
    passing = [name for name in names if verdicts[name] == closeness.VERDICT_PASS]
    medians: dict[str, float | None] = {name: None for name in names}
    if len(passing) >= 2:
        session_path = asirl_session.run_session(
            model=model, models=models, names=passing, module=module,
            requests_root=places.requests, closeness_root=places.closeness, out=places.sessions,
            started=now(), readers=readers, machine_check=machine_check, identify=identify,
        )
        session = asirl_session.read(session_path)
        timed = {entry["name"]: entry["median_seconds"] for entry in session["configurations"]}
        medians.update(timed)
        ranked = sorted((median, name) for name, median in timed.items() if median is not None)
        if ranked:
            candidate, reason = ranked[0][1], f"the lowest median of session {session['session']['id']}"
        else:
            candidate, reason = None, f"no configuration of session {session['session']['id']} was timed"
        return Outcome(model["name"], tuple(names), verdicts, paths, session_path, medians, candidate, reason)
    if len(passing) == 1:
        reason = "the one configuration with model code and a passing closeness record; there is nothing to time it against"
        return Outcome(model["name"], tuple(names), verdicts, paths, None, medians, passing[0], reason)
    return Outcome(model["name"], tuple(names), verdicts, paths, None, medians, None, "no configuration passes its closeness")


def encoders(models: manifest.Manifest, chosen: str | None) -> list[Mapping[str, Any]]:
    """The encoders of the part, or the one `chosen` names."""
    if chosen is not None:
        model = models.model(chosen)
        if model["kind"] not in ENCODER_KINDS:
            raise RoutingSessionsError(f"{model['name']} is no encoder")
        return [model]
    return [model for model in models.models if model["kind"] in ENCODER_KINDS]


def describe(outcome: Outcome) -> list[str]:
    lines = [f"{outcome.model}: candidate entry {outcome.candidate or 'none'} ({outcome.reason})"]
    for name in outcome.configurations:
        median = outcome.medians.get(name)
        figure = "" if median is None else f"  median {median:.6f} s"
        lines.append(f"  {name}  closeness {outcome.verdicts[name]} ({outcome.closeness_paths[name]}){figure}")
    if outcome.session_path is not None:
        lines.append(f"  session {outcome.session_path}")
    return lines


def main(
    arguments: Sequence[str] | None = None,
    *,
    find_module: Callable[[str, str], Any] = protocol.find_adapter_module,
    readers: protocol.Readers | None = None,
    machine_check: Callable[[], machine.MachineReport] | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    identify: Callable[[], machine.Identity] | None = None,
    chip_class: Callable[[], str] | None = None,
) -> int:
    """The keyword parameters exist for the tests, as in variant_selection."""
    identify = machine.identity_reader(identify, machine_check)
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.routing_sessions",
        description="Time asirl's configurations with model code per encoder on the M3 Max and report the candidate entry.",
    )
    parser.add_argument("--part", required=True, choices=PARTS, help="the part whose models are measured")
    parser.add_argument("--model", help="one model of the part, by its name or its directory name")
    variant_selection.add_place_arguments(parser, variant_selection.RECORDS_ROOT, "the directory of the variant-selection records")
    options = parser.parse_args(arguments)
    root = Path.cwd()
    if machine_check is None:
        machine_check = machine.check
    if chip_class is None:
        chip_class = lambda: asirl_adapter.runner_chip_class(root)  # noqa: E731 - bound to this run's root
    try:
        variant_selection.refuse_below_apple9(chip_class())
        models = manifest.load(options.manifest)
        places = variant_selection.places_of(options)
        for model in encoders(models, options.model):
            outcome = run_model(
                model=model,
                models=models,
                module=find_module(PROJECT, manifest.part_of(model)),
                places=places,
                now=now,
                readers=readers,
                machine_check=machine_check,
                identify=identify,
            )
            print("\n".join(describe(outcome)), flush=True)
    except OSError as error:
        print(f"error: {error.filename}: {error.strerror}", file=sys.stderr)
        return 1
    except (CannotRun, DoesNotTakePart, NeedsConfiguration) as reason:
        print(f"error: {PROJECT} cannot run as asked: {reason}", file=sys.stderr)
        return 1
    except (RoutingSessionsError, *variant_selection.RUN_ERRORS) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
