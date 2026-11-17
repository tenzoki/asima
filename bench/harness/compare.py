"""The command behind `make compare` and `make compare-check`: asirl beside the
four comparison projects under the full protocol, and the check of what it
wrote.

    python3 -B -m bench.harness.compare --model all-MiniLM-L6-v2
    python3 -B -m bench.harness.compare --part encoders
    python3 -B -m bench.harness.compare --model all-MiniLM-L6-v2 --dry
    python3 -B -m bench.harness.compare --check --part encoders
    python3 -B -m bench.harness.compare --check --part encoders --machine apple-m3-max-128gb

The design is plan step 32, "The `compare` rule" and "The `compare-check`
rule", and the plan's `### Configurations, closeness and screening`, "asirl as
a project of the harness". This module runs no session of its own: it calls
the command of `configurations.py` and the protocol runner of `protocol.py`
in order, and the check is the module of step 18, `baseline_check.py`, over
the comparison directory. What the two commands do stands in their headers.

What `--model` and `--part` run
-------------------------------

Per chosen model, in this order:

1. `python3 -B -m bench.harness.configurations --project asirl --model <dir>`:
   asirl's closeness on the frozen check set and its selection record, so
   that both belong to the build that is timed next. A run that fails stops
   the command before any session.
2. One session through the protocol runner over `PROJECTS`, asirl first and
   then the comparison projects in the runner's order, each in the
   configuration its newest selection record names, written to the
   comparison directory.

A dry run (`--dry`) skips the first step: a dry session times nothing, so
there is no timed build for a closeness record to belong to, and the records
of `bench/results/closeness/` and `bench/results/selection/` stay those of
real runs. The session then runs in the runner's dry mode and writes its
records marked dry.

Where the records go
--------------------

The directory follows from the arguments and is not chosen by the caller, so
that the directories the plan names hold what it says they hold:

- `--model <m>`: `bench/results/interim/`, the interim comparison of one model.
- `--part <part>`: `bench/results/compare-<part>/`, the comparison of a part,
  which `make compare-check PART=<part>` reads and steps 44 and 56 record.
- `--dry`, with either: `bench/results/dry/`, the baseline's convention, so
  that the two directories above hold the records of full sessions only.

What `--check` checks
---------------------

`--check --part <part>` calls `baseline_check.main` over
`bench/results/compare-<part>/` with every project of `PROJECTS` and with
asirl as the project whose deciding record has to be timed. The check is the
one `make baseline-check` makes, and for asirl it holds, per model of the
part: the newest result record in the configuration asirl's newest selection
record names is timed, with ten counted runs; the newest closeness record of
that model and configuration exists, was measured through asirl itself with
the same build and model files as the result record, carries the hash
`bench/checksets/FROZEN.sha256` holds for the model's check set and has the
verdict pass; and the flag that the verdict does not decide participation is
unset. The clauses are `baseline_check.py`'s, under its `--must-be-timed`.

The check runs per machine (plan
`261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md`, step
30; `baseline_check.py`, "Per machine"): each machine with records under the
part's directory is checked against its own selection and closeness records
and printed as its own block, and `--machine <id>` restricts the check to one
machine.
"""

from __future__ import annotations

import argparse
import sys
from typing import Callable, Sequence

from bench.harness import baseline_check, configurations, manifest, protocol

ASIRL = "asirl"

# The projects of a comparison session, in the order of their first round.
PROJECTS = (ASIRL, *protocol.COMPARISON_PROJECTS)

INTERIM_ROOT = "bench/results/interim"
COMPARE_ROOT = "bench/results/compare-{part}"
DRY_ROOT = "bench/results/dry"

Command = Callable[[Sequence[str]], int]


def output_directory(*, part: str | None, dry: bool) -> str:
    """Where a run's records go (module header, "Where the records go")."""
    if dry:
        return DRY_ROOT
    if part is not None:
        return COMPARE_ROOT.format(part=part)
    return INTERIM_ROOT


def configurations_arguments(manifest_path: str, model_dir: str) -> list[str]:
    """The arguments of asirl's closeness and selection run for one model."""
    return ["--manifest", manifest_path, "--project", ASIRL, "--model", model_dir]


def protocol_arguments(manifest_path: str, model_dir: str, out: str, dry: bool) -> list[str]:
    """The arguments of one model's comparison session."""
    arguments = ["--manifest", manifest_path, "--out", out, "--model", model_dir]
    for project in PROJECTS:
        arguments.extend(["--project", project])
    if dry:
        arguments.append("--dry")
    return arguments


def check_arguments(manifest_path: str, part: str, machine: str | None = None) -> list[str]:
    """The arguments of the check over a part's comparison directory, on
    every machine with records there or on `machine` alone."""
    arguments = ["--manifest", manifest_path, "--results", output_directory(part=part, dry=False), "--part", part]
    for project in PROJECTS:
        arguments.extend(["--project", project])
    arguments.extend(["--must-be-timed", ASIRL])
    if machine is not None:
        arguments.extend(["--machine", machine])
    return arguments


def main(
    arguments: Sequence[str] | None = None,
    *,
    configurations_main: Command = configurations.main,
    protocol_main: Command = protocol.main,
    baseline_check_main: Command = baseline_check.main,
) -> int:
    """The keyword parameters exist for the tests, which hand in recorders in
    place of the three commands."""
    parser = argparse.ArgumentParser(
        prog="python3 -B -m bench.harness.compare",
        description="Run asirl and the comparison projects under the full protocol, one session per model, "
        "after asirl's closeness and selection run; or check a part's comparison records.",
    )
    parser.add_argument("--manifest", default="bench/models.toml", help="the model manifest")
    chosen = parser.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--model", help="one model, by its name or its directory name; records go to the interim directory")
    chosen.add_argument("--part", choices=manifest.PARTS, help="every model of one part; records go to the part's comparison directory")
    parser.add_argument("--dry", action="store_true", help="skip asirl's closeness run and take a dry session into the dry directory")
    parser.add_argument("--check", action="store_true", help="check the comparison records of --part instead of running")
    parser.add_argument("--machine", metavar="ID", help="with --check: check this machine alone, by its id")
    options = parser.parse_args(arguments)

    if options.machine is not None and not options.check:
        parser.error("--machine takes --check")
    if options.check:
        if options.part is None:
            parser.error("--check takes --part")
        if options.dry:
            parser.error("--check takes no --dry")
        return baseline_check_main(check_arguments(options.manifest, options.part, options.machine))

    try:
        models = manifest.load(options.manifest)
        if options.model:
            chosen_models = [models.model(options.model)]
        else:
            chosen_models = [model for model in models.models if manifest.part_of(model) == options.part]
    except OSError as error:
        print(f"error: {error.filename}: {error.strerror}", file=sys.stderr)
        return 1
    except manifest.ManifestError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1

    out = output_directory(part=options.part, dry=options.dry)
    for model in chosen_models:
        if options.dry:
            print(f"{model['name']}: dry run, asirl's closeness and selection are not measured")
        else:
            print(f"{model['name']}: closeness and selection of {ASIRL}")
            code = configurations_main(configurations_arguments(options.manifest, model["dir"]))
            if code != 0:
                print(f"error: the closeness and selection run of {ASIRL} for {model['name']} exited {code}", file=sys.stderr)
                return code
        print(f"{model['name']}: {'dry ' if options.dry else ''}session over {', '.join(PROJECTS)} into {out}")
        code = protocol_main(protocol_arguments(options.manifest, model["dir"], out, options.dry))
        if code != 0:
            print(f"error: the session of {model['name']} exited {code}", file=sys.stderr)
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
