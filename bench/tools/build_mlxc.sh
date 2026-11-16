#!/bin/sh
# mlx-c with MLX for the shipped runtime (layer plan step 5,
# 261115-1524-plan-asirl-three-backend-layer-v1.md): clone mlx-c at the pinned
# commit into bench/vendor/mlx-c, let its CMake build fetch MLX and MLX's own
# dependencies, build the static libraries in release for the deployment
# target of runtime/foreign-libraries.json, and write one build record under
# bench/results/mlxc-build/. Nothing is installed outside the tree. The
# experiment's Metal JIT build (experiment plan step 1) is not repeated: it
# was built for its sizes, the spec did not take it, and its record
# (20261114T140400Z.json) stands.
#
#   bench/tools/build_mlxc.sh            every step
#   bench/tools/build_mlxc.sh clone      one step: clone | check | build | record
#
# Pins. Every pin is read from runtime/foreign-libraries.json and from nowhere
# else: mlx-c's tag and commit, the build directory, the deployment target,
# and for each component of mlx-c (MLX and what MLX's CMake fetches beside it:
# gguflib, fmt, nlohmann json, metal-cpp, and pocketfft, which MLX vendors in
# its own tree) its commit, or for a component fetched as a release archive,
# which carries no commit, the archive's SHA-256; a vendored component names
# its file, which must exist in a tree at the pinned commit. The script refuses a checkout at another commit and, after
# configure, a fetched component at another commit or with another archive.
# The harness's wheel stays the version reference: `check` reads
# MLX_VERSION_MAJOR/MINOR/PATCH from the wheel's version.h under bench/.venv
# and refuses when they are not the pinned MLX version, and refuses when
# mlx-c's CMakeLists.txt names another GIT_TAG for MLX.
#
# Tools: cmake (CMAKE, default /opt/homebrew/bin/cmake), Apple clang
# (/usr/bin/clang, pinned on the configure line), git, and the Metal compiler
# of Xcode (`xcrun -sdk macosx metal`), which MLX's kernels/CMakeLists.txt
# runs for every kernel it pre-compiles; `check` refuses when it is missing
# and names the command that installs it.
#
# The configure line. mlx-c includes MLX with FetchContent_MakeAvailable, so a
# cache variable passed here is read by MLX's CMake as it stands.
# CMAKE_OSX_DEPLOYMENT_TARGET is the list's deployment target: MLX passes it
# to clang and, as -mmacosx-version-min, to the Metal compiler and the
# metallib link. MLX_METAL_PATH is not passed, so the build carries no path
# this script chose. MLX's CMake then defaults it to its kernels build
# directory and compiles that default into libmlx.a as METAL_PATH, the last
# place MLX's default lookup tries; the record names that path and whether a
# file lies there, read from libmlx.a's strings. The metallib is copied from
# there to the build directory, the one place the runtime and its tests name
# it from. CMAKE_ARCHIVE_OUTPUT_DIRECTORY puts every static archive into the
# build directory, which is the one directory the runtime's link line names.
#
# The stamp. A built tree carries `.build-stamp`, which names the commits, the
# deployment target and that no metallib path was passed. A tree whose stamp
# differs (the experiment's tree among them, built with MLX_METAL_PATH and for
# the host's macOS) was configured otherwise: CMake's cache would keep its
# old variables, so the tree is removed and built anew.
#
# The record (bench/results/mlxc-build/<session>.json, the session id in the
# harness's form YYYYMMDDTHHMMSSZ): status `built`, the tags and commits, every
# fetched component with its pin and the value found, every directory under
# build/_deps/, the deployment target, the configure options, the Metal
# version and whether MLX built its NAX kernels (it builds them only for a
# deployment target of 26.2 or later), the metallib's size, SHA-256 and the
# compiled-in default path, every archive under the build tree with its byte
# size, SHA-256 and, from `otool -l`, the minos of every member (LC_BUILD_VERSION,
# or the version of LC_VERSION_MIN_MACOSX), whether libmlx.a has undefined
# symbols naming jaccl, the toolchain and the wall seconds of the build. The
# script refuses to write a `built` record when any member of any archive
# carries a minos other than the deployment target. A configure or build
# that fails, and a minos that is not the target, write a record with status
# `failed`, the stage and the end of the log instead, and the script exits 1:
# the step's stop clause, which goes to the user and is never answered by
# another target. Every record is machine output and is committed as
# written. A run that built nothing writes no record.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LIST="$ROOT/runtime/foreign-libraries.json"
REPOSITORY=https://github.com/ml-explore/mlx-c

# Read the pins of mlx-c, MLX and the deployment target from the list.
eval "$(LIST="$LIST" python3 -B -I - <<'EOF'
import json, os, shlex
data = json.load(open(os.environ["LIST"], encoding="utf-8"))
mlxc = next(project for project in data["projects"] if project["name"] == "mlx-c")
mlx = next(component for component in mlxc["components"] if component["name"] == "mlx")
for key, value in {"TAG": mlxc["tag"], "COMMIT": mlxc["commit"], "CHECKOUT_REL": mlxc["checkout"], "BUILD_REL": mlxc["build_dir"], "RESULTS_REL": mlxc["build_records"], "MLX_TAG": mlx["tag"], "MLX_COMMIT": mlx["commit"], "DEPLOYMENT_TARGET": data["deployment_target"]}.items():
    print(f"{key}={shlex.quote(value)}")
EOF
)"
CHECKOUT="$ROOT/$CHECKOUT_REL"
BUILD="$ROOT/$BUILD_REL"
RESULTS="$ROOT/$RESULTS_REL"
LOG="$CHECKOUT/build.log"
VERSION_HEADER="$ROOT/bench/.venv/lib/python3.11/site-packages/mlx/include/mlx/version.h"
CMAKE=${CMAKE:-/opt/homebrew/bin/cmake}
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}
STAMP="mlx-c $COMMIT mlx $MLX_COMMIT target $DEPLOYMENT_TARGET metal-path none"

step=${1:-all}

RELEASE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DCMAKE_OSX_DEPLOYMENT_TARGET=$DEPLOYMENT_TARGET -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=$BUILD"

# Set by build when it built something this run; record reads them.
BUILD_SECONDS=null
BUILT=0

clone() {
    if [ ! -d "$CHECKOUT/.git" ]; then
        echo "cloning $REPOSITORY into $CHECKOUT"
        git clone --quiet "$REPOSITORY" "$CHECKOUT"
    fi
    if ! git -C "$CHECKOUT" cat-file -e "$COMMIT^{commit}" 2>/dev/null; then
        git -C "$CHECKOUT" fetch --quiet origin
    fi
    if [ "$(git -C "$CHECKOUT" rev-parse HEAD)" != "$COMMIT" ]; then
        git -C "$CHECKOUT" checkout --quiet "$COMMIT"
    fi
    head=$(git -C "$CHECKOUT" rev-parse HEAD)
    resolved=$(git -C "$CHECKOUT" rev-parse "$TAG^{commit}" 2>/dev/null || echo "unresolved")
    echo "mlx-c at $head; the tag $TAG resolves to $resolved"
    if [ "$head" != "$COMMIT" ] || [ "$resolved" != "$COMMIT" ]; then
        echo "mlx-c is not at the pinned commit $COMMIT of $LIST" >&2
        exit 1
    fi
}

check() {
    if [ ! -f "$VERSION_HEADER" ]; then
        echo "$VERSION_HEADER is missing; run make venv first" >&2
        exit 1
    fi
    wheel=$(awk '/^#define MLX_VERSION_(MAJOR|MINOR|PATCH) /{ v = v (v == "" ? "" : ".") $3 } END { print v }' "$VERSION_HEADER")
    if [ "$wheel" != "${MLX_TAG#v}" ]; then
        echo "the harness's wheel is MLX $wheel, not ${MLX_TAG#v}; the built library and the measured runner would differ" >&2
        exit 1
    fi
    named=$(sed -n 's/^[[:space:]]*GIT_TAG[[:space:]]*\(v[0-9][0-9.]*\)).*$/\1/p' "$CHECKOUT/CMakeLists.txt")
    if [ "$named" != "$MLX_TAG" ]; then
        echo "mlx-c's CMakeLists.txt fetches MLX at '$named', not $MLX_TAG" >&2
        exit 1
    fi
    echo "version reference: the wheel is MLX $wheel and mlx-c fetches MLX at $named"
    if [ ! -x "$CMAKE" ]; then
        echo "$CMAKE is missing; set CMAKE=<path to cmake>" >&2
        exit 1
    fi
    if ! xcrun -sdk macosx metal --version >/dev/null 2>&1; then
        echo "the Metal compiler is missing: 'xcrun -sdk macosx metal' cannot run, and MLX pre-compiles its kernels with it (mlx/backend/metal/kernels/CMakeLists.txt). Xcode installs it as a component with: xcodebuild -downloadComponent MetalToolchain" >&2
        exit 1
    fi
    echo "Metal compiler: $(xcrun -sdk macosx metal --version 2>/dev/null | head -1)"
}

# Hold every fetched component of mlx-c to its pin in the list: a commit for
# a git checkout, the SHA-256 of the downloaded archive otherwise. Prints one
# line per component and exits non-zero naming every one that differs.
require_components() {
    ROOT="$ROOT" LIST="$LIST" python3 -B -I - <<'EOF'
import hashlib, json, os, subprocess, sys
root = os.environ["ROOT"]
data = json.load(open(os.environ["LIST"], encoding="utf-8"))
mlxc = next(project for project in data["projects"] if project["name"] == "mlx-c")
wrong = []
for component in mlxc["components"]:
    if "commit" in component:
        checkout = os.path.join(root, component["checkout"])
        # A component vendored in another component's tree names its file;
        # the file must exist and the tree holding it be at the pinned commit.
        if os.path.isdir(checkout):
            directory = checkout
        elif os.path.isfile(checkout):
            directory = os.path.dirname(checkout)
        else:
            directory = None
        found = (subprocess.run(["git", "-C", directory, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if directory else "") or "missing"
        pin = component["commit"]
    else:
        download = os.path.join(root, component["download"])
        if os.path.isfile(download):
            with open(download, "rb") as handle:
                found = hashlib.sha256(handle.read()).hexdigest()
        else:
            found = "missing"
        pin = component["archive_sha256"]
    print(f"{component['name']}: pinned {pin}, fetched {found}")
    if found != pin:
        wrong.append(component["name"])
if wrong:
    print(f"fetched at another pin than the list's: {', '.join(wrong)}", file=sys.stderr)
    sys.exit(1)
EOF
}

is_built() {
    [ -f "$BUILD/libmlxc.a" ] && [ -f "$BUILD/libmlx.a" ] && [ -f "$BUILD/mlx.metallib" ] && [ "$(cat "$BUILD/.build-stamp" 2>/dev/null)" = "$STAMP" ]
}

# Writes the record of a run that stopped: $1 the stage, $2 the reason.
fail() {
    write_record failed "$1" "$2"
    echo "the build for macOS $DEPLOYMENT_TARGET stopped at $1: $2. This is the step's stop clause: no other target is tried; the log is $LOG" >&2
    exit 1
}

build() {
    if is_built; then
        echo "the release build for macOS $DEPLOYMENT_TARGET is there under $BUILD"
        return
    fi
    if [ -d "$BUILD" ]; then
        echo "$BUILD was configured otherwise (stamp '$(cat "$BUILD/.build-stamp" 2>/dev/null || echo none)'); removing it to configure anew"
        rm -rf "$BUILD"
    fi
    mkdir -p "$BUILD"
    started=$(date +%s)
    : > "$LOG"
    echo "configuring the release build for macOS $DEPLOYMENT_TARGET in $BUILD (log: $LOG)"
    # shellcheck disable=SC2086
    if ! "$CMAKE" -S "$CHECKOUT" -B "$BUILD" $RELEASE_FLAGS >> "$LOG" 2>&1; then
        tail -40 "$LOG" >&2
        fail configure "cmake's configure exited non-zero"
    fi
    if ! require_components; then
        fail fetch "a fetched component is not at the list's pin"
    fi
    echo "building in $BUILD"
    if ! "$CMAKE" --build "$BUILD" -j "$JOBS" >> "$LOG" 2>&1; then
        tail -40 "$LOG" >&2
        fail build "cmake's build exited non-zero"
    fi
    kernels_metallib="$BUILD/_deps/mlx-build/mlx/backend/metal/kernels/mlx.metallib"
    for file in "$BUILD/libmlxc.a" "$BUILD/libmlx.a" "$kernels_metallib"; do
        if [ ! -f "$file" ]; then
            fail build "the build left no $file"
        fi
    done
    cp "$kernels_metallib" "$BUILD/mlx.metallib"
    echo "$STAMP" > "$BUILD/.build-stamp"
    BUILD_SECONDS=$(( $(date +%s) - started ))
    BUILT=1
    echo "release build done in $BUILD_SECONDS s: $(stat -f %z "$BUILD/libmlxc.a") bytes libmlxc.a, $(stat -f %z "$BUILD/libmlx.a") bytes libmlx.a, $(stat -f %z "$BUILD/mlx.metallib") bytes mlx.metallib"
}

# Writes the record: $1 the status (built | failed), $2 the stage that
# failed, $3 the reason. For `built` it reads every archive's members with
# otool and, when one carries another minos than the target, writes a
# `failed` record at the stage `minos` instead and exits 3.
write_record() {
    mkdir -p "$RESULTS"
    session=$(date -u +%Y%m%dT%H%M%SZ)
    out="$RESULTS/$session.json"
    set +e
    ROOT="$ROOT" LIST="$LIST" BUILD="$BUILD" LOG="$LOG" STATUS="$1" STAGE="${2:-}" REASON="${3:-}" TAG="$TAG" COMMIT="$COMMIT" MLX_TAG="$MLX_TAG" MLX_COMMIT="$MLX_COMMIT" DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET" RELEASE_FLAGS="$RELEASE_FLAGS" BUILD_SECONDS="$BUILD_SECONDS" CMAKE="$CMAKE" OUT="$out.partial" python3 -B -I - <<'EOF'
import datetime, hashlib, json, os, re, shlex, subprocess, sys

root = os.environ["ROOT"]
build = os.environ["BUILD"]
target = os.environ["DEPLOYMENT_TARGET"]
status = os.environ["STATUS"]

def relative(path):
    return os.path.relpath(path, root)

def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout

def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def members_minos(archive):
    """Each member of the archive with the macOS version otool -l reads from
    its LC_BUILD_VERSION (minos) or LC_VERSION_MIN_MACOSX (version); None for
    a member that carries neither."""
    members, current, command = {}, None, None
    for line in run("otool", "-l", archive).splitlines():
        header = re.match(r"^.*\((.+)\):$", line)
        if header:
            current = header.group(1)
            members[current] = None
            continue
        words = line.split()
        if len(words) == 2 and words[0] == "cmd":
            command = words[1]
        elif current and len(words) == 2 and ((command == "LC_BUILD_VERSION" and words[0] == "minos") or (command == "LC_VERSION_MIN_MACOSX" and words[0] == "version")):
            members[current] = words[1]
    return [{"member": name, "minos": value} for name, value in sorted(members.items())]

def archives():
    found = []
    for directory, _, files in os.walk(build):
        for file in sorted(files):
            if file.endswith((".a", ".dylib")):
                path = os.path.join(directory, file)
                members = members_minos(path)
                found.append({"name": file, "path": relative(path), "bytes": os.stat(path).st_size, "sha256": sha256(path), "minos": sorted({str(member["minos"]) for member in members}), "members": members})
    return sorted(found, key=lambda entry: entry["path"])

def fetched():
    data = json.load(open(os.environ["LIST"], encoding="utf-8"))
    mlxc = next(project for project in data["projects"] if project["name"] == "mlx-c")
    entries = []
    for component in mlxc["components"]:
        entry = {"name": component["name"], "version": component["version"], "licence": component["licence"]}
        if "commit" in component:
            entry["commit"] = component["commit"]
            checkout = os.path.join(root, component["checkout"])
            if os.path.isfile(checkout):
                # Vendored in another component's tree: the file and that tree's commit.
                entry["file"] = component["checkout"]
                checkout = os.path.dirname(checkout)
            entry["found"] = (subprocess.run(["git", "-C", checkout, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() if os.path.isdir(checkout) else "") or None
        else:
            entry["archive_sha256"] = component["archive_sha256"]
            download = os.path.join(root, component["download"])
            entry["found"] = sha256(download) if os.path.isfile(download) else None
        entries.append(entry)
    return entries

def log_value(pattern):
    try:
        with open(os.environ["LOG"], encoding="utf-8", errors="replace") as handle:
            for line in handle:
                match = re.search(pattern, line)
                if match:
                    return match.group(1) if match.groups() else True
    except OSError:
        pass
    return None

def log_tail(lines=40):
    try:
        with open(os.environ["LOG"], encoding="utf-8", errors="replace") as handle:
            return handle.read().splitlines()[-lines:]
    except OSError:
        return []

def compiled_in_metallib(libmlx):
    """The METAL_PATH MLX compiled into libmlx.a: the absolute path among its
    strings that ends in mlx.metallib."""
    strings = run("strings", "-a", libmlx).splitlines()
    paths = sorted({line.strip() for line in strings if line.strip().startswith("/") and line.strip().endswith("mlx.metallib")})
    return [{"path": path, "file_exists": os.path.isfile(path)} for path in paths]

record = {
    "schema": 2,
    "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "status": status,
    "mlx_c": {"tag": os.environ["TAG"], "commit": os.environ["COMMIT"]},
    "mlx": {"tag": os.environ["MLX_TAG"], "commit": os.environ["MLX_COMMIT"]},
    "deployment_target": target,
    "configure": {"release": shlex.split(os.environ["RELEASE_FLAGS"])},
    "metal_path": None,
}
deps = os.path.join(build, "_deps")
if os.path.isdir(deps):
    record["fetched_directories"] = sorted(entry for entry in os.listdir(deps) if os.path.isdir(os.path.join(deps, entry)))
    record["fetched"] = fetched()
record["metal_version"] = log_value(r"Metal version: (\S+)")
record["nax_kernels"] = log_value(r"Building without NAX kernels") is None if record["metal_version"] else None
record["toolchain"] = {
    "clang": run("/usr/bin/clang", "--version").splitlines()[0],
    "sdk": run("xcrun", "--show-sdk-version").strip(),
    "metal": run("xcrun", "-sdk", "macosx", "metal", "--version").splitlines()[0],
    "cmake": run(os.environ["CMAKE"], "--version").splitlines()[0],
}

exit_code = 0
if status == "built":
    metallib = os.path.join(build, "mlx.metallib")
    libmlx = os.path.join(build, "libmlx.a")
    record["metallib"] = {"path": relative(metallib), "bytes": os.stat(metallib).st_size, "sha256": sha256(metallib), "copied_from": relative(os.path.join(build, "_deps/mlx-build/mlx/backend/metal/kernels/mlx.metallib"))}
    record["compiled_in_metallib_path"] = compiled_in_metallib(libmlx)
    record["archives"] = archives()
    undefined = run("nm", "-g", "-u", libmlx)
    record["libjaccl"] = {"present": any(entry["name"] == "libjaccl.a" for entry in record["archives"]), "referenced_by_libmlx": any("jaccl" in line.lower() for line in undefined.splitlines())}
    seconds = os.environ["BUILD_SECONDS"]
    record["build_seconds"] = None if seconds == "null" else int(seconds)
    off_target = [f"{entry['path']}({member['member']}): {member['minos']}" for entry in record["archives"] for member in entry["members"] if member["minos"] != target]
    if off_target:
        # The script refuses a `built` record whose archives carry another minos.
        record["status"] = "failed"
        record["failure"] = {"stage": "minos", "reason": f"{len(off_target)} archive members carry a minos other than {target}", "members": off_target[:200]}
        exit_code = 3
else:
    record["failure"] = {"stage": os.environ["STAGE"], "reason": os.environ["REASON"], "log": relative(os.environ["LOG"]), "log_tail": log_tail()}

with open(os.environ["OUT"], "w", encoding="utf-8") as handle:
    json.dump(record, handle, indent=2)
    handle.write("\n")
sys.exit(exit_code)
EOF
    code=$?
    set -e
    if [ "$code" != 0 ] && [ "$code" != 3 ]; then
        rm -f "$out.partial"
        echo "the record could not be written (exit $code)" >&2
        exit 1
    fi
    mv "$out.partial" "$out"
    echo "wrote $out"
    if [ "$code" = 3 ]; then
        echo "archive members carry a minos other than $DEPLOYMENT_TARGET; the record is written with status failed (stage minos). This is the step's stop clause: no other target is tried" >&2
        exit 1
    fi
}

record() {
    if [ "$BUILT" = 0 ] && [ "$step" != record ]; then
        echo "nothing was built in this run; no record written"
        return
    fi
    if ! is_built; then
        echo "$BUILD is not built for macOS $DEPLOYMENT_TARGET; nothing to record" >&2
        exit 1
    fi
    write_record built
}

case "$step" in
    clone) clone ;;
    check) clone; check ;;
    build) clone; check; build ;;
    record) record ;;
    all) clone; check; build; record ;;
    *) echo "usage: $0 [clone|check|build|record|all]" >&2; exit 2 ;;
esac
