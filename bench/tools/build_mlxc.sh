#!/bin/sh
# mlx-c for the asirl experiment (experiment plan step 1, 261114-1033-plan-
# asirl-experiment-multilingual-e5-base-over-mlx-c.md): clone mlx-c at the
# pinned tag into bench/vendor/mlx-c, let its CMake build fetch MLX at the tag
# it names, build the static libraries twice from the one checkout (release
# with the pre-built mlx.metallib, and once more with Metal JIT for its sizes
# alone), and write one build record per build under bench/results/mlxc-build/.
# Nothing is installed outside the tree, nothing from here is linked into any
# build of the runtime (step 2 does that under its feature), and every step is
# skipped when its result is already there.
#
#   bench/tools/build_mlxc.sh            every step
#   bench/tools/build_mlxc.sh clone      one step: clone | check | build | jit | record
#
# Pins. mlx-c v0.8.0 (2026-10-26), commit a26f2d584a14ec619ae8db9a09be03becd47598a,
# whose CMakeLists.txt fetches MLX at v0.32.4 through FetchContent, commit
# 36969c094354086e15d2a327a9c50feb20b9cf11. The harness's wheel is the version
# reference: `check` reads MLX_VERSION_MAJOR/MINOR/PATCH from the wheel's
# version.h under bench/.venv and refuses when they are not the pinned MLX
# version, and refuses when mlx-c's CMakeLists.txt names another GIT_TAG, so
# that the built library and the measured runner coincide by check and not by
# assumption. The fetched MLX checkout is held to its commit after configure.
#
# Tools: cmake (CMAKE, default /opt/homebrew/bin/cmake), Apple clang
# (/usr/bin/clang, pinned on the configure line), git, and the Metal compiler
# of Xcode (`xcrun -sdk macosx metal`), which MLX's kernels/CMakeLists.txt
# runs for every kernel it pre-compiles. Xcode ships that compiler as a
# downloadable component; `check` refuses when it is missing and names the
# command that installs it, because that installation lies outside the tree
# and is the user's to approve.
#
# How the options reach MLX. mlx-c's CMakeLists.txt includes MLX with
# FetchContent_MakeAvailable, which adds MLX as a subdirectory of the same
# CMake project; a cache variable passed with -D on mlx-c's configure line is
# therefore read by MLX's `option()` and `if(NOT …)` lines as it stands. The
# metallib's location is MLX's cache variable MLX_METAL_PATH (a directory;
# mlx/backend/metal/CMakeLists.txt defaults it to the kernels build
# directory and defines the compile-time macro
# METAL_PATH="${MLX_METAL_PATH}/mlx.metallib", which device.cpp reads as the
# default library path). The release build sets it to the build directory, so
# libmlx.a looks for bench/vendor/mlx-c/build/mlx.metallib by absolute path
# and the experiment's binaries need no copy beside each executable.
# CMAKE_ARCHIVE_OUTPUT_DIRECTORY puts every static archive of the project
# (mlxc, mlx, and what MLX builds as separate archives) into the build
# directory, which is the one directory step 2's link line names.
#
# The record (bench/results/mlxc-build/<session>.json, the session id in the
# harness's form YYYYMMDDTHHMMSSZ): the two tags and commits, every directory
# under build/_deps/ (what the build fetched beside MLX), the configure
# options of both builds, the metallib's path and byte size, the name of the
# metallib-path variable, every archive under both build trees with its byte
# size and SHA-256 (`stat -f %z`, `shasum -a 256`), whether a libjaccl
# artefact exists in either tree and whether libmlx.a has undefined symbols
# naming jaccl (`nm -g -u`), the compiler, SDK, Metal compiler and cmake
# versions, and the wall seconds of each build (null for a build this run
# skipped). It is machine output and is committed as written. A run that
# built nothing writes no record.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
REPOSITORY=https://github.com/ml-explore/mlx-c
TAG=v0.8.0
COMMIT=a26f2d584a14ec619ae8db9a09be03becd47598a
MLX_TAG=v0.32.4
MLX_COMMIT=36969c094354086e15d2a327a9c50feb20b9cf11
METAL_PATH_VARIABLE=MLX_METAL_PATH
CHECKOUT="$ROOT/bench/vendor/mlx-c"
BUILD="$CHECKOUT/build"
BUILD_JIT="$CHECKOUT/build-jit"
RESULTS="$ROOT/bench/results/mlxc-build"
VERSION_HEADER="$ROOT/bench/.venv/lib/python3.11/site-packages/mlx/include/mlx/version.h"
CMAKE=${CMAKE:-/opt/homebrew/bin/cmake}
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}

step=${1:-all}

COMMON_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++"
RELEASE_FLAGS="$COMMON_FLAGS -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=$BUILD -D$METAL_PATH_VARIABLE=$BUILD"
JIT_FLAGS="$COMMON_FLAGS -DMLX_METAL_JIT=ON -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY=$BUILD_JIT -D$METAL_PATH_VARIABLE=$BUILD_JIT"

# Set by build and jit when they built something this run; record reads them.
RELEASE_SECONDS=null
JIT_SECONDS=null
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
    resolved=$(git -C "$CHECKOUT" rev-parse "$TAG^{commit}" 2>/dev/null || echo "unresolved")
    echo "mlx-c at $(git -C "$CHECKOUT" rev-parse HEAD); the tag $TAG resolves to $resolved"
    if [ "$resolved" != "$COMMIT" ]; then
        echo "the tag $TAG does not resolve to the pinned commit $COMMIT" >&2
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
        echo "the Metal compiler is missing: 'xcrun -sdk macosx metal' cannot run, and MLX pre-compiles its kernels with it in both builds (mlx/backend/metal/kernels/CMakeLists.txt). Xcode installs it as a component with: xcodebuild -downloadComponent MetalToolchain" >&2
        exit 1
    fi
    echo "Metal compiler: $(xcrun -sdk macosx metal --version 2>/dev/null | head -1)"
}

# Hold the fetched MLX checkout of build tree $1 to the pinned tag and commit.
require_mlx() {
    source="$1/_deps/mlx-src"
    if [ ! -d "$source/.git" ]; then
        echo "$source is missing: the configure did not fetch MLX" >&2
        exit 1
    fi
    head=$(git -C "$source" rev-parse HEAD)
    resolved=$(git -C "$source" rev-parse "$MLX_TAG^{commit}" 2>/dev/null || echo "unresolved")
    echo "MLX fetched at $head; the tag $MLX_TAG resolves to $resolved"
    if [ "$head" != "$MLX_COMMIT" ] || [ "$resolved" != "$MLX_COMMIT" ]; then
        echo "the fetched MLX is not the pinned commit $MLX_COMMIT" >&2
        exit 1
    fi
}

# Configure and build one tree: $1 the directory, $2 its flags, $3 its name.
# Leaves the wall seconds of configure and build in TREE_SECONDS.
build_tree() {
    started=$(date +%s)
    echo "configuring the $3 build in $1"
    "$CMAKE" -S "$CHECKOUT" -B "$1" $2
    require_mlx "$1"
    echo "building the $3 build in $1"
    "$CMAKE" --build "$1" -j "$JOBS"
    for file in libmlxc.a libmlx.a mlx.metallib; do
        if [ ! -f "$1/$file" ]; then
            echo "the $3 build left no $file in $1: the configure did not take CMAKE_ARCHIVE_OUTPUT_DIRECTORY or $METAL_PATH_VARIABLE (a tree configured by hand before? remove $1 and run again)" >&2
            exit 1
        fi
    done
    echo "$COMMIT $MLX_COMMIT" > "$1/.commit"
    TREE_SECONDS=$(( $(date +%s) - started ))
}

is_built() {
    [ -f "$1/libmlxc.a" ] && [ -f "$1/libmlx.a" ] && [ -f "$1/mlx.metallib" ] && [ "$(cat "$1/.commit" 2>/dev/null)" = "$COMMIT $MLX_COMMIT" ]
}

build() {
    if is_built "$BUILD"; then
        echo "the release build is there under $BUILD"
        return
    fi
    build_tree "$BUILD" "$RELEASE_FLAGS" release
    RELEASE_SECONDS=$TREE_SECONDS
    BUILT=1
    echo "release build done in $RELEASE_SECONDS s: $(stat -f %z "$BUILD/libmlxc.a") bytes libmlxc.a, $(stat -f %z "$BUILD/libmlx.a") bytes libmlx.a, $(stat -f %z "$BUILD/mlx.metallib") bytes mlx.metallib"
}

jit() {
    if is_built "$BUILD_JIT"; then
        echo "the JIT build is there under $BUILD_JIT"
        return
    fi
    build_tree "$BUILD_JIT" "$JIT_FLAGS" JIT
    JIT_SECONDS=$TREE_SECONDS
    BUILT=1
    echo "JIT build done in $JIT_SECONDS s: $(stat -f %z "$BUILD_JIT/libmlx.a") bytes libmlx.a, $(stat -f %z "$BUILD_JIT/mlx.metallib") bytes mlx.metallib"
}

record() {
    if [ "$BUILT" = 0 ] && [ "$step" != record ]; then
        echo "nothing was built in this run; no record written"
        return
    fi
    for tree in "$BUILD" "$BUILD_JIT"; do
        if ! is_built "$tree"; then
            echo "$tree is not built; nothing to record" >&2
            exit 1
        fi
    done
    mkdir -p "$RESULTS"
    session=$(date -u +%Y%m%dT%H%M%SZ)
    out="$RESULTS/$session.json"
    ROOT="$ROOT" BUILD="$BUILD" BUILD_JIT="$BUILD_JIT" TAG="$TAG" COMMIT="$COMMIT" MLX_TAG="$MLX_TAG" MLX_COMMIT="$MLX_COMMIT" METAL_PATH_VARIABLE="$METAL_PATH_VARIABLE" RELEASE_FLAGS="$RELEASE_FLAGS" JIT_FLAGS="$JIT_FLAGS" RELEASE_SECONDS="$RELEASE_SECONDS" JIT_SECONDS="$JIT_SECONDS" CMAKE="$CMAKE" OUT="$out.partial" python3 -B -I - <<'EOF'
import datetime, hashlib, json, os, shlex, subprocess

root = os.environ["ROOT"]
build = os.environ["BUILD"]
build_jit = os.environ["BUILD_JIT"]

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

def archives(tree, name):
    found = []
    for directory, _, files in os.walk(tree):
        for file in sorted(files):
            if file.endswith((".a", ".dylib")):
                path = os.path.join(directory, file)
                found.append({"path": relative(path), "bytes": os.stat(path).st_size, "sha256": sha256(path), "build": name})
    return sorted(found, key=lambda entry: entry["path"])

def seconds(value):
    return None if value == "null" else int(value)

metallib = os.path.join(build, "mlx.metallib")
jaccl_paths = sorted(relative(os.path.join(directory, file)) for tree in (build, build_jit) for directory, _, files in os.walk(tree) for file in files if file.startswith("libjaccl"))
undefined = run("nm", "-g", "-u", os.path.join(build, "libmlx.a"))
record = {
    "schema": 1,
    "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "mlx_c": {"tag": os.environ["TAG"], "commit": os.environ["COMMIT"]},
    "mlx": {"tag": os.environ["MLX_TAG"], "commit": os.environ["MLX_COMMIT"]},
    "fetched": sorted(entry for entry in os.listdir(os.path.join(build, "_deps")) if os.path.isdir(os.path.join(build, "_deps", entry))),
    "configure": {"release": shlex.split(os.environ["RELEASE_FLAGS"]), "jit": shlex.split(os.environ["JIT_FLAGS"])},
    "metallib": {"path": relative(metallib), "bytes": os.stat(metallib).st_size, "sha256": sha256(metallib)},
    "metallib_jit": {"path": relative(os.path.join(build_jit, "mlx.metallib")), "bytes": os.stat(os.path.join(build_jit, "mlx.metallib")).st_size},
    "metal_path_variable": os.environ["METAL_PATH_VARIABLE"],
    "archives": archives(build, "release") + archives(build_jit, "jit"),
    "libjaccl": {"present": bool(jaccl_paths), "referenced_by_libmlx": any("jaccl" in line.lower() for line in undefined.splitlines()), "paths": jaccl_paths},
    "toolchain": {
        "clang": run("/usr/bin/clang", "--version").splitlines()[0],
        "sdk": run("xcrun", "--show-sdk-version").strip(),
        "metal": run("xcrun", "-sdk", "macosx", "metal", "--version").splitlines()[0],
        "cmake": run(os.environ["CMAKE"], "--version").splitlines()[0],
    },
    "build_seconds": {"release": seconds(os.environ["RELEASE_SECONDS"]), "jit": seconds(os.environ["JIT_SECONDS"])},
}
with open(os.environ["OUT"], "w", encoding="utf-8") as handle:
    json.dump(record, handle, indent=2)
    handle.write("\n")
EOF
    mv "$out.partial" "$out"
    echo "wrote $out"
}

case "$step" in
    clone) clone ;;
    check) clone; check ;;
    build) clone; check; build ;;
    jit) clone; check; jit ;;
    record) record ;;
    all) clone; check; build; jit; record ;;
    *) echo "usage: $0 [clone|check|build|jit|record|all]" >&2; exit 2 ;;
esac
