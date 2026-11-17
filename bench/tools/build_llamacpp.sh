#!/bin/sh
# llama.cpp for the measurement harness (plan steps 14 and 15): clone the
# pinned release into bench/vendor/llama.cpp, build it in release mode with
# Metal, build its common library and quantiser into the checkout's build
# tree, build the runner bench/llamacpp into build/llamacpp/, convert the
# originals under models/ with the project's own converter at that commit
# into bench/vendor/gguf/, and build the generative ladder with the project's
# quantiser. Nothing is installed outside the tree, and every step is skipped
# when its result is already there.
#
#   bench/tools/build_llamacpp.sh            every step
#   bench/tools/build_llamacpp.sh clone      one step: clone | build | tools | runner | convert | ladder | lib | record
#
# Pins: the release current on 2026-11-10 (the day step 14 ran), v0.9.0,
# commit cd959bae99ff4bed22bef2604f45241c09bbb8c8, published 2026-11-04. The
# tag, the commit, the checkout, the shipped library's directories and the
# deployment target are read from runtime/foreign-libraries.json and from
# nowhere else, and the script refuses a checkout at another commit. The
# adapter bench/harness/adapters/llamacpp.py refuses a runner built from
# another commit.
#
# Two builds of the one checkout. The comparison build (steps build and
# tools, below) is the comparison project's: the runner and the quantiser
# use it, it carries no deployment target, and nothing here changes it, so
# the comparison project's figures keep their build. The library build (step
# "lib", layer plan step 6 of 261115-1524-plan-asirl-three-backend-layer-v1.md)
# is the one the shipped runtime links: a second tree build-lib/ installed to
# install-lib/ (the list's build_dir is install-lib/lib, its headers llama.h,
# ggml.h and gguf.h are read from install-lib/include), configured with the
# comparison build's static, Metal and embedded-library flags plus
# CMAKE_OSX_DEPLOYMENT_TARGET from the list, LLAMA_BUILD_COMMON and
# LLAMA_BUILD_TOOLS off, so that libllama-common is never built there, and
# FETCHCONTENT_FULLY_DISCONNECTED on, so that a configure that would fetch
# anything fails instead: the library build compiles the checkout and
# nothing else. install-lib/.build-stamp names the commit, the deployment
# target, the CPU target and the configuration; a tree whose stamp differs is
# removed and built anew.
#
# The CPU target (spec C8, plan step 28 of
# 261116-2028-plan-asirl-m2-floor-m3-machine-and-apple9-variants-v1.md): the
# library build is compiled for the ceiling of the list's `cpu_targets`, its
# last element (apple-m2), and never for the build machine. ggml defaults
# GGML_NATIVE to ON outside cross-compilation, which compiles ggml-cpu with
# -mcpu=native; the library build sets GGML_NATIVE OFF, leaves
# GGML_CPU_ARM_ARCH unset, so ggml's ARM branch adds no -mcpu or -march of
# its own, and passes -mcpu=<target> in CMAKE_C_FLAGS, CMAKE_CXX_FLAGS and
# CMAKE_OBJC_FLAGS. The comparison build keeps its own configuration. After
# the build the script reads every flags.make under build-lib/: a compile
# line that names `native`, or a -mcpu, -march or -mtune other than the
# target, makes the record `failed` at the stage `cpu_target`.
#
# Components. The list's llama.cpp entry names, as components, the code of
# other projects vendored in llama.cpp's tree that the library build compiles
# into the listed archives, each pinned by llama.cpp's commit (the tree that
# holds it) with its licence under LICENSES/. After configure the script
# checks that each component's files exist and are unchanged against the
# checkout's HEAD.
#
# The record (step "record", bench/results/llamacpp-build/<session>.json, the
# session id in the harness's form YYYYMMDDTHHMMSSZ), in the shape of the
# mlx-c build's: status `built`, the tag and commit, the deployment target,
# the configure flags, what was fetched (nothing), the components with their
# pins and what was found, the toolchain, every archive under install-lib/
# with its byte size, SHA-256 and the minos of every member from `otool -l`,
# the installed headers with their SHA-256, whether libggml-metal.a carries
# the embedded shader library, the wall seconds of the build, and
# `cpu_target`: the target, the configure flags that set it, `ggml_native`
# false, the number of compile units read (the object files of every target
# whose flags.make was read), the number of them whose compile line names
# `native` (0), the number compiled with no CPU flag at all (assembly, which
# takes clang's default), and the ARM feature macros clang defines for the
# target (`clang -mcpu=<target> -dM -E -`). A member whose minos is not the
# target makes the record `failed` (stage minos), a compile line that names
# `native` or another CPU target makes it `failed` (stage cpu_target), and
# so does a configure or build that fails; the script then exits 1: the
# step's stop clause, which goes to the user and is never answered by another
# target. One record per library build; a run that built nothing writes none.
#
# Tools: cmake (CMAKE, default /opt/homebrew/bin/cmake), Apple clang
# (/usr/bin/clang), git, and the harness's Python environment bench/.venv for
# the converter, which imports torch, transformers, numpy, safetensors, gguf
# and sentencepiece, all in the lock file.
#
# The comparison build (step "build") is the one of step 14: static libraries,
# no tools, installed under bench/vendor/llama.cpp/install. The step "tools"
# then configures the same build tree once more with LLAMA_BUILD_COMMON and
# LLAMA_BUILD_TOOLS on (tools are not installed) and builds the one target
# llama-quantize, which brings the common library with it: the runner's
# generative part renders chat templates through that library's jinja engine
# as llama-server does, and the ladder is built with the quantiser. Both are
# linked and run from the build tree.
#
# The conversion. For every encoder model of bench/models.toml that the
# adapter does not list under CANNOT_RUN, the converter writes one file per
# output type (f16 and f32) to bench/vendor/gguf/<dir>-<outtype>.gguf. For
# every generative model it writes the bf16 file, <dir>-bf16.gguf, the
# published precision of both originals; the vision tower and the projector
# of either checkpoint are left out by the converter's text mode (names
# under visual./vision_tower./multi_modal_projector. are never read), and
# the 9B model's multi-token-prediction layer (blk.32.nextn.*) is written
# and ignored by the library at load. The ladder (step "ladder") then runs
# llama-quantize over the bf16 file for Q8_0 (<dir>-q8_0.gguf) and Q4_K_M
# (<dir>-q4_k_m.gguf), the type Ollama's file of the 14B model uses. The
# files of both generative models take about 84 GB; the ladder checks the
# free space before every file and stops below MINIMUM_FREE_GIB.
#
# Staging. Two model directories are not converted as they stand but from a
# staged copy under bench/vendor/gguf/staging/<dir>/ with every file linked
# and one changed or left out:
#   - a publisher's tokenizer.json with a Sequence normalizer (a precompiled
#     character map followed by a Replace step, as bge-m3 and its zero-shot
#     variant have) is reduced to the precompiled map, because the converter
#     at this commit reads neither the Sequence nor the sentencepiece.bpe.model
#     the manifest leaves out (conversion/bert.py, _xlmroberta_set_vocab); the
#     dropped Replace step collapses runs of spaces, which llama.cpp's
#     tokenizer handles by the file's remove_extra_whitespaces flag;
#   - a directory that holds tekken.json beside tokenizer.json (the 14B
#     generative model) is staged without tekken.json: with it present,
#     transformers 5 answers AutoTokenizer with its mistral-common backend,
#     which has no vocab for the converter to read and whose ids step 11
#     found to differ from tokenizer.json's on every prompt; without it the
#     converter reads tokenizer.json, the manifest's tokenizer file and the
#     reference's.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
LIST="$ROOT/runtime/foreign-libraries.json"
REPOSITORY=https://github.com/ggml-org/llama.cpp.git

# Read the pin, the directories of the library build, the deployment target
# and the CPU target (the ceiling, the last of `cpu_targets`) from the list.
# The install prefix is the parent of build_dir.
eval "$(LIST="$LIST" python3 -B -I - <<'EOF'
import json, os, shlex
data = json.load(open(os.environ["LIST"], encoding="utf-8"))
project = next(project for project in data["projects"] if project["name"] == "llama.cpp")
for key, value in {"TAG": project["tag"], "COMMIT": project["commit"], "CHECKOUT_REL": project["checkout"], "LIB_DIR_REL": project["build_dir"], "LIB_INSTALL_REL": os.path.dirname(project["build_dir"]), "RESULTS_REL": project["build_records"], "LIB_ARCHIVES": " ".join(project["archives"]), "DEPLOYMENT_TARGET": data["deployment_target"], "CPU_TARGET": data["cpu_targets"][-1]}.items():
    print(f"{key}={shlex.quote(value)}")
EOF
)"
CHECKOUT="$ROOT/$CHECKOUT_REL"
INSTALL="$CHECKOUT/install"
BUILD="$CHECKOUT/build"
QUANTIZE="$BUILD/bin/llama-quantize"
COMMON_LIBRARY="$BUILD/common/libllama-common.a"
RUNNER_BUILD="$ROOT/build/llamacpp"
GGUF="$ROOT/bench/vendor/gguf"
CMAKE=${CMAKE:-/opt/homebrew/bin/cmake}
PYTHON="$ROOT/bench/.venv/bin/python"
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}
MINIMUM_FREE_GIB=30
# The ladder below the bf16 file: the configuration name and the quantiser's type.
LADDER="q8_0:Q8_0 q4_k_m:Q4_K_M"
# The library build the shipped runtime links.
LIB_BUILD="$CHECKOUT/build-lib"
LIB_INSTALL="$ROOT/$LIB_INSTALL_REL"
LIB_DIR="$ROOT/$LIB_DIR_REL"
LIB_LOG="$CHECKOUT/build-lib.log"
RESULTS="$ROOT/$RESULTS_REL"
LIB_STAMP="llama.cpp $COMMIT target $DEPLOYMENT_TARGET cpu $CPU_TARGET native off common off tools off fetch none"

step=${1:-all}

CONFIGURE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_IS_DEV=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF"
# The flags that set the library build's CPU target; the record names them.
CPU_TARGET_FLAGS="-DGGML_NATIVE=OFF -DCMAKE_C_FLAGS=-mcpu=$CPU_TARGET -DCMAKE_CXX_FLAGS=-mcpu=$CPU_TARGET -DCMAKE_OBJC_FLAGS=-mcpu=$CPU_TARGET"
LIB_CONFIGURE_FLAGS="$CONFIGURE_FLAGS -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF -DCMAKE_OSX_DEPLOYMENT_TARGET=$DEPLOYMENT_TARGET $CPU_TARGET_FLAGS -DFETCHCONTENT_FULLY_DISCONNECTED=ON -DCMAKE_INSTALL_PREFIX=$LIB_INSTALL"

# Set by lib when it built something this run; record reads them.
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
    echo "llama.cpp at $head; the tag $TAG resolves to $resolved"
    if [ "$head" != "$COMMIT" ] || [ "$resolved" != "$COMMIT" ]; then
        echo "llama.cpp is not at the pinned commit $COMMIT of $LIST" >&2
        exit 1
    fi
}

build() {
    if [ -f "$INSTALL/lib/libllama.a" ] && [ -f "$INSTALL/lib/cmake/llama/llama-config.cmake" ] && [ "$(cat "$INSTALL/.commit" 2>/dev/null)" = "$COMMIT" ]; then
        echo "llama.cpp is built and installed under $INSTALL"
        return
    fi
    echo "building llama.cpp (release, Metal, static libraries) in $BUILD"
    "$CMAKE" -S "$CHECKOUT" -B "$BUILD" $CONFIGURE_FLAGS -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_COMMON=OFF "-DCMAKE_INSTALL_PREFIX=$INSTALL"
    "$CMAKE" --build "$BUILD" --config Release -j "$JOBS"
    "$CMAKE" --install "$BUILD"
    echo "$COMMIT" > "$INSTALL/.commit"
    echo "installed under $INSTALL"
}

tools() {
    if [ -x "$QUANTIZE" ] && [ -f "$COMMON_LIBRARY" ]; then
        echo "llama-quantize and the common library are built under $BUILD"
        return
    fi
    echo "building llama-quantize and the common library in $BUILD"
    "$CMAKE" -S "$CHECKOUT" -B "$BUILD" $CONFIGURE_FLAGS -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_TOOLS_INSTALL=OFF "-DCMAKE_INSTALL_PREFIX=$INSTALL"
    "$CMAKE" --build "$BUILD" --config Release -j "$JOBS" --target llama-quantize
}

runner() {
    echo "building the runner into $RUNNER_BUILD"
    "$CMAKE" -S "$ROOT/bench/llamacpp" -B "$RUNNER_BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ "-DLLAMACPP_SOURCE_DIR=$CHECKOUT" "-DLLAMACPP_INSTALL_DIR=$INSTALL" "-DLLAMACPP_BUILD_DIR=$BUILD"
    "$CMAKE" --build "$RUNNER_BUILD" -j "$JOBS"
}

# The directory names of the models of one part the project can run, from
# the manifest and the adapter's own list of what it cannot.
models_of() {
    (cd "$ROOT" && python3 -B -c "import sys; from bench.harness import manifest as m; from bench.harness.adapters import llamacpp as a; print('\n'.join(x['dir'] for x in m.load('bench/models.toml').models if m.part_of(x) == sys.argv[1] and x['name'] not in a.CANNOT_RUN))" "$1")
}

# Stage a model the converter cannot read as it stands (the two cases of the
# header); print the directory to convert from, the original where no
# staging is needed.
stage() {
    dir=$1
    source="$ROOT/models/$dir"
    staged="$GGUF/staging/$dir"
    reason=""
    if python3 -B -c "import json, sys; n = json.load(open(sys.argv[1], encoding='utf-8')).get('normalizer') or {}; sys.exit(0 if n.get('type') == 'Sequence' and n.get('normalizers', [{}])[0].get('type') == 'Precompiled' else 1)" "$source/tokenizer.json"; then
        reason=normalizer
    elif [ -f "$source/tekken.json" ] && [ -f "$source/tokenizer.json" ]; then
        reason=tekken
    fi
    if [ -z "$reason" ]; then
        echo "$source"
        return
    fi
    rm -rf "$staged"
    mkdir -p "$staged"
    for file in "$source"/*; do
        name=$(basename "$file")
        if [ "$reason" = normalizer ] && [ "$name" = "tokenizer.json" ]; then continue; fi
        if [ "$reason" = tekken ] && [ "$name" = "tekken.json" ]; then continue; fi
        ln -s "$file" "$staged/$name"
    done
    if [ "$reason" = normalizer ]; then
        python3 -B -c "import json, sys; t = json.load(open(sys.argv[1], encoding='utf-8')); t['normalizer'] = t['normalizer']['normalizers'][0]; json.dump(t, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False)" "$source/tokenizer.json" "$staged/tokenizer.json"
        echo "$dir: staged under $staged with the normalizer reduced to its precompiled map" >&2
    else
        echo "$dir: staged under $staged without tekken.json, so that the converter reads tokenizer.json" >&2
    fi
    echo "$staged"
}

free_gib() {
    df -g "$GGUF" | awk 'NR == 2 { print $4 }'
}

require_free_space() {
    free=$(free_gib)
    if [ "$free" -lt "$MINIMUM_FREE_GIB" ]; then
        echo "only $free GiB free under $GGUF, below the $MINIMUM_FREE_GIB GiB the ladder keeps; stopping before $1" >&2
        exit 1
    fi
}

# Convert one model to one output type, from the staged or original directory.
convert_one() {
    dir=$1
    outtype=$2
    from=$3
    out="$GGUF/$dir-$outtype.gguf"
    echo "$dir $outtype: converting from $from"
    rm -f "$out.partial"
    (cd "$ROOT" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PYTHON" -B "$CHECKOUT/convert_hf_to_gguf.py" "$from" --outtype "$outtype" --outfile "$out.partial")
    mv "$out.partial" "$out"
    echo "$dir $outtype: wrote $out ($(stat -f %z "$out") bytes)"
}

convert() {
    if [ ! -x "$PYTHON" ]; then
        echo "$PYTHON is missing; run make venv first" >&2
        exit 1
    fi
    mkdir -p "$GGUF"
    for dir in $(models_of encoders); do
        from=""
        for outtype in f16 f32; do
            out="$GGUF/$dir-$outtype.gguf"
            if [ -s "$out" ]; then
                echo "$dir $outtype: $out exists ($(stat -f %z "$out") bytes)"
                continue
            fi
            if [ -z "$from" ]; then from=$(stage "$dir"); fi
            convert_one "$dir" "$outtype" "$from"
        done
    done
    for dir in $(models_of generation); do
        out="$GGUF/$dir-bf16.gguf"
        if [ -s "$out" ]; then
            echo "$dir bf16: $out exists ($(stat -f %z "$out") bytes)"
            continue
        fi
        require_free_space "$out"
        convert_one "$dir" bf16 "$(stage "$dir")"
    done
    echo "converted files under $GGUF: $(du -sh "$GGUF" | cut -f1)"
}

ladder() {
    if [ ! -x "$QUANTIZE" ]; then
        echo "$QUANTIZE is missing; run $0 tools first" >&2
        exit 1
    fi
    for dir in $(models_of generation); do
        source="$GGUF/$dir-bf16.gguf"
        if [ ! -s "$source" ]; then
            echo "$source is missing; run $0 convert first" >&2
            exit 1
        fi
        for rung in $LADDER; do
            name=${rung%%:*}
            type=${rung#*:}
            out="$GGUF/$dir-$name.gguf"
            if [ -s "$out" ]; then
                echo "$dir $name: $out exists ($(stat -f %z "$out") bytes)"
                continue
            fi
            require_free_space "$out"
            echo "$dir $name: quantising $source to $type"
            rm -f "$out.partial"
            "$QUANTIZE" "$source" "$out.partial" "$type"
            mv "$out.partial" "$out"
            echo "$dir $name: wrote $out ($(stat -f %z "$out") bytes)"
        done
    done
    echo "ladder files under $GGUF: $(du -sh "$GGUF" | cut -f1); $(free_gib) GiB free"
}

# Hold every component of llama.cpp to its pin in the list: each is vendored
# in llama.cpp's tree, so its files must exist, the tree must be at the
# pinned commit, and the files must be unchanged against it. Prints one line
# per component and exits non-zero naming every one that differs.
require_components() {
    ROOT="$ROOT" LIST="$LIST" python3 -B -I - <<'EOF'
import json, os, subprocess, sys
root = os.environ["ROOT"]
data = json.load(open(os.environ["LIST"], encoding="utf-8"))
project = next(project for project in data["projects"] if project["name"] == "llama.cpp")
wrong = []
for component in project.get("components", []):
    tree = os.path.join(root, component["checkout"])
    head = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or "missing"
    missing = [file for file in component["files"] if not os.path.isfile(os.path.join(tree, file))]
    changed = subprocess.run(["git", "-C", tree, "diff", "--quiet", "HEAD", "--", *component["files"]]).returncode != 0
    print(f"{component['name']}: pinned {component['commit']}, tree at {head}; files {', '.join(component['files'])}{'; missing ' + ', '.join(missing) if missing else ''}{'; changed against HEAD' if changed else ''}")
    if head != component["commit"] or missing or changed:
        wrong.append(component["name"])
if wrong:
    print(f"components not at the list's pin: {', '.join(wrong)}", file=sys.stderr)
    sys.exit(1)
EOF
}

lib_is_built() {
    [ "$(cat "$LIB_INSTALL/.build-stamp" 2>/dev/null)" = "$LIB_STAMP" ] || return 1
    for archive in $LIB_ARCHIVES; do
        [ -f "$LIB_DIR/$archive" ] || return 1
    done
    for header in llama.h ggml.h gguf.h; do
        [ -f "$LIB_INSTALL/include/$header" ] || return 1
    done
}

# Writes the record of a library build that stopped: $1 the stage, $2 the reason.
fail() {
    write_record failed "$1" "$2"
    echo "the library build for macOS $DEPLOYMENT_TARGET stopped at $1: $2. This is the step's stop clause: no other target is tried; the log is $LIB_LOG" >&2
    exit 1
}

lib() {
    if lib_is_built; then
        echo "the library build for macOS $DEPLOYMENT_TARGET is installed under $LIB_INSTALL"
        return
    fi
    for directory in "$LIB_BUILD" "$LIB_INSTALL"; do
        if [ -d "$directory" ]; then
            echo "$directory was built otherwise (stamp '$(cat "$LIB_INSTALL/.build-stamp" 2>/dev/null || echo none)'); removing it to configure anew"
            rm -rf "$directory"
        fi
    done
    started=$(date +%s)
    : > "$LIB_LOG"
    echo "configuring the library build for macOS $DEPLOYMENT_TARGET and the CPU target $CPU_TARGET in $LIB_BUILD (log: $LIB_LOG)"
    # shellcheck disable=SC2086
    if ! "$CMAKE" -S "$CHECKOUT" -B "$LIB_BUILD" $LIB_CONFIGURE_FLAGS >> "$LIB_LOG" 2>&1; then
        tail -40 "$LIB_LOG" >&2
        fail configure "cmake's configure exited non-zero"
    fi
    if [ -d "$LIB_BUILD/_deps" ]; then
        fail fetch "the configure populated $LIB_BUILD/_deps, and the library build fetches nothing"
    fi
    if ! require_components; then
        fail components "a component is not at the list's pin"
    fi
    echo "building in $LIB_BUILD"
    if ! "$CMAKE" --build "$LIB_BUILD" --config Release -j "$JOBS" >> "$LIB_LOG" 2>&1; then
        tail -40 "$LIB_LOG" >&2
        fail build "cmake's build exited non-zero"
    fi
    if ! "$CMAKE" --install "$LIB_BUILD" >> "$LIB_LOG" 2>&1; then
        tail -40 "$LIB_LOG" >&2
        fail install "cmake's install exited non-zero"
    fi
    for archive in $LIB_ARCHIVES; do
        if [ ! -f "$LIB_DIR/$archive" ]; then
            fail install "the install left no $LIB_DIR/$archive, which the list names"
        fi
    done
    if [ -e "$LIB_DIR/libllama-common.a" ] || [ -e "$LIB_BUILD/common" ]; then
        fail build "the library build built llama.cpp's common library"
    fi
    echo "$LIB_STAMP" > "$LIB_INSTALL/.build-stamp"
    BUILD_SECONDS=$(( $(date +%s) - started ))
    BUILT=1
    echo "library build done in $BUILD_SECONDS s and installed under $LIB_INSTALL"
}

# Writes the record: $1 the status (built | failed), $2 the stage that
# failed, $3 the reason. For `built` it reads every archive's members with
# otool and every flags.make of the build tree and, when a member carries
# another minos than the deployment target or a compile line names another
# CPU target than the list's ceiling, writes a `failed` record at the stage
# `minos` or `cpu_target` instead and exits 3.
write_record() {
    mkdir -p "$RESULTS"
    session=$(date -u +%Y%m%dT%H%M%SZ)
    out="$RESULTS/$session.json"
    set +e
    ROOT="$ROOT" LIST="$LIST" CHECKOUT="$CHECKOUT" LIB_BUILD="$LIB_BUILD" LIB_INSTALL="$LIB_INSTALL" LOG="$LIB_LOG" STATUS="$1" STAGE="${2:-}" REASON="${3:-}" TAG="$TAG" COMMIT="$COMMIT" DEPLOYMENT_TARGET="$DEPLOYMENT_TARGET" CPU_TARGET="$CPU_TARGET" CPU_TARGET_FLAGS="$CPU_TARGET_FLAGS" CONFIGURE_FLAGS="$LIB_CONFIGURE_FLAGS" BUILD_SECONDS="$BUILD_SECONDS" CMAKE="$CMAKE" OUT="$out.partial" python3 -B -I - <<'EOF'
import datetime, hashlib, json, os, re, shlex, subprocess, sys

root = os.environ["ROOT"]
checkout = os.environ["CHECKOUT"]
install = os.environ["LIB_INSTALL"]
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
    for directory, _, files in os.walk(install):
        for file in sorted(files):
            if file.endswith((".a", ".dylib")):
                path = os.path.join(directory, file)
                members = members_minos(path)
                found.append({"name": file, "path": relative(path), "bytes": os.stat(path).st_size, "sha256": sha256(path), "minos": sorted({str(member["minos"]) for member in members}), "members": members})
    return sorted(found, key=lambda entry: entry["path"])

def headers():
    directory = os.path.join(install, "include")
    if not os.path.isdir(directory):
        return []
    return [{"name": file, "path": relative(os.path.join(directory, file)), "sha256": sha256(os.path.join(directory, file))} for file in sorted(os.listdir(directory)) if file.endswith(".h")]

def components():
    data = json.load(open(os.environ["LIST"], encoding="utf-8"))
    project = next(project for project in data["projects"] if project["name"] == "llama.cpp")
    entries = []
    for component in project.get("components", []):
        tree = os.path.join(root, component["checkout"])
        found = subprocess.run(["git", "-C", tree, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip() or None
        unchanged = subprocess.run(["git", "-C", tree, "diff", "--quiet", "HEAD", "--", *component["files"]]).returncode == 0
        entries.append({"name": component["name"], "version": component["version"], "licence": component["licence"], "commit": component["commit"], "found": found, "files": component["files"], "unchanged": unchanged, "compiled_into": component["compiled_into"]})
    return entries

def embedded_shader_library(libmetal):
    """The kinds of shader source the embedded-library build assembled into
    libggml-metal.a: its defined _ggml_metallib_<kind>_start symbols."""
    kinds = set()
    for line in run("nm", "-g", "--defined-only", libmetal).splitlines():
        match = re.search(r" _ggml_metallib_(\w+)_start$", line)
        if match:
            kinds.add(match.group(1))
    return sorted(kinds)

def log_tail(lines=40):
    try:
        with open(os.environ["LOG"], encoding="utf-8", errors="replace") as handle:
            return handle.read().splitlines()[-lines:]
    except OSError:
        return []

# An object's language is the one its build.make rule names ("Building C
# object ..."), so its flags line is `<language>_FLAGS`: ggml compiles its
# Objective-C sources as C. Assembly carries no CPU flag and takes clang's
# default; here it assembles data and no CPU code (the embedded shader
# library).
BUILDING = re.compile(r"Building (\w+) object (\S+?\.o)\b")
CPU_FLAG_PREFIXES = ("-mcpu=", "-march=", "-mtune=")

def is_native(flag):
    value = flag.split("=", 1)[1]
    return value == "native" or value.startswith("native+")

def flag_lines(path):
    """The `<LANG>_FLAGS` lines of a flags.make (and their per-architecture
    `<LANG>_FLAGSarm64` twins), by variable name, as token lists."""
    lines = {}
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            match = re.match(r"^(\w+_FLAGS\w*) = ?(.*)$", line.rstrip("\n"))
            if match:
                lines[match.group(1)] = shlex.split(match.group(2))
    return lines

def clang_feature_macros(target):
    output = subprocess.run(["/usr/bin/clang", f"-mcpu={target}", "-dM", "-E", "-"], stdin=subprocess.DEVNULL, check=True, capture_output=True, text=True).stdout
    return sorted(words[1] for words in (line.split() for line in output.splitlines()) if len(words) >= 2 and words[0] == "#define" and words[1].startswith("__ARM_FEATURE_"))

def cpu_target():
    """The CPU target the library build's compile lines name (module header):
    every flags.make under the build tree, each target's object files
    attributed to the flags line of their language, and the per-source
    flags of each target's build.make; with the reason the build is not
    admitted, or None."""
    expected = os.environ["CPU_TARGET"]
    build = os.environ["LIB_BUILD"]
    flags_files, wrong, units, native_units, default_units, target_units = [], set(), 0, [], [], 0
    for directory, _, files in sorted(os.walk(build)):
        if "flags.make" not in files:
            continue
        flags_path = os.path.join(directory, "flags.make")
        flags_files.append(relative(flags_path))
        lines = flag_lines(flags_path)
        extra, language_of = [], {}
        if "build.make" in files:
            with open(os.path.join(directory, "build.make"), encoding="utf-8", errors="replace") as handle:
                for line in handle:
                    extra.extend(token for token in line.split() if token.startswith(CPU_FLAG_PREFIXES))
                    match = BUILDING.search(line)
                    if match:
                        language_of[match.group(2)] = match.group(1)
        for name, tokens in lines.items():
            for token in tokens + extra:
                if token.startswith(CPU_FLAG_PREFIXES) and token.split("=", 1)[1] != expected:
                    wrong.add(f"{relative(flags_path)} {name}: {token}")
        for object_directory, _, object_files in os.walk(directory):
            for object_file in sorted(object_files):
                if not object_file.endswith(".o"):
                    continue
                units += 1
                unit = relative(os.path.join(object_directory, object_file))
                language = language_of.get(os.path.relpath(os.path.join(object_directory, object_file), build))
                tokens = lines.get(f"{language}_FLAGS", []) + extra
                cpu_flags = [token for token in tokens if token.startswith(CPU_FLAG_PREFIXES)]
                if any(is_native(flag) for flag in cpu_flags):
                    native_units.append(unit)
                elif not cpu_flags:
                    default_units.append({"unit": unit, "language": language})
                elif all(flag.split("=", 1)[1] == expected for flag in cpu_flags):
                    target_units += 1
    entry = {
        "target": expected,
        "admitted": json.load(open(os.environ["LIST"], encoding="utf-8"))["cpu_targets"],
        "flags": shlex.split(os.environ["CPU_TARGET_FLAGS"]),
        "ggml_native": False,
        "source": f"{len(flags_files)} flags.make files (and the per-source flags of their build.make) under {relative(build)}",
        "flags_files": flags_files,
        "compile_units": units,
        "units_naming_target": target_units,
        "native": len(native_units),
        "units_without_cpu_flag": {"count": len(default_units), "languages": sorted({str(unit["language"]) for unit in default_units})},
        "feature_macros": clang_feature_macros(expected),
    }
    reasons = []
    if native_units:
        reasons.append(f"{len(native_units)} compile units name the build machine, among them {', '.join(native_units[:5])}")
    if wrong:
        reasons.append(f"compile lines name a CPU target other than {expected}: {'; '.join(sorted(wrong)[:10])}")
    uncovered = [f"{unit['unit']} ({unit['language'] or 'no build rule found'})" for unit in default_units if unit["language"] != "ASM"]
    if uncovered:
        reasons.append(f"{len(uncovered)} compile units of CPU code name no CPU target, among them {', '.join(uncovered[:5])}")
    if units == 0:
        reasons.append(f"no compile unit was found under {relative(build)}")
    return entry, "; ".join(reasons) or None

record = {
    "schema": 2,
    "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "status": status,
    "llama_cpp": {"tag": os.environ["TAG"], "commit": os.environ["COMMIT"], "found": run("git", "-C", checkout, "rev-parse", "HEAD").strip()},
    "deployment_target": target,
    "build_dir": relative(os.environ["LIB_BUILD"]),
    "install_dir": relative(install),
    "configure": {"library": shlex.split(os.environ["CONFIGURE_FLAGS"])},
    "fetched": [],
    "fetched_note": "the library build compiles the checkout alone; FETCHCONTENT_FULLY_DISCONNECTED makes any FetchContent fail, and the script refuses a build tree with a _deps directory",
    "components": components(),
    "toolchain": {
        "clang": run("/usr/bin/clang", "--version").splitlines()[0],
        "sdk": run("xcrun", "--show-sdk-version").strip(),
        "sdk_path": run("xcrun", "--sdk", "macosx", "--show-sdk-path").strip(),
        "cmake": run(os.environ["CMAKE"], "--version").splitlines()[0],
    },
}

exit_code = 0
if status == "built":
    record["archives"] = archives()
    record["headers"] = headers()
    libmetal = os.path.join(install, "lib", "libggml-metal.a")
    record["embedded_shader_library"] = {"archive": relative(libmetal), "kinds": embedded_shader_library(libmetal)}
    seconds = os.environ["BUILD_SECONDS"]
    record["build_seconds"] = None if seconds == "null" else int(seconds)
    record["cpu_target"], cpu_reason = cpu_target()
    off_target = [f"{entry['path']}({member['member']}): {member['minos']}" for entry in record["archives"] for member in entry["members"] if member["minos"] != target]
    if off_target:
        # The script refuses a `built` record whose archives carry another minos.
        record["status"] = "failed"
        record["failure"] = {"stage": "minos", "reason": f"{len(off_target)} archive members carry a minos other than {target}", "members": off_target[:200]}
        exit_code = 3
    elif cpu_reason:
        # ... and one whose CPU code is compiled for another target than the ceiling.
        record["status"] = "failed"
        record["failure"] = {"stage": "cpu_target", "reason": cpu_reason}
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
    if [ "$code" != 0 ]; then
        # A build without a `built` record is not accepted by the next run:
        # without the stamp it is built anew and recorded then.
        rm -f "$LIB_INSTALL/.build-stamp"
    fi
    if [ "$code" != 0 ] && [ "$code" != 3 ]; then
        rm -f "$out.partial"
        echo "the record could not be written (exit $code)" >&2
        exit 1
    fi
    mv "$out.partial" "$out"
    echo "wrote $out"
    if [ "$code" = 3 ]; then
        stage=$(python3 -B -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["failure"]["stage"])' "$out")
        echo "the record is written with status failed at the stage $stage (minos: archive members carry a minos other than $DEPLOYMENT_TARGET; cpu_target: a compile line names the build machine or a CPU target other than $CPU_TARGET). This is the step's stop clause: no other target is tried" >&2
        exit 1
    fi
}

record() {
    if [ "$BUILT" = 0 ] && [ "$step" != record ]; then
        echo "the library build built nothing in this run; no record written"
        return
    fi
    if ! lib_is_built; then
        echo "$LIB_INSTALL is not built for macOS $DEPLOYMENT_TARGET; nothing to record" >&2
        exit 1
    fi
    write_record built
}

case "$step" in
    clone) clone ;;
    build) build ;;
    tools) tools ;;
    runner) runner ;;
    convert) convert ;;
    ladder) ladder ;;
    lib) clone; lib; record ;;
    record) record ;;
    all) clone; build; tools; runner; convert; ladder; lib; record ;;
    *) echo "usage: $0 [clone|build|tools|runner|convert|ladder|lib|record|all]" >&2; exit 2 ;;
esac
