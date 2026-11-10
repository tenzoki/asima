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
#   bench/tools/build_llamacpp.sh clone      one step: clone | build | tools | runner | convert | ladder
#
# Pins: the release current on 2026-11-10 (the day step 14 ran), v0.9.0,
# commit cd959bae99ff4bed22bef2604f45241c09bbb8c8, published 2026-11-04. The
# adapter bench/harness/adapters/llamacpp.py refuses a runner built from
# another commit.
#
# Tools: cmake (CMAKE, default /opt/homebrew/bin/cmake), Apple clang
# (/usr/bin/clang), git, and the harness's Python environment bench/.venv for
# the converter, which imports torch, transformers, numpy, safetensors, gguf
# and sentencepiece, all in the lock file.
#
# The library build (step "build") is the one of step 14: static libraries,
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
REPOSITORY=https://github.com/ggml-org/llama.cpp.git
TAG=v0.9.0
COMMIT=cd959bae99ff4bed22bef2604f45241c09bbb8c8
CHECKOUT="$ROOT/bench/vendor/llama.cpp"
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

step=${1:-all}

CONFIGURE_FLAGS="-DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_IS_DEV=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF"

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
    echo "llama.cpp at $(git -C "$CHECKOUT" rev-parse HEAD); the tag $TAG resolves to $resolved"
    if [ "$resolved" != "$COMMIT" ]; then
        echo "the tag $TAG does not resolve to the pinned commit $COMMIT" >&2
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

case "$step" in
    clone) clone ;;
    build) build ;;
    tools) tools ;;
    runner) runner ;;
    convert) convert ;;
    ladder) ladder ;;
    all) clone; build; tools; runner; convert; ladder ;;
    *) echo "usage: $0 [clone|build|tools|runner|convert|ladder|all]" >&2; exit 2 ;;
esac
