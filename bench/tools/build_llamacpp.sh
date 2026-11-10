#!/bin/sh
# llama.cpp for the measurement harness (plan step 14): clone the pinned
# release into bench/vendor/llama.cpp, build it in release mode with Metal,
# build the runner bench/llamacpp into build/llamacpp/, and convert the
# encoder originals under models/ with the project's own converter at that
# commit into bench/vendor/gguf/. Nothing is installed outside the tree, and
# every step is skipped when its result is already there.
#
#   bench/tools/build_llamacpp.sh            every step
#   bench/tools/build_llamacpp.sh clone      one step: clone | build | runner | convert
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
# The conversion. For every encoder model of bench/models.toml that the
# adapter does not list under CANNOT_RUN, the converter writes one file per
# output type (f16 and f32) to bench/vendor/gguf/<dir>-<outtype>.gguf. Where
# the publisher's tokenizer.json carries a Sequence normalizer (a precompiled
# character map followed by a Replace step, as bge-m3 and its zero-shot
# variant do), the converter at this commit reads neither it nor the
# sentencepiece.bpe.model the manifest leaves out (conversion/bert.py,
# _xlmroberta_set_vocab); the script then stages the model under
# bench/vendor/gguf/staging/<dir>/ with every file linked and a tokenizer.json
# whose normalizer is the precompiled map alone, and converts from there. The
# dropped Replace step collapses runs of spaces, which llama.cpp's tokenizer
# handles by the file's remove_extra_whitespaces flag.
set -eu

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
REPOSITORY=https://github.com/ggml-org/llama.cpp.git
TAG=v0.9.0
COMMIT=cd959bae99ff4bed22bef2604f45241c09bbb8c8
CHECKOUT="$ROOT/bench/vendor/llama.cpp"
INSTALL="$CHECKOUT/install"
RUNNER_BUILD="$ROOT/build/llamacpp"
GGUF="$ROOT/bench/vendor/gguf"
CMAKE=${CMAKE:-/opt/homebrew/bin/cmake}
PYTHON="$ROOT/bench/.venv/bin/python"
JOBS=${JOBS:-$(sysctl -n hw.ncpu)}

step=${1:-all}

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
    echo "building llama.cpp (release, Metal, static libraries) in $CHECKOUT/build"
    "$CMAKE" -S "$CHECKOUT" -B "$CHECKOUT/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_BUILD_IS_DEV=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_COMMON=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CURL=OFF "-DCMAKE_INSTALL_PREFIX=$INSTALL"
    "$CMAKE" --build "$CHECKOUT/build" --config Release -j "$JOBS"
    "$CMAKE" --install "$CHECKOUT/build"
    echo "$COMMIT" > "$INSTALL/.commit"
    echo "installed under $INSTALL"
}

runner() {
    echo "building the runner into $RUNNER_BUILD"
    "$CMAKE" -S "$ROOT/bench/llamacpp" -B "$RUNNER_BUILD" -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=/usr/bin/clang -DCMAKE_CXX_COMPILER=/usr/bin/clang++ "-DLLAMACPP_SOURCE_DIR=$CHECKOUT" "-DLLAMACPP_INSTALL_DIR=$INSTALL"
    "$CMAKE" --build "$RUNNER_BUILD" -j "$JOBS"
}

# The directory names of the encoder models the project can run, from the
# manifest and the adapter's own list of what it cannot.
convertible() {
    (cd "$ROOT" && python3 -B -c "from bench.harness import manifest as m; from bench.harness.adapters import llamacpp as a; print('\n'.join(x['dir'] for x in m.load('bench/models.toml').models if m.part_of(x) == m.PART_ENCODERS and x['name'] not in a.CANNOT_RUN))")
}

# Stage a model whose tokenizer.json the converter cannot read as it stands;
# print the directory to convert from, the original where no staging is needed.
stage() {
    dir=$1
    source="$ROOT/models/$dir"
    staged="$GGUF/staging/$dir"
    if python3 -B -c "import json, sys; n = json.load(open(sys.argv[1], encoding='utf-8')).get('normalizer') or {}; sys.exit(0 if n.get('type') == 'Sequence' and n.get('normalizers', [{}])[0].get('type') == 'Precompiled' else 1)" "$source/tokenizer.json"; then
        rm -rf "$staged"
        mkdir -p "$staged"
        for file in "$source"/*; do
            name=$(basename "$file")
            if [ "$name" != "tokenizer.json" ]; then ln -s "$file" "$staged/$name"; fi
        done
        python3 -B -c "import json, sys; t = json.load(open(sys.argv[1], encoding='utf-8')); t['normalizer'] = t['normalizer']['normalizers'][0]; json.dump(t, open(sys.argv[2], 'w', encoding='utf-8'), ensure_ascii=False)" "$source/tokenizer.json" "$staged/tokenizer.json"
        echo "$dir: staged under $staged with the normalizer reduced to its precompiled map" >&2
        echo "$staged"
    else
        echo "$source"
    fi
}

convert() {
    if [ ! -x "$PYTHON" ]; then
        echo "$PYTHON is missing; run make venv first" >&2
        exit 1
    fi
    mkdir -p "$GGUF"
    for dir in $(convertible); do
        from=""
        for outtype in f16 f32; do
            out="$GGUF/$dir-$outtype.gguf"
            if [ -s "$out" ]; then
                echo "$dir $outtype: $out exists ($(stat -f %z "$out") bytes)"
                continue
            fi
            if [ -z "$from" ]; then from=$(stage "$dir"); fi
            echo "$dir $outtype: converting from $from"
            rm -f "$out.partial"
            (cd "$ROOT" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$PYTHON" -B "$CHECKOUT/convert_hf_to_gguf.py" "$from" --outtype "$outtype" --outfile "$out.partial")
            mv "$out.partial" "$out"
            echo "$dir $outtype: wrote $out ($(stat -f %z "$out") bytes)"
        done
    done
    echo "converted files under $GGUF: $(du -sh "$GGUF" | cut -f1)"
}

case "$step" in
    clone) clone ;;
    build) build ;;
    runner) runner ;;
    convert) convert ;;
    all) clone; build; runner; convert ;;
    *) echo "usage: $0 [clone|build|runner|convert|all]" >&2; exit 2 ;;
esac
