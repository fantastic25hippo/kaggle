#!/usr/bin/env bash
# CPU-only nvcc sm_75 compile gate for patched llama.cpp translation units.
#
# Clones (or reuses a cached) llama.cpp checkout at the pinned commit from
# configs/engines/llamacpp-t4-7635c1fd.json, applies the three t4x2 patches
# in dependency order, configures CMake with -DGGML_CUDA=ON,
# -DCMAKE_CUDA_ARCHITECTURES=75, -DGGML_NATIVE=OFF, and explicit
# /usr/local/cuda/include wiring matching internal/build/compile.go, then
# compiles every patched .cu and .cpp translation unit to .o object files.
#
# Requires zero physical GPUs and zero Kaggle T4 quota.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

ENGINE_CONFIG="${T4X2_ENGINE_CONFIG:-$REPO_ROOT/configs/engines/llamacpp-t4-7635c1fd.json}"
PATCH_DIR="${T4X2_PATCH_DIR:-$REPO_ROOT/t4x2-kaggle-engine/patches}"
REPO_URL="${T4X2_LLAMACPP_REPO_URL:-https://github.com/ggml-org/llama.cpp}"
SRC_DIR="${T4X2_LLAMACPP_SRC_DIR:-/tmp/llama.cpp-src}"
BUILD_DIR="${T4X2_LLAMACPP_BUILD_DIR:-/tmp/llama.cpp-sm75-build}"
CUDA_ROOT="${T4X2_CUDA_ROOT:-/usr/local/cuda}"
CUDA_INCLUDE_DIR="${T4X2_CUDA_INCLUDE_DIR:-$CUDA_ROOT/include}"
NVCC_BIN="${T4X2_NVCC_BIN:-$CUDA_ROOT/bin/nvcc}"
JOBS="${T4X2_COMPILE_JOBS:-$(nproc)}"

if [ -n "${T4X2_LLAMACPP_COMMIT:-}" ]; then
    COMMIT="$T4X2_LLAMACPP_COMMIT"
else
    if [ ! -f "$ENGINE_CONFIG" ]; then
        echo "error: engine config not found: $ENGINE_CONFIG" >&2
        exit 1
    fi
    if command -v jq >/dev/null 2>&1; then
        COMMIT="$(jq -r '.commit // empty' "$ENGINE_CONFIG")"
    else
        COMMIT="$(sed -n 's/^[[:space:]]*"commit"[[:space:]]*:[[:space:]]*"\([0-9a-fA-F]\{7,40\}\)".*/\1/p' "$ENGINE_CONFIG" | head -n 1)"
    fi
fi

if [ -z "$COMMIT" ]; then
    echo "error: failed to resolve pinned llama.cpp commit from $ENGINE_CONFIG" >&2
    exit 1
fi
if [ ! -x "$NVCC_BIN" ]; then
    echo "error: nvcc not found or not executable at $NVCC_BIN" >&2
    exit 1
fi
if [ ! -f "$CUDA_INCLUDE_DIR/cuda_runtime.h" ]; then
    echo "error: cuda_runtime.h not found under $CUDA_INCLUDE_DIR" >&2
    exit 1
fi

PATCHES=(
    "ggml_t4x2_hooks.patch"
    "t4x2_traps_a1_c.patch"
    "t4x2_tp_moe_cache.patch"
)
for p in "${PATCHES[@]}"; do
    if [ ! -f "$PATCH_DIR/$p" ]; then
        echo "error: required patch missing: $PATCH_DIR/$p" >&2
        exit 1
    fi
done

echo "ci_cuda_compile_check: commit=$COMMIT src=$SRC_DIR build=$BUILD_DIR"
"$NVCC_BIN" --version

if [ ! -d "$SRC_DIR/.git" ]; then
    rm -rf "$SRC_DIR"
    mkdir -p "$SRC_DIR"
    git -C "$SRC_DIR" init -q
    git -C "$SRC_DIR" remote add origin "$REPO_URL"
fi

CURRENT_HEAD="$(git -C "$SRC_DIR" rev-parse HEAD 2>/dev/null || true)"
if [ "$CURRENT_HEAD" != "$COMMIT" ]; then
    git -C "$SRC_DIR" fetch --depth 1 origin "$COMMIT"
    git -C "$SRC_DIR" checkout -q --force FETCH_HEAD
fi
git -C "$SRC_DIR" reset -q --hard "$COMMIT"
git -C "$SRC_DIR" clean -q -fdx

for p in "${PATCHES[@]}"; do
    echo "ci_cuda_compile_check: applying $p"
    git -C "$SRC_DIR" apply "$PATCH_DIR/$p"
done

# Explicit CUDA include wiring matching internal/build/compile.go:L222-L230.
export CUDA_PATH="${CUDA_PATH:-$CUDA_ROOT}"
export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-$CUDA_ROOT}"
export CPATH="${CUDA_INCLUDE_DIR}${CPATH:+:$CPATH}"

rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"
cmake -S "$SRC_DIR" -B "$BUILD_DIR" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=75 \
    -DGGML_NATIVE=OFF \
    -DCMAKE_CUDA_COMPILER="$NVCC_BIN"

PATCHED_SRCS=()
while IFS= read -r rel; do
    [ -n "$rel" ] && PATCHED_SRCS+=("$rel")
done < <(
    {
        git -C "$SRC_DIR" diff --name-only
        git -C "$SRC_DIR" ls-files --others --exclude-standard
    } | grep -E '\.(cu|cpp)$' | sort -u
)

if [ "${#PATCHED_SRCS[@]}" -eq 0 ]; then
    echo "error: no patched .cu or .cpp translation units found" >&2
    exit 1
fi

ALL_OBJS=()
while IFS= read -r obj; do
    [ -n "$obj" ] && ALL_OBJS+=("$obj")
done < <(ninja -C "$BUILD_DIR" -t targets all | awk -F: '$1 ~ /\.o$/ {print $1}')

TARGETS=()
for src in "${PATCHED_SRCS[@]}"; do
    base="$(basename "$src")"
    matched=0
    for obj in "${ALL_OBJS[@]}"; do
        if [[ "$obj" == *"/${base}.o" ]]; then
            TARGETS+=("$obj")
            matched=1
        fi
    done
    if [ "$matched" -eq 0 ]; then
        echo "error: no ninja .o target found for patched translation unit: $src" >&2
        exit 1
    fi
done

echo "ci_cuda_compile_check: compiling ${#TARGETS[@]} patched translation units for sm_75 (jobs=$JOBS)"
printf '  %s\n' "${TARGETS[@]}"
ninja -C "$BUILD_DIR" -j"$JOBS" "${TARGETS[@]}"

echo "ci_cuda_compile_check: PASS (${#TARGETS[@]} objects compiled for sm_75)"
