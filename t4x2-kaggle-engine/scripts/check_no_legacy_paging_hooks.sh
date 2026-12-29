#!/usr/bin/env bash
# Phase-0-landed guard for Phase 3 deletion of legacy v0 paging/staging hooks.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENG="$ROOT/t4x2-kaggle-engine"

if [ "$#" -eq 0 ]; then
    set -- "$ENG/src/t4x2_engine_main.cpp" "$ENG/patches/ggml_t4x2_hooks.patch"
fi

PATTERN='T4X2_DONTNEED|T4X2_POST_WARMUP_DONTNEED|T4X2_PINNED_STAGE|LLAMA_MOE_CACHE_DIRECT_IO|DIRECT_IO|-lm[[:space:]]+mmap|"mmap"|'"'"'mmap'"'"''

status=0
checked=0
for target in "$@"; do
    if [ ! -e "$target" ]; then
        echo "check_no_legacy_paging_hooks: missing target: $target" >&2
        status=1
        continue
    fi
    if [ -f "$target" ]; then
        files=("$target")
    else
        mapfile -d '' files < <(find "$target" -type f -print0)
    fi
    for f in "${files[@]}"; do
        checked=$((checked + 1))
        if grep -HnE "$PATTERN" "$f"; then
            echo "check_no_legacy_paging_hooks: legacy v0 paging/staging hook found in $f" >&2
            status=1
        fi
    done
done

if [ "$status" -ne 0 ]; then
    exit 1
fi
echo "check_no_legacy_paging_hooks: PASS ($checked file(s))"
