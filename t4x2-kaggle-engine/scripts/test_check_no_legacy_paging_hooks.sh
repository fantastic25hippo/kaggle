#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK="$SCRIPT_DIR/check_no_legacy_paging_hooks.sh"

TMP_FIX="$(mktemp -d)"
trap 'rm -rf "$TMP_FIX"' EXIT

mkdir -p "$TMP_FIX/clean" "$TMP_FIX/dirty"
cat > "$TMP_FIX/clean/engine.cpp" <<'EOF'
// Clean target: only v1 anonymous cold pool and bounce ring.
constexpr int kRingMinMiB = 128;
constexpr int kPinnedHardCapMiB = 3072;
bool gguf_fd_closed = true;
long long gguf_post_boot_read_bytes = 0;
EOF
cat > "$TMP_FIX/clean/hooks.patch" <<'EOF'
+  /* META per-subgraph CUDA graphs; direct-exec cudaLaunchHostFunc */
+  #define T4X2_SPLIT_AXIS_1_OUTPUT 1
EOF

"$CHECK" "$TMP_FIX/clean" >/dev/null
"$CHECK" "$TMP_FIX/clean/engine.cpp" "$TMP_FIX/clean/hooks.patch" >/dev/null

for token in 'T4X2_DONTNEED' 'T4X2_POST_WARMUP_DONTNEED' 'T4X2_PINNED_STAGE' \
             'LLAMA_MOE_CACHE_DIRECT_IO' 'DIRECT_IO' '-lm mmap' '"mmap"'; do
    printf 'legacy line: %s\n' "$token" > "$TMP_FIX/dirty/engine.cpp"
    if out=$("$CHECK" "$TMP_FIX/dirty" 2>&1); then
        echo "FAIL: check_no_legacy_paging_hooks accepted $token" >&2
        exit 1
    fi
    if ! grep -q "engine.cpp:1:" <<< "$out"; then
        echo "FAIL: no file:line reported for $token" >&2
        echo "$out" >&2
        exit 1
    fi
done

echo "PASS: check_no_legacy_paging_hooks accepts clean fixtures and rejects all 7 legacy tokens"
