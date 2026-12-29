#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LINT="$ROOT/t4x2-kaggle-engine/scripts/doc_lint.sh"
DESIGN="$ROOT/t4x2-kaggle-engine/DESIGN.md"
HW_CONFIG="$ROOT/configs/hardware/t4x2.json"

TMP_FIX="$(mktemp -d)"
trap 'rm -rf "$TMP_FIX"' EXIT

assert_lint_fails() {
    local label="$1"; shift
    if "$LINT" "$@" >"$TMP_FIX/out.log" 2>&1; then
        echo "FAIL: doc_lint accepted $label" >&2
        cat "$TMP_FIX/out.log" >&2
        exit 1
    fi
}

cat > "$TMP_FIX/unlabeled_capacity.md" <<'EOF'
# Negative fixture: numeric capacity row without Rule-4 label

| Cell | Accounted VRAM layout vs binding guard |
|---|---|
| **Qwen3.6 Full** | 20.61 GiB weights, 10,815 MiB/GPU |
EOF
assert_lint_fails "unlabeled capacity row" "$TMP_FIX/unlabeled_capacity.md"

cat > "$TMP_FIX/ephemeral_citation.md" <<'EOF'
# Negative fixture: ephemeral /tmp path citation

Source: /tmp/foo.json

| Cell | Accounted VRAM layout vs binding guard |
|---|---|
| **Qwen3.6 Full** | 20.61 GiB weights (**MEASURED**) |
EOF
assert_lint_fails "ephemeral /tmp path citation" "$TMP_FIX/ephemeral_citation.md"

# Over-8192B doc (same valid content plus harmless padding).
cp "$DESIGN" "$TMP_FIX/over_cap.md"
python3 - "$TMP_FIX/over_cap.md" <<'PY'
import sys
p = sys.argv[1]
with open(p, "a", encoding="utf-8") as f:
    f.write("\n" + ("x" * 900) + "\n")
PY
assert_lint_fails "over-8192B doc" "$TMP_FIX/over_cap.md"

# Each forbidden stale phrase.
for phrase in 'no-mmap' 'generic_moe' 'O_DIRECT' '13,600' '13600'; do
    cp "$DESIGN" "$TMP_FIX/stale.md"
    printf '\nSTALE: %s\n' "$phrase" >> "$TMP_FIX/stale.md"
    assert_lint_fails "stale phrase $phrase" "$TMP_FIX/stale.md"
done

# Mismatched t4x2.json constant.
python3 - "$HW_CONFIG" "$TMP_FIX/bad_t4x2.json" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
cfg["vram_per_gpu_mib"] = 15360
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(cfg, f)
PY
assert_lint_fails "mismatched t4x2.json constant" --hardware-config "$TMP_FIX/bad_t4x2.json" "$DESIGN"

# Mismatched CMake-generated header constant.
cat > "$TMP_FIX/good_header.hpp" <<'EOF'
#pragma once
#define T4X2_VRAM_PER_GPU_MIB 14911
#define T4X2_VRAM_SAFETY_HEADROOM_MIB 1024
#define T4X2_SAFETY_CEILING_MIB 13887
#define T4X2_ENGINE_CAP20_GUARD_MIB 9600
#define T4X2_RING_MIN_MIB 128
#define T4X2_PINNED_HARD_CAP_MIB 3072
EOF
sed 's/T4X2_ENGINE_CAP20_GUARD_MIB 9600/T4X2_ENGINE_CAP20_GUARD_MIB 9500/' \
    "$TMP_FIX/good_header.hpp" > "$TMP_FIX/bad_header.hpp"
assert_lint_fails "mismatched generated-header constant" \
    --generated-header "$TMP_FIX/bad_header.hpp" "$DESIGN"

# Positive checks: real DESIGN.md alone and with a matching generated header.
"$LINT" "$DESIGN" >/dev/null
"$LINT" --generated-header "$TMP_FIX/good_header.hpp" "$DESIGN" >/dev/null
echo "PASS: doc_lint rejects all negative fixtures and accepts t4x2-kaggle-engine/DESIGN.md"
