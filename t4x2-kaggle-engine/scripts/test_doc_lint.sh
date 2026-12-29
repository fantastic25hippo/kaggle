#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
LINT="$ROOT/t4x2-kaggle-engine/scripts/doc_lint.sh"
DESIGN="$ROOT/t4x2-kaggle-engine/DESIGN.md"

TMP_FIX="$(mktemp -d)"
trap 'rm -rf "$TMP_FIX"' EXIT

cat > "$TMP_FIX/unlabeled_capacity.md" <<'EOF'
# Negative fixture: numeric capacity row without Rule-4 label

| Cell | Accounted VRAM layout vs binding guard |
|---|---|
| **Qwen3.6 Full** | 20.61 GiB weights, 10,815 MiB/GPU |
EOF

if "$LINT" "$TMP_FIX/unlabeled_capacity.md" >/dev/null 2>&1; then
    echo "FAIL: doc_lint accepted unlabeled capacity row" >&2
    exit 1
fi

cat > "$TMP_FIX/ephemeral_citation.md" <<'EOF'
# Negative fixture: ephemeral /tmp path citation

Source: /tmp/foo.json

| Cell | Accounted VRAM layout vs binding guard |
|---|---|
| **Qwen3.6 Full** | 20.61 GiB weights (**MEASURED**) |
EOF

if "$LINT" "$TMP_FIX/ephemeral_citation.md" >/dev/null 2>&1; then
    echo "FAIL: doc_lint accepted ephemeral /tmp path citation" >&2
    exit 1
fi

"$LINT" "$DESIGN" >/dev/null
echo "PASS: doc_lint rejects both negative fixtures and accepts t4x2-kaggle-engine/DESIGN.md"
