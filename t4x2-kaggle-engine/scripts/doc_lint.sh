#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENG="$ROOT/t4x2-kaggle-engine"

if [ "$#" -eq 0 ]; then
    set -- "$ENG/DESIGN.md"
fi
if [ "$#" -ne 1 ]; then
    echo "usage: $0 <doc_path>" >&2
    exit 2
fi

DOC="$1"

if [ ! -f "$DOC" ]; then
    echo "doc_lint: missing doc: $DOC" >&2
    exit 2
fi

status=0

# 1) Zero ephemeral /tmp/<path> citations (bare prose mentions of /tmp are allowed).
if grep -nE '/tmp/[A-Za-z0-9_.-]' "$DOC"; then
    echo "doc_lint: ephemeral /tmp/ path citation found in $DOC" >&2
    status=1
fi

# 2) Every numeric data row in the Capacity table must carry a Rule-4 label.
if python3 - "$DOC" <<'PY'
import re
import sys

path = sys.argv[1]
lines = open(path, encoding="utf-8").read().splitlines()
in_capacity = False
checked = 0
missing = []
for lineno, line in enumerate(lines, 1):
    if re.match(r'^\|\s*Cell\s*\|\s*Accounted VRAM layout', line):
        in_capacity = True
        continue
    if in_capacity:
        if not line.strip().startswith('|'):
            break
        if re.match(r'^\|\s*-+', line):
            continue
        if line.startswith('| Cell '):
            continue
        checked += 1
        if not re.search(r'\b(MEASURED|DOCUMENTED|DERIVED|ESTIMATE|GAP)\b', line):
            missing.append((lineno, line))
if missing:
    for lineno, line in missing:
        print(f"doc_lint: capacity row missing Rule-4 label at line {lineno}: {line}", file=sys.stderr)
    sys.exit(1)
if checked == 0:
    print("doc_lint: capacity table not found", file=sys.stderr)
    sys.exit(1)
sys.exit(0)
PY
then
    :
else
    status=1
fi

# 3) Referenced repo paths must exist on disk.
shopt -s nullglob
oracle_files=("$ENG"/oracles/*.json)
shopt -u nullglob
if [ "${#oracle_files[@]}" -eq 0 ]; then
    echo "doc_lint: missing referenced repo path: t4x2-kaggle-engine/oracles/*.json" >&2
    status=1
fi
if [ ! -f "$ENG/scripts/doc_lint.sh" ]; then
    echo "doc_lint: missing referenced repo path: t4x2-kaggle-engine/scripts/doc_lint.sh" >&2
    status=1
fi

if [ "$status" -ne 0 ]; then
    exit 1
fi
echo "doc_lint: PASS ($DOC)"
