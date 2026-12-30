#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
ENG="$ROOT/t4x2-kaggle-engine"

usage() {
    echo "usage: $0 [--hardware-config <path>] [--generated-header <path>] [<doc_path>]" >&2
}

DOC=""
HW_CONFIG="$ROOT/configs/hardware/t4x2.json"
GEN_HEADER=""
while [ "$#" -gt 0 ]; do
    case "$1" in
        --hardware-config)
            [ "$#" -ge 2 ] || { usage; exit 2; }
            HW_CONFIG="$2"; shift 2 ;;
        --generated-header)
            [ "$#" -ge 2 ] || { usage; exit 2; }
            GEN_HEADER="$2"; shift 2 ;;
        *)
            [ -z "$DOC" ] || { usage; exit 2; }
            DOC="$1"; shift ;;
    esac
done

if [ -z "$DOC" ]; then
    DOC="$ENG/DESIGN.md"
fi
if [ -z "$GEN_HEADER" ] && [ -f "$ENG/build/runtime/t4x2_hardware_config.hpp" ]; then
    GEN_HEADER="$ENG/build/runtime/t4x2_hardware_config.hpp"
fi

if [ ! -f "$DOC" ]; then
    echo "doc_lint: missing doc: $DOC" >&2
    exit 2
fi
if [ ! -f "$HW_CONFIG" ]; then
    echo "doc_lint: missing hardware config: $HW_CONFIG" >&2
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

# 4) DESIGN.md byte cap, stale-phrase ban, and single-source numeric parity.
if python3 - "$DOC" "$HW_CONFIG" "$GEN_HEADER" <<'PY'
import json
import os
import re
import sys

doc_path, hw_path, header_path = sys.argv[1], sys.argv[2], sys.argv[3]
text = open(doc_path, encoding="utf-8").read()
ok = True

def fail(msg):
    global ok
    ok = False
    print("doc_lint: " + msg, file=sys.stderr)

# 4a) Byte cap <= 8192 B.
size = os.path.getsize(doc_path)
if size > 8192:
    fail(f"DESIGN.md byte cap exceeded: {size} > 8192 bytes")

# 4b) Forbidden stale phrases.
for phrase in ("no-mmap", "generic_moe", "O_DIRECT", "13,600", "13600"):
    if phrase.lower() in text.lower():
        fail(f"forbidden stale phrase {phrase!r} in {doc_path}")

# 4c) Exact numeric parity with configs/hardware/t4x2.json.
hw = json.load(open(hw_path, encoding="utf-8"))
expected = {
    "vram_per_gpu_mib": int(hw["vram_per_gpu_mib"]),
    "vram_safety_headroom_mib": int(hw["vram_safety_headroom_mib"]),
    "safety_ceiling_mib": int(hw["vram_per_gpu_mib"]) - int(hw["vram_safety_headroom_mib"]),
    "engine_cap20_guard_mib": int(hw["engine_cap20_guard_mib"]),
    "ring_min_mib": int(hw["ring_min_mib"]),
    "pinned_hard_cap_mib": int(hw["pinned_hard_cap_mib"]),
}
locked = {
    "vram_per_gpu_mib": 14911,
    "vram_safety_headroom_mib": 1024,
    "safety_ceiling_mib": 13887,
    "engine_cap20_guard_mib": 9600,
    "ring_min_mib": 128,
    "pinned_hard_cap_mib": 3072,
}
for key, val in locked.items():
    if expected[key] != val:
        fail(f"{hw_path}: {key}={expected[key]} != locked {val}")

def has_number(value):
    plain = str(value)
    comma = f"{value:,}"
    return bool(re.search(r'(?<!\d)(' + re.escape(plain) + '|' + re.escape(comma) + r')(?!\d)', text))

for key in ("vram_per_gpu_mib", "safety_ceiling_mib", "engine_cap20_guard_mib",
            "ring_min_mib", "pinned_hard_cap_mib"):
    if not has_number(expected[key]):
        fail(f"{doc_path}: missing locked {key}={expected[key]} from {hw_path}")

# 4d) Optional parity against CMake-generated t4x2_hardware_config.hpp.
if header_path:
    if not os.path.isfile(header_path):
        fail(f"missing generated hardware header: {header_path}")
    else:
        header = open(header_path, encoding="utf-8").read()
        assigns = {}
        for m in re.finditer(r'(?:#\s*define\s+|constexpr\s+[A-Za-z0-9_:]+\s+|static\s+const\s+int\s+)([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\s)\s*(\d+)\s*;?', header):
            assigns[m.group(1).upper()] = int(m.group(2))
        for key, val in expected.items():
            sym = key.upper()
            found = [(name, assigns[name]) for name in assigns if name == sym or name.endswith("_" + sym)]
            if not found:
                fail(f"{header_path}: missing constant for {key}")
            for name, got in found:
                if got != val:
                    fail(f"{header_path}: {name}={got} != {key}={val} from {hw_path}")

sys.exit(0 if ok else 1)
PY
then
    :
else
    status=1
fi

if [ "$status" -ne 0 ]; then
    exit 1
fi
echo "doc_lint: PASS ($DOC)"
