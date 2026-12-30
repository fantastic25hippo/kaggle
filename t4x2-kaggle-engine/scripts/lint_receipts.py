#!/usr/bin/env python3
"""Fail-closed schema lint for committed T4x2 engine receipts (0-GPU).

Usage:
  lint_receipts.py [--strict-v1] [path ...]

Default: all t4x2-kaggle-engine/bench/*_receipt.json. CLI paths may be files
or directories. v1 receipts (basename run*_receipt.json, or all with
--strict-v1) obey the zero-/tmp, size, schema, teardown, and argv rules.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH = ROOT / "t4x2-kaggle-engine" / "bench"

SECRET_PATTERNS = (
    "kaggle.com/kernels",
    "token=",
    "bearer ",
    "kaggle_key",
    "kgrun.url",
    "proxy-",
    "x-xsrftoken",
)
TMP_PATH = re.compile(r"/tmp/[A-Za-z0-9_.-]")
MAX_V1_BYTES = 32768
MAX_ARGV_CHARS = 512


def is_v1(path: Path, strict_all: bool) -> bool:
    return strict_all or path.name.startswith("run") and path.name.endswith("_receipt.json")


def walk_values(obj, path=""):
    if isinstance(obj, dict):
        for key, val in obj.items():
            yield from walk_values(val, f"{path}/{key}")
    elif isinstance(obj, list):
        for val in obj:
            yield from walk_values(val, path)
    else:
        yield path, obj


def check(path: Path, strict_all: bool, errors: list) -> None:
    try:
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        data = json.loads(text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        errors.append(f"{path.name}: invalid JSON/text: {exc}")
        return
    if not isinstance(data, dict):
        errors.append(f"{path.name}: root must be a JSON object")
        return

    lowered = text.lower()
    for pat in SECRET_PATTERNS:
        if pat in lowered:
            errors.append(f"{path.name}: forbidden secret/URL pattern {pat!r}")

    v1 = is_v1(path, strict_all)
    if not v1:
        return

    hit = TMP_PATH.search(text)
    if hit:
        idx = hit.start()
        errors.append(f"{path.name}: forbidden /tmp/ path: {text[idx:idx + 60].split(chr(34))[0]!r}")
    if len(raw) > MAX_V1_BYTES:
        errors.append(f"{path.name}: size {len(raw)} > {MAX_V1_BYTES} bytes")
    for key in ("schema", "evidence_label"):
        if not data.get(key):
            errors.append(f"{path.name}: missing required v1 field {key!r}")
    if data.get("teardown_vram_mib") != [0, 0]:
        errors.append(f"{path.name}: teardown_vram_mib != [0, 0]")
    for val_path, val in walk_values(data):
        if isinstance(val, str) and ("argv" in val_path.lower() or "command" in val_path.lower()):
            if len(val) > MAX_ARGV_CHARS:
                errors.append(f"{path.name}: argv/command {val_path} exceeds {MAX_ARGV_CHARS} chars")


def main(argv: list) -> int:
    strict_all = "--strict-v1" in argv
    args = [a for a in argv[1:] if a != "--strict-v1"]
    paths = []
    for arg in args:
        p = Path(arg).resolve()
        if p.is_dir():
            paths.extend(sorted(p.glob("*_receipt.json")))
        elif p.is_file():
            paths.append(p)
        else:
            print(f"lint_receipts: missing path: {p}", file=sys.stderr)
            return 1
    if not paths:
        paths = sorted(BENCH.glob("*_receipt.json"))
    if not paths:
        print("lint_receipts: FAIL: no receipts found", file=sys.stderr)
        return 1
    errors = []
    for p in paths:
        check(p, strict_all, errors)
    if errors:
        for err in errors:
            print(f"lint_receipts: {err}", file=sys.stderr)
        return 1
    print(f"lint_receipts: PASS ({len(paths)} receipts)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
