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
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_e2e as VE  # noqa: E402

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


def _median(vals):
    vals = [float(v) for v in (vals or []) if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


def _pp_tok_s(thr: dict, *keys):
    for k in keys:
        v = thr.get(k)
        if isinstance(v, dict):
            return v.get("tok_s")
        if isinstance(v, (int, float)):
            return v
    return None


def normalize_committed_v1_receipt(data: dict, cell: str = "full_cell"):
    """Map a committed Run 3/4 receipt cell onto verify_e2e.evaluate_receipt_ok's
    input shape HONESTLY: missing/unmeasured fields stay missing (never faked),
    so each clause fails exactly where the live binary did not measure it."""
    schema = str(data.get("schema", ""))
    profile = "phase2" if "run3" in schema else "phase3" if "run4" in schema else None
    c = data.get(cell) if isinstance(data.get(cell), dict) else {}
    mode = "cap" if cell.startswith("cap") else "full"
    prompts = []
    for p in ((c.get("parity") or {}).get("prompts") or []):
        n = int(p.get("match_prefix64") or 0)
        prompts.append({
            "id": p.get("id"),
            # dummy matching IDs so len<256 fails clause 1 honestly (64 measured, 256 required)
            "expected_token_ids": [0] * n,
            "actual_token_ids": [0] * n,
            "margins": [p.get("margin_at_first_diff_top1_top2")] * n,
            "first_diff": p.get("first_diff"),
            "max_abs_chosen_logprob_diff": p.get("max_abs_lp_diff_prefix64"),
            # logprob_ok intentionally omitted (fail-closed)
        })
    obs = c.get("obs_final") or {}
    cg = c.get("cgroup") or {}
    thr = c.get("throughput") or c.get("throughput_from_server_slot_logs") or {}
    decode_med = _median(thr.get("decode256_tok_s"))
    peak = c.get("peak_vram_mib") if isinstance(c.get("peak_vram_mib"), dict) else {}
    rec = {
        "mode": mode,
        "parity": {"prompts": prompts, "pass": False, "failures": []},
        "gguf_fd_closed": bool(c.get("gguf_fd_closed")),
        "gguf_post_boot_read_bytes": c.get("gguf_post_boot_read_bytes"),
        "rchar_delta": c.get("rchar_delta_post_workload"),
        "cgroup": {
            "oom_kill": cg.get("oom_kill_delta"),
            "anon_mib": (cg["anon_bytes"] / 1048576 if isinstance(cg.get("anon_bytes"), (int, float)) else None),
            "file_mib": (cg["file_bytes"] / 1048576 if isinstance(cg.get("file_bytes"), (int, float)) else None),
            "memory_peak_mib": (cg["memory_peak_bytes"] / 1048576 if isinstance(cg.get("memory_peak_bytes"), (int, float)) else None),
        },
        "vram_peak_mib": [peak.get("gpu0"), peak.get("gpu1")],
        # ledger_mib omitted: Run 3/4 live logs did not emit full ledger closure (clause 4 fails honestly)
        "pinned_mib": c.get("pinned_mib"),
        "teardown_vram_mib": c.get("teardown_vram_mib"),
        "meta_split1_syncs": obs.get("sync_counter"),
        # host_call_overhead_* omitted: not measured in standalone server receipts (clause 7 fails honestly)
        "counters_wired": False,
        "moe_telemetry": {
            "sync_counter": obs.get("sync_counter"),
            "graph_recapture_count": obs.get("graph_recapture_count"),
            "spilled_expert_cpu_fallback_count": obs.get("spilled_expert_cpu_fallback_count"),
            "hot_eviction_on_miss_count": obs.get("hot_eviction_on_miss_count"),
            "exposed_h2d_ms": obs.get("exposed_h2d_ms"),
            "counters_wired": False,
        },
        "throughput": {
            "full_decode_tok_s": decode_med if mode == "full" else None,
            "cap20_decode_tok_s": decode_med if mode == "cap" else None,
            "decode_tok_s": decode_med,
            "pp256_tok_s": _pp_tok_s(thr, "pp256", "pp256_tok_s"),
            "pp1024_tok_s": _pp_tok_s(thr, "pp1024", "pp1024_tok_s"),
        },
    }
    return profile, rec


def machine_predicate_evaluation(data: dict) -> dict | None:
    profile, rec = normalize_committed_v1_receipt(data)
    if profile is None:
        return None
    hw = VE.load_hardware_config()
    ok = VE.evaluate_receipt_ok(rec, hw, profile)
    clauses = dict(rec.get("clause_results") or {})
    return {
        "ok": bool(ok),
        "profile": profile,
        "clauses_passed": sum(1 for v in clauses.values() if v),
        "clause_results": clauses,
        "failed_clauses": sorted(k for k, v in clauses.items() if not v),
    }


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

    # Machine gate: committed Run 3/4 receipts must carry the exact
    # verify_e2e.evaluate_receipt_ok() verdict (no hand-written clause claims).
    expected = machine_predicate_evaluation(data)
    if expected is not None:
        committed = data.get("machine_predicate_evaluation")
        if not isinstance(committed, dict):
            errors.append(f"{path.name}: missing machine_predicate_evaluation (run verify_e2e.evaluate_receipt_ok)")
        else:
            for key in ("ok", "profile", "clauses_passed", "clause_results", "failed_clauses"):
                if committed.get(key) != expected[key]:
                    errors.append(
                        f"{path.name}: machine_predicate_evaluation.{key}={committed.get(key)!r} "
                        f"!= evaluate_receipt_ok {expected[key]!r}")
        if "receipt_ok" in data and data.get("receipt_ok") != expected["ok"]:
            errors.append(f"{path.name}: receipt_ok={data.get('receipt_ok')!r} != evaluate_receipt_ok {expected['ok']!r}")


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
