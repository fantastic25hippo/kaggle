#!/usr/bin/env python3
"""Hot-set forensics analyzer for T4X2_OBS_FORENSICS JSONL dumps.

Reads the final forensics record emitted by fx_dump() in
t4x2_tp_moe_cache (patch ggml_t4x2_hooks/traps/tp stack) and computes
per-layer and aggregate routing statistics: normalized entropy, Gini,
unique experts, static prefix_0_n_hot coverage, oracle Top-n_hot
coverage, prefill-to-decode overlap, decode miss anatomy, and the
falsification gate (GO_PHASE_B vs STOP_FLAT_ROUTING).

Model-agnostic: every dimension (n_layers, n_expert_max, n_hot,
n_stage, n_cold, n_slots, per-layer n_expert) is read from the record.
Input may be a forensics JSONL file (one object per line) or captured
stderr (lines possibly prefixed with "T4X2_FORENSICS "). Fails closed
(non-zero exit) on empty, malformed-final-record, or zero-record input.
"""

import argparse
import json
import math
import sys

PCIE_GEN3_BYTES_PER_SEC = 12.34e9
DEV_FIELDS = ["calls", "zero_miss_calls", "hot_hits", "stage_hits", "misses", "miss_bytes_dev0"]
HOST_FIELDS = ["cpu_memcpy_ns", "pump_total_ns", "pump_other_ns"]
REQUIRED_TOP = ["n_layers", "n_expert_max", "n_hot", "n_stage", "n_cold", "n_slots", "hot_policy", "layers"]


class ForensicsError(ValueError):
    pass


def parse_records(text):
    """Return valid forensics records; fail closed if the final candidate
    line is malformed or no valid record exists."""
    candidates = []
    for line in text.splitlines():
        if "{" in line:
            candidates.append(line)
    if not candidates:
        raise ForensicsError("zero forensics records (no JSON lines found)")
    records = []
    last_ok = False
    for idx, line in enumerate(candidates):
        is_last = idx == len(candidates) - 1
        try:
            obj = json.loads(line[line.find("{"):])
        except (ValueError, TypeError):
            if is_last:
                raise ForensicsError("malformed final forensics record")
            continue
        if isinstance(obj, dict) and obj.get("event") == "t4x2_forensics":
            records.append(obj)
            last_ok = True
        elif is_last:
            raise ForensicsError("final JSON line is not a t4x2_forensics record")
    if not records or not last_ok:
        raise ForensicsError("zero valid forensics records")
    return records


def load_record(text):
    rec = parse_records(text)[-1]
    for key in REQUIRED_TOP:
        if key not in rec:
            raise ForensicsError(f"forensics record missing required key: {key}")
    if not isinstance(rec["layers"], list) or not rec["layers"]:
        raise ForensicsError("forensics record has no layers")
    for layer in rec["layers"]:
        for key in ("il", "n_expert", "tg", "pp", "tg_hist", "pp_hist"):
            if key not in layer:
                raise ForensicsError(f"layer missing required key: {key}")
    return rec


def dense(hist_sparse, n):
    out = [0] * n
    if isinstance(hist_sparse, dict):
        for k, v in hist_sparse.items():
            try:
                e = int(k)
                c = int(v)
            except (TypeError, ValueError):
                continue
            if 0 <= e < n and c > 0:
                out[e] += c
    return out


def entropy_norm(counts):
    total = sum(counts)
    n = len(counts)
    if total <= 0 or n <= 1:
        return 0.0
    h = 0.0
    for c in counts:
        if c > 0:
            p = c / total
            h -= p * math.log2(p)
    return h / math.log2(n)


def gini(counts):
    total = sum(counts)
    n = len(counts)
    if total <= 0 or n == 0:
        return 0.0
    xs = sorted(counts)
    cum = sum((i + 1) * x for i, x in enumerate(xs))
    return (2.0 * cum) / (n * total) - (n + 1.0) / n


def coverage(counts, experts):
    total = sum(counts)
    if total <= 0:
        return 0.0
    return 100.0 * sum(counts[e] for e in experts if 0 <= e < len(counts)) / total


def topk_coverage(counts, k):
    if k <= 0:
        return 0.0
    return coverage(counts, sorted(range(len(counts)), key=lambda e: (-counts[e], e))[:k])


def ranked_coverage(demand, rank_counts, k):
    """Coverage of demand by experts ranked by rank_counts descending (tie: lower id first)."""
    if k <= 0:
        return 0.0
    order = sorted(range(len(demand)), key=lambda e: (-rank_counts[e], e))
    return coverage(demand, order[:k])


def analyze(rec, cap20_n_hot=None, min_gain_pct=10.0):
    n_hot = int(rec["n_hot"])
    n_expert_max = int(rec["n_expert_max"])
    layers_out = []
    agg = {}
    for phase in ("tg", "pp"):
        agg[phase] = {
            "hist_total": 0, "prefix_cov_wsum": 0.0, "oracle_cov_wsum": 0.0,
            "entropy_wsum": 0.0, "gini_wsum": 0.0, "unique": 0,
        }
        if cap20_n_hot is not None:
            agg[phase]["oracle_cap20_wsum"] = 0.0
    seen_num = 0
    seen_den = 0
    pp_ranked_num = 0.0
    pp_ranked_cap_num = 0.0
    tg_miss = {"hot_hits": 0, "stage_hits": 0, "misses": 0, "miss_bytes_dev0": 0,
               "cpu_memcpy_ns": 0, "pump_total_ns": 0, "pump_other_ns": 0}
    tg_calls_layers = []

    for layer in rec["layers"]:
        ne = int(layer["n_expert"])
        tg_counts = dense(layer["tg_hist"], ne)
        pp_counts = dense(layer["pp_hist"], ne)
        hists = {"tg": tg_counts, "pp": pp_counts}
        entry = {"il": int(layer["il"]), "n_expert": ne}
        for phase in ("tg", "pp"):
            counts = hists[phase]
            total = sum(counts)
            ent = entropy_norm(counts)
            gin = gini(counts)
            uniq = sum(1 for c in counts if c > 0)
            pref = coverage(counts, range(min(n_hot, ne)))
            orac = topk_coverage(counts, n_hot)
            entry[phase] = {
                "total_selections": total,
                "entropy_norm": ent,
                "gini": gin,
                "unique_experts": uniq,
                "prefix_coverage_pct": pref,
                "oracle_topnhot_coverage_pct": orac,
            }
            if cap20_n_hot is not None:
                entry[phase]["oracle_topn_cap20_coverage_pct"] = topk_coverage(counts, int(cap20_n_hot))
            a = agg[phase]
            a["hist_total"] += total
            a["prefix_cov_wsum"] += pref * total
            a["oracle_cov_wsum"] += orac * total
            if cap20_n_hot is not None:
                a["oracle_cap20_wsum"] += entry[phase]["oracle_topn_cap20_coverage_pct"] * total
            a["entropy_wsum"] += ent * total
            a["gini_wsum"] += gin * total
            a["unique"] += uniq
        # prefill->decode overlap (tg demand vs pp presence / pp ranking)
        tg_total_layer = sum(tg_counts)
        seen_num += sum(c for e, c in enumerate(tg_counts) if pp_counts[e] > 0)
        seen_den += tg_total_layer
        pp_ranked_num += (ranked_coverage(tg_counts, pp_counts, n_hot) / 100.0) * tg_total_layer
        if cap20_n_hot is not None:
            pp_ranked_cap_num += (ranked_coverage(tg_counts, pp_counts, int(cap20_n_hot)) / 100.0) * tg_total_layer
        # decode miss anatomy (tg counters)
        tgc = layer["tg"]
        for f in ("hot_hits", "stage_hits", "misses", "miss_bytes_dev0"):
            tg_miss[f] += int(tgc.get(f, 0))
        tg_miss["cpu_memcpy_ns"] += int(tgc.get("cpu_memcpy_ns", 0))
        tg_miss["pump_total_ns"] += int(tgc.get("pump_total_ns", 0))
        tg_miss["pump_other_ns"] += int(tgc.get("pump_other_ns", 0))
        calls = int(tgc.get("calls", 0))
        if calls > 0:
            tg_calls_layers.append(calls)
        layers_out.append(entry)

    def wavg(wsum, total):
        return wsum / total if total > 0 else 0.0

    summary = {}
    for phase in ("tg", "pp"):
        a = agg[phase]
        tot = a["hist_total"]
        s = {
            "total_selections": tot,
            "entropy_norm": wavg(a["entropy_wsum"], tot),
            "gini": wavg(a["gini_wsum"], tot),
            "unique_experts": a["unique"],
            "prefix_coverage_pct": wavg(a["prefix_cov_wsum"], tot),
            "oracle_topnhot_coverage_pct": wavg(a["oracle_cov_wsum"], tot),
        }
        if cap20_n_hot is not None:
            s["oracle_topn_cap20_coverage_pct"] = wavg(a["oracle_cap20_wsum"], tot)
        summary[phase] = s

    prefix_tg = summary["tg"]["prefix_coverage_pct"]
    oracle_tg = summary["tg"]["oracle_topnhot_coverage_pct"]
    gain_oracle = oracle_tg - prefix_tg
    pp_ranked_cov = (100.0 * pp_ranked_num / seen_den) if seen_den > 0 else 0.0
    gain_pp = pp_ranked_cov - prefix_tg
    pp_ranked_cap = None
    if cap20_n_hot is not None:
        pp_ranked_cap = (100.0 * pp_ranked_cap_num / seen_den) if seen_den > 0 else 0.0

    tokens_est = (sum(tg_calls_layers) / len(tg_calls_layers)) if tg_calls_layers else 0.0
    miss_bytes = tg_miss["miss_bytes_dev0"]
    anatomy = {
        "hot_hits": tg_miss["hot_hits"],
        "stage_hits": tg_miss["stage_hits"],
        "misses": tg_miss["misses"],
        "miss_bytes_dev0": miss_bytes,
        "miss_bytes_dual_gpu_2x": 2 * miss_bytes,
        "tokens_est_mean_tg_calls_per_layer": tokens_est,
        "cold_misses_per_token": (tg_miss["misses"] / tokens_est) if tokens_est > 0 else 0.0,
        "misses_per_layer": tg_miss["misses"] / len(layers_out) if layers_out else 0.0,
        "cpu_memcpy_ms": tg_miss["cpu_memcpy_ns"] / 1e6,
        "pump_total_ms": tg_miss["pump_total_ns"] / 1e6,
        "pump_other_ms": tg_miss["pump_other_ns"] / 1e6,
        "pcie_nominal_ms_dev0": miss_bytes / PCIE_GEN3_BYTES_PER_SEC * 1000.0,
        "pcie_nominal_ms_dual_gpu_total": 2 * miss_bytes / PCIE_GEN3_BYTES_PER_SEC * 1000.0,
    }

    verdict = "GO_PHASE_B" if max(gain_oracle, gain_pp) >= min_gain_pct else "STOP_FLAT_ROUTING"
    return {
        "event": "t4x2_forensics_analysis",
        "hot_policy": rec.get("hot_policy"),
        "n_layers": int(rec["n_layers"]),
        "n_expert_max": n_expert_max,
        "n_hot": n_hot,
        "n_stage": int(rec["n_stage"]),
        "n_cold": int(rec["n_cold"]),
        "n_slots": int(rec["n_slots"]),
        "cap20_n_hot": cap20_n_hot,
        "min_gain_pct": min_gain_pct,
        "boot": rec.get("boot", {}),
        "tg": summary["tg"],
        "pp": summary["pp"],
        "overlap": {
            "tg_selections_seen_in_pp_pct": (100.0 * seen_num / seen_den) if seen_den > 0 else 0.0,
            "pp_ranked_topnhot_tg_coverage_pct": pp_ranked_cov,
            "pp_ranked_topn_cap20_tg_coverage_pct": pp_ranked_cap,
        },
        "gains_pct_points": {
            "oracle_minus_prefix_tg": gain_oracle,
            "pp_ranked_minus_prefix_tg": gain_pp,
        },
        "decode_miss_anatomy": anatomy,
        "layers": layers_out,
        "verdict": verdict,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="Analyze T4X2_OBS_FORENSICS JSONL dumps.")
    ap.add_argument("path", nargs="?", default="-", help="forensics JSONL path (default: stdin via '-')")
    ap.add_argument("--cap20-n-hot", type=int, default=None, help="optional Cap20 hot-slot budget for oracle/pp-ranked coverage")
    ap.add_argument("--min-gain-pct", type=float, default=10.0, help="falsification gate threshold in percentage points (default 10.0)")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of the human summary")
    args = ap.parse_args(argv)
    try:
        text = sys.stdin.read() if args.path == "-" else open(args.path, "r", encoding="utf-8").read()
        rec = load_record(text)
        result = analyze(rec, cap20_n_hot=args.cap20_n_hot, min_gain_pct=args.min_gain_pct)
    except (ForensicsError, OSError, ValueError, KeyError, TypeError) as e:
        print(f"analyze_forensics: ERROR: {e}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(result, indent=1, sort_keys=True))
    else:
        ov = result["overlap"]
        an = result["decode_miss_anatomy"]
        print(f"layers={result['n_layers']} n_expert_max={result['n_expert_max']} n_hot={result['n_hot']} n_stage={result['n_stage']} n_cold={result['n_cold']} n_slots={result['n_slots']} hot_policy={result['hot_policy']}")
        for ph in ("tg", "pp"):
            s = result[ph]
            print(f"{ph}: selections={s['total_selections']} entropy_norm={s['entropy_norm']:.4f} gini={s['gini']:.4f} unique={s['unique_experts']} prefix_cov={s['prefix_coverage_pct']:.2f}% oracle_topn={s['oracle_topnhot_coverage_pct']:.2f}%")
        print(f"overlap seen_in_pp={ov['tg_selections_seen_in_pp_pct']:.2f}% pp_ranked_topnhot_tg_cov={ov['pp_ranked_topnhot_tg_coverage_pct']:.2f}%")
        print(f"gains(pp): oracle-prefix={result['gains_pct_points']['oracle_minus_prefix_tg']:.2f}pp pp_ranked-prefix={result['gains_pct_points']['pp_ranked_minus_prefix_tg']:.2f}pp (threshold {result['min_gain_pct']}pp)")
        print(f"decode misses: hot={an['hot_hits']} stage={an['stage_hits']} misses={an['misses']} misses/tok={an['cold_misses_per_token']:.4f} misses/layer={an['misses_per_layer']:.1f} miss_bytes_dev0={an['miss_bytes_dev0']} dual2x={an['miss_bytes_dual_gpu_2x']} cpu_memcpy={an['cpu_memcpy_ms']:.3f}ms pump_total={an['pump_total_ms']:.3f}ms pump_other={an['pump_other_ms']:.3f}ms pcie_nominal_dev0={an['pcie_nominal_ms_dev0']:.3f}ms dual={an['pcie_nominal_ms_dual_gpu_total']:.3f}ms")
        print(f"VERDICT {result['verdict']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
