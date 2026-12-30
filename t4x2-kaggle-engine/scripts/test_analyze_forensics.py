#!/usr/bin/env python3
"""Unit tests for analyze_forensics.py (synthetic fx_dump-schema records)."""

import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_forensics as af  # noqa: E402


def make_layer(il, n_expert, tg_hist, pp_hist, tg_calls=100, pp_calls=10):
    def counters(hist_total):
        return {
            "calls": tg_calls,
            "zero_miss_calls": 0,
            "hot_hits": 0,
            "stage_hits": 0,
            "misses": 0,
            "miss_bytes_dev0": 0,
            "cpu_memcpy_ns": 0,
            "pump_total_ns": 0,
            "pump_other_ns": 0,
        }

    return {
        "il": il,
        "n_expert": n_expert,
        "tg": counters(sum(tg_hist.values())),
        "pp": counters(sum(pp_hist.values())),
        "tg_hist": {str(k): v for k, v in tg_hist.items()},
        "pp_hist": {str(k): v for k, v in pp_hist.items()},
    }


def make_record(layers, n_hot=2, n_expert_max=8):
    return {
        "event": "t4x2_forensics",
        "n_layers": len(layers),
        "n_expert_max": n_expert_max,
        "n_hot": n_hot,
        "n_stage": 16,
        "n_cold": n_expert_max - n_hot,
        "n_slots": 128,
        "hot_policy": "prefix_0_n_hot",
        "boot": {"load_ms": 1234, "read_bytes": 34051706464},
        "layers": layers,
        "totals": {"tg": {}, "pp": {}},
    }


def dumped(rec):
    return json.dumps(rec) + "\n"


class TestAnalyzeForensics(unittest.TestCase):
    def test_skewed_routing_go(self):
        # tg demand concentrated on cold experts 5,6 (outside prefix [0,2)).
        layers = [
            make_layer(0, 8, {5: 900, 6: 100}, {0: 10, 1: 10, 5: 10, 6: 10}),
            make_layer(1, 8, {5: 900, 6: 100}, {0: 10, 1: 10, 5: 10, 6: 10}),
        ]
        rec = af.load_record(dumped(make_record(layers)))
        res = af.analyze(rec)
        self.assertEqual(res["verdict"], "GO_PHASE_B")
        self.assertAlmostEqual(res["tg"]["prefix_coverage_pct"], 0.0, places=6)
        self.assertAlmostEqual(res["tg"]["oracle_topnhot_coverage_pct"], 100.0, places=6)
        self.assertGreaterEqual(res["gains_pct_points"]["oracle_minus_prefix_tg"], 10.0)
        # cap20 variant: top-1 oracle coverage = 90%
        res_cap = af.analyze(rec, cap20_n_hot=1)
        self.assertAlmostEqual(res_cap["tg"]["oracle_topn_cap20_coverage_pct"], 90.0, places=6)
        self.assertAlmostEqual(res_cap["overlap"]["pp_ranked_topn_cap20_tg_coverage_pct"], 0.0, places=6)

    def test_flat_uniform_routing_stop(self):
        layers = [
            make_layer(0, 8, {e: 100 for e in range(8)}, {e: 100 for e in range(8)}),
            make_layer(1, 8, {e: 100 for e in range(8)}, {e: 100 for e in range(8)}),
        ]
        rec = af.load_record(dumped(make_record(layers)))
        res = af.analyze(rec)
        self.assertEqual(res["verdict"], "STOP_FLAT_ROUTING")
        self.assertAlmostEqual(res["tg"]["entropy_norm"], 1.0, places=6)
        self.assertAlmostEqual(res["tg"]["gini"], 0.0, places=6)
        self.assertAlmostEqual(res["tg"]["prefix_coverage_pct"], 25.0, places=6)
        self.assertAlmostEqual(res["tg"]["oracle_topnhot_coverage_pct"], 25.0, places=6)

    def test_pp_disjoint_overlap_zero(self):
        layers = [
            make_layer(0, 8, {5: 80, 6: 20}, {0: 50, 1: 50}),
            make_layer(1, 8, {5: 80, 6: 20}, {0: 50, 1: 50}),
        ]
        rec = af.load_record(dumped(make_record(layers)))
        res = af.analyze(rec)
        self.assertEqual(res["overlap"]["tg_selections_seen_in_pp_pct"], 0.0)
        self.assertEqual(res["overlap"]["pp_ranked_topnhot_tg_coverage_pct"], 0.0)

    def test_empty_and_malformed_fail_closed(self):
        with self.assertRaises(af.ForensicsError):
            af.load_record("")
        with self.assertRaises(af.ForensicsError):
            af.load_record("{not json\n")
        with self.assertRaises(af.ForensicsError):
            af.load_record(dumped(make_record([make_layer(0, 8, {0: 5}, {0: 5})])) + "{broken\n")
        with tempfile.TemporaryDirectory() as td:
            bad = os.path.join(td, "bad.jsonl")
            with open(bad, "w") as f:
                f.write("")
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "analyze_forensics.py")
            proc = subprocess.run([sys.executable, script, bad], capture_output=True, text=True)
            self.assertNotEqual(proc.returncode, 0)


if __name__ == "__main__":
    unittest.main()
