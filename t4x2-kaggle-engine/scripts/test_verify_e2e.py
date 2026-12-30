#!/usr/bin/env python3
"""Fast local unit tests for verify_e2e.py (no GPU / no llama-server needed)."""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import threading
import unittest
import unittest.mock
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import verify_e2e as V  # noqa: E402


class _FixtureHandler(BaseHTTPRequestHandler):
    response_queue = []
    requests = []

    def log_message(self, fmt, *args):
        return

    def _send(self, status, payload):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        type(self).requests.append({"method": "GET", "path": self.path, "body": None})
        if self.path == "/health":
            self._send(200, {"status": "ok"})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            body = json.loads(raw.decode("utf-8"))
        except Exception:
            body = {}
        type(self).requests.append({"method": "POST", "path": self.path, "body": body})
        if not type(self).response_queue:
            self._send(500, {"error": "no fixture response queued"})
            return
        item = type(self).response_queue.pop(0)
        if callable(item):
            item = item(body)
        if isinstance(item, tuple):
            status, payload = item
        else:
            status, payload = 200, item
        self._send(status, payload)


class _FixtureServer:
    def __enter__(self):
        _FixtureHandler.response_queue = []
        _FixtureHandler.requests = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FixtureHandler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.httpd.server_address
        self.base_url = f"http://{host}:{port}"
        return self

    def __exit__(self, exc_type, exc, tb):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=2)


def _completion_body(tokens, logprobs, pp=100.0, tg=50.0, prompt_ms=10.0, predicted_ms=20.0):
    return {
        "tokens": list(tokens),
        "completion_probabilities": [
            {"id": int(t), "probs": [{"logprob": float(lp)}]} for t, lp in zip(tokens, logprobs)
        ],
        "timings": {
            "prompt_per_second": pp,
            "predicted_per_second": tg,
            "prompt_ms": prompt_ms,
            "predicted_ms": predicted_ms,
            "prompt_n": 4,
            "predicted_n": len(tokens),
        },
    }


class _FakeDaemon:
    def __init__(self, pp=100.0, tg=100.0, tokens=None, logprobs=None, error=None):
        self.pp = pp
        self.tg = tg
        self.tokens = tokens
        self.logprobs = logprobs
        self.error = error
        self.calls = []

    def complete(self, prompt, n_predict):
        self.calls.append((prompt, n_predict))
        if self.error is not None:
            raise V.CompletionError(self.error)
        toks = self.tokens if self.tokens is not None else [7] * int(n_predict)
        lps = self.logprobs if self.logprobs is not None else [-0.1] * len(toks)
        return {
            "tokens": list(toks),
            "chosen_logprobs": list(lps),
            "timings": {
                "prompt_per_second": self.pp,
                "predicted_per_second": self.tg,
                "prompt_ms": 10.0,
                "predicted_ms": 50.0,
            },
            "completion_probabilities_len": len(toks),
            "tokens_len": len(toks),
        }


class HttpCompletionTests(unittest.TestCase):
    def test_happy_path_extracts_tokens_logprobs_and_timings(self):
        body = _completion_body([11, 22, 33], [-0.1, -0.2, -0.3], pp=123.5, tg=45.5)
        with _FixtureServer() as srv:
            _FixtureHandler.response_queue.append(body)
            self.assertTrue(V.http_health(srv.base_url))
            res = V.http_completion(srv.base_url, "hello", 3, seed=42, timeout=5.0)
            sent = [r for r in _FixtureHandler.requests if r["method"] == "POST"][0]
            self.assertEqual(sent["path"], "/completion")
            self.assertEqual(sent["body"]["prompt"], "hello")
            self.assertEqual(sent["body"]["n_predict"], 3)
            self.assertEqual(sent["body"]["temperature"], 0)
            self.assertEqual(sent["body"]["top_k"], 1)
            self.assertEqual(sent["body"]["seed"], 42)
            self.assertEqual(sent["body"]["n_probs"], 2)
            self.assertIs(sent["body"]["cache_prompt"], False)
        self.assertEqual(res["tokens"], [11, 22, 33])
        self.assertEqual(res["chosen_logprobs"], [-0.1, -0.2, -0.3])
        self.assertAlmostEqual(res["timings"]["prompt_per_second"], 123.5)
        self.assertAlmostEqual(res["timings"]["predicted_per_second"], 45.5)
        self.assertEqual(res["timings"]["predicted_n"], 3.0)

    def test_missing_timings_raises_loudly(self):
        body = _completion_body([1, 2], [-0.1, -0.2])
        del body["timings"]
        with self.assertRaises(V.CompletionError):
            V.parse_completion_response(body)
        with self.assertRaises(V.CompletionError):
            V.parse_completion_response({"timings": {}, "completion_probabilities": [{"id": 1, "probs": [{"logprob": 0.0}]}]})

    def test_missing_completion_probabilities_raises_loudly(self):
        body = _completion_body([1, 2], [-0.1, -0.2])
        del body["completion_probabilities"]
        with self.assertRaises(V.CompletionError):
            V.parse_completion_response(body)
        with self.assertRaises(V.CompletionError):
            V.parse_completion_response({"timings": {"prompt_per_second": 1, "predicted_per_second": 1,
                                                     "prompt_ms": 1, "predicted_ms": 1},
                                         "completion_probabilities": []})

    def test_missing_logprob_raises_loudly(self):
        body = _completion_body([1, 2], [-0.1, -0.2])
        body["completion_probabilities"][0]["probs"] = [{}]
        with self.assertRaises(V.CompletionError):
            V.parse_completion_response(body)

    def test_llama_server_7635c1fd_completion_probabilities_shape(self):
        # Live llama-server 7635c1fd emits item['logprob'] and
        # item['top_logprobs'][0]['logprob'] instead of item['probs'][0]['logprob'].
        body = {
            "tokens": [11751, 11, 264],
            "completion_probabilities": [
                {"id": 11751, "logprob": -0.0123,
                 "top_logprobs": [{"id": 11751, "logprob": -0.0123},
                                  {"id": 99, "logprob": -4.5}]},
                {"id": 11, "logprob": -0.0456,
                 "top_logprobs": [{"id": 11, "logprob": -0.0456}]},
                {"id": 264, "top_logprobs": [{"id": 264, "logprob": -0.0789},
                                             {"id": 271, "logprob": -3.1}]},
            ],
            "timings": {
                "prompt_per_second": 20.9,
                "predicted_per_second": 63.5,
                "prompt_ms": 239.1,
                "predicted_ms": 991.2,
                "prompt_n": 5,
                "predicted_n": 3,
            },
        }
        res = V.parse_completion_response(body)
        self.assertEqual(res["tokens"], [11751, 11, 264])
        self.assertEqual(res["chosen_logprobs"], [-0.0123, -0.0456, -0.0789])
        self.assertEqual(res["completion_probabilities_len"], 3)
        self.assertAlmostEqual(res["timings"]["predicted_per_second"], 63.5)

        # Mixed legacy + 7635c1fd items in one response.
        body["completion_probabilities"][2] = {
            "id": 264, "probs": [{"logprob": -0.0789}]
        }
        self.assertEqual(V.parse_completion_response(body)["chosen_logprobs"],
                         [-0.0123, -0.0456, -0.0789])

        # Direct top-level logprob with no top_logprobs/probs list.
        body["completion_probabilities"] = [{"id": 11751, "logprob": -0.5}]
        self.assertEqual(V.parse_completion_response(body)["chosen_logprobs"], [-0.5])

        # Non-finite / non-numeric chosen logprob still fails loudly.
        body["completion_probabilities"] = [{"id": 11751, "logprob": "nan"}]
        with self.assertRaises(V.CompletionError):
            V.parse_completion_response(body)

    def test_daemon_refuses_cli_prompt_flags(self):
        with tempfile.TemporaryDirectory() as td:
            args = SimpleNamespace(host="127.0.0.1", backend_arg=[], startup_timeout=1.0,
                                   timeout=1.0, ring_mib=1280)
            daemon = V.BackendDaemon("B", "/bin/true", {"launch_args": ["-p", "hello"]}, 0, args, td)
            with self.assertRaises(V.BackendStartError):
                daemon.start()


class InterleavedBenchTests(unittest.TestCase):
    def _args(self, mode="full"):
        return SimpleNamespace(mode=mode, repeats=3, pp_lengths=[64], tg_tokens=[8],
                               cap_vram_mib=0, ring_mib=1280)

    def _baseline(self):
        return {"prompts": [{"id": "p1", "prompt_text": "The capital of France is",
                             "prompt_token_count": 5,
                             "generated_token_ids": [1, 2, 3, 4],
                             "chosen_logprobs": [-0.1, -0.2, -0.3, -0.4]}]}

    def test_interleaved_aba_order_and_aggregation(self):
        self.assertEqual(V.interleaved_order(3), ["A", "B", "A", "A", "B", "A", "A", "B", "A"])
        args = self._args()
        da = _FakeDaemon(pp=100.0, tg=40.0)
        db = _FakeDaemon(pp=200.0, tg=80.0)
        with tempfile.TemporaryDirectory() as td:
            res = V.run_bench(args, {"A": da, "B": db}, self._baseline(), td)
        self.assertTrue(res["pass"], res["failures"])
        self.assertEqual(len(res["cases"]), 3)
        self.assertEqual(len(da.calls), 3 * 6)
        self.assertEqual(len(db.calls), 3 * 3)
        self.assertEqual(set(res["cases"].keys()), {"pp_m64", "pp_p1", "tg_n8"})
        for rec in res["cases"].values():
            labels = [r["label"] for r in rec["runs"]]
            self.assertEqual(labels, ["A", "B", "A"] * 3)
            self.assertEqual(rec["summary"]["A"]["n"], 6)
            self.assertEqual(rec["summary"]["B"]["n"], 3)
            self.assertAlmostEqual(rec["summary"]["B_over_A"], 2.0)
            for run in rec["runs"]:
                self.assertTrue(run["ok"])
                self.assertIn("timings", run)
                self.assertNotIn("elapsed_s", run)
        self.assertAlmostEqual(res["pp"]["pp_m64"]["B"]["median_tok_s"], 200.0)
        self.assertAlmostEqual(res["tg"]["tg_n8"]["B"]["median_tok_s"], 80.0)
        phase_tok_s, phase_elapsed_s = V.bench_phase_metrics(args, res)
        self.assertAlmostEqual(phase_tok_s["pp"], 200.0)
        self.assertAlmostEqual(phase_tok_s["tg"], 80.0)
        self.assertAlmostEqual(phase_elapsed_s["pp"], 0.01)
        self.assertAlmostEqual(phase_elapsed_s["tg"], 0.05)

    def test_completion_error_marks_bench_failed(self):
        args = self._args()
        da = _FakeDaemon(pp=100.0, tg=40.0)
        db = _FakeDaemon(error="boom")
        with tempfile.TemporaryDirectory() as td:
            res = V.run_bench(args, {"A": da, "B": db}, self._baseline(), td)
        self.assertFalse(res["pass"])
        self.assertTrue(any("boom" in f for f in res["failures"]))
        self.assertNotIn("B", res["pp"]["pp_m64"])
        self.assertEqual(res["pp"]["pp_m64"]["A"]["n"], 6)


class ParityTests(unittest.TestCase):
    def _baseline(self, ids=None, lps=None):
        return {"prompts": [{
            "id": "p1", "prompt_text": "prompt",
            "generated_token_ids": ids if ids is not None else [1, 2, 3, 4],
            "chosen_logprobs": lps if lps is not None else [-0.1, -0.2, -0.3, -0.4],
        }]}

    def test_exact_parity_pass(self):
        args = SimpleNamespace(mode="full")
        daemon = _FakeDaemon(tokens=[1, 2, 3, 4], logprobs=[-0.1, -0.2, -0.3, -0.4])
        res = V.run_parity(args, daemon, self._baseline())
        self.assertTrue(res["pass"], res["failures"])
        self.assertEqual(daemon.calls, [("prompt", 4)])
        p = res["prompts"][0]
        self.assertTrue(p["exact_token_match"])
        self.assertTrue(p["logprob_ok"])
        self.assertAlmostEqual(p["max_abs_chosen_logprob_diff"], 0.0)
        self.assertEqual(p["actual_token_count"], 4)

    def test_token_mismatch_fails(self):
        args = SimpleNamespace(mode="full")
        daemon = _FakeDaemon(tokens=[1, 9, 3, 4], logprobs=[-0.1, -0.2, -0.3, -0.4])
        res = V.run_parity(args, daemon, self._baseline())
        self.assertFalse(res["pass"])
        p = res["prompts"][0]
        self.assertFalse(p["exact_token_match"])
        self.assertEqual(p["matched_tokens"], 3)
        self.assertTrue(any("first_diff=1" in f for f in res["failures"]))

    def test_length_mismatch_fails_without_slice_masking(self):
        args = SimpleNamespace(mode="full")
        for toks in ([1, 2, 3], [1, 2, 3, 4, 5]):
            daemon = _FakeDaemon(tokens=toks, logprobs=[-0.1] * len(toks))
            res = V.run_parity(args, daemon, self._baseline())
            self.assertFalse(res["pass"])
            self.assertTrue(any("length mismatch" in f for f in res["failures"]))
            self.assertFalse(res["prompts"][0]["exact_token_match"])
            self.assertFalse(res["prompts"][0]["logprob_ok"])

    def test_logprob_bound_full_vs_cap(self):
        lps = [-0.1, -0.2, -0.3, -0.4]
        offset = [-0.1, -0.2, -0.33, -0.4]  # max abs diff 0.03
        base = self._baseline(lps=lps)
        daemon = _FakeDaemon(tokens=[1, 2, 3, 4], logprobs=offset)
        full = V.run_parity(SimpleNamespace(mode="full"), daemon, base)
        self.assertFalse(full["pass"])
        self.assertFalse(full["prompts"][0]["logprob_ok"])
        self.assertAlmostEqual(full["prompts"][0]["max_abs_chosen_logprob_diff"], 0.03, places=6)
        cap = V.run_parity(SimpleNamespace(mode="cap"), daemon, base)
        self.assertTrue(cap["pass"], cap["failures"])
        self.assertTrue(cap["prompts"][0]["logprob_ok"])


class MoeAndRooflineTests(unittest.TestCase):
    def test_moe_hit_pct_uses_bytes_and_estimate(self):
        raw = {
            "global_hit_count": 75, "global_hit_bytes": 7500,
            "global_hit_pct_bytes": 99.0, "per_gpu_hit_pct": [50.0, 100.0],
            "h2d_miss_bytes": 2500, "exposed_h2d_ms": 1.0,
        }
        out = V.normalize_moe_record(raw)
        self.assertAlmostEqual(out["global_hit_pct_bytes"], 75.0)
        self.assertEqual(out["global_hit_pct_bytes_method"], "computed_hit_over_total_bytes")
        self.assertAlmostEqual(out["global_hit_pct_count"], 75.0)
        self.assertEqual(out["global_hit_pct_count_method"], "estimated_from_avg_hit_bytes")
        self.assertEqual(out["per_gpu_hit_pct"], [50.0, 100.0])
        self.assertEqual(out["local_per_gpu_hit_pct"], [50.0, 100.0])
        self.assertEqual(out["global_hit_count"], 75)
        self.assertEqual(out["h2d_miss_bytes"], 2500)
        self.assertEqual(out["exposed_pcie_h2d_ms"], 1.0)

        explicit = dict(raw, global_miss_count=25)
        out2 = V.normalize_moe_record(explicit)
        self.assertAlmostEqual(out2["global_hit_pct_count"], 75.0)
        self.assertEqual(out2["global_hit_pct_count_method"], "hit_count_over_hit_plus_miss_count")
        self.assertEqual(out2["miss_count_est"], 25)

        zero = V.normalize_moe_record({"global_hit_count": 0, "global_hit_bytes": 0, "h2d_miss_bytes": 0})
        self.assertEqual(zero["global_hit_pct_count"], 0.0)
        self.assertEqual(zero["global_hit_pct_bytes"], 0.0)

    def test_verbatim_c5_obs_moe_line_fixture(self):
        # Verbatim C5 fprintf layout from patches/ggml_t4x2_hooks.patch (145f6e5).
        line = ('T4X2_OBS_MOE {"tg_hits":100,"tg_misses":20,"tg_miss_bytes":12800,'
                '"pp_hits":60,"pp_misses":20,"pp_miss_bytes":12800,'
                '"global_hits":160,"global_misses":40,'
                '"global_hit_pct_count":80.00,"global_hit_pct_bytes":75.00,'
                '"per_gpu_hit_pct":[82.50,77.50],"h2d_miss_bytes":25600,'
                '"cpu_experts":4,"exposed_h2d_ms":1.250}')
        parsed = V.parse_backend_output("prefix log line\n" + line + "\n")
        self.assertEqual(len(parsed["moe"]), 1)
        raw = parsed["moe"][0]
        expected_raw = {
            "tg_hits": 100, "tg_misses": 20, "tg_miss_bytes": 12800,
            "pp_hits": 60, "pp_misses": 20, "pp_miss_bytes": 12800,
            "global_hits": 160, "global_misses": 40,
            "global_hit_pct_count": 80.0, "global_hit_pct_bytes": 75.0,
            "per_gpu_hit_pct": [82.5, 77.5], "h2d_miss_bytes": 25600,
            "cpu_experts": 4, "exposed_h2d_ms": 1.25,
        }
        self.assertEqual(raw, expected_raw)
        norm = V.normalize_moe_record(raw)
        self.assertEqual(norm["global_hits"], 160)
        self.assertEqual(norm["global_hit_count"], 160)
        self.assertEqual(norm["global_misses"], 40)
        self.assertEqual(norm["miss_count_est"], 40)
        self.assertAlmostEqual(norm["global_hit_pct_count"], 80.0)
        self.assertEqual(norm["global_hit_pct_count_method"], "reported")
        self.assertAlmostEqual(norm["global_hit_pct_bytes"], 75.0)
        self.assertEqual(norm["global_hit_pct_bytes_method"], "reported")
        self.assertEqual(norm["global_hit_bytes"], 76800)  # derived from 75% + 25600 miss bytes
        self.assertEqual(norm["tg_hits"], 100)
        self.assertEqual(norm["tg_misses"], 20)
        self.assertEqual(norm["tg_miss_bytes"], 12800)
        self.assertEqual(norm["pp_hits"], 60)
        self.assertEqual(norm["pp_misses"], 20)
        self.assertEqual(norm["pp_miss_bytes"], 12800)
        self.assertEqual(norm["cpu_experts"], 4)
        self.assertEqual(norm["per_gpu_hit_pct"], [82.5, 77.5])
        self.assertEqual(norm["h2d_miss_bytes"], 25600)
        self.assertAlmostEqual(norm["exposed_h2d_ms"], 1.25)
        self.assertAlmostEqual(norm["exposed_pcie_h2d_ms"], 1.25)
        recs = V.build_step_profiles(
            [raw], {"pp": 200.0, "tg": 50.0},
            {"active_bytes_gb_per_token": 2.6262, "flops_per_token": 5.893e9, "source": "test"},
            {"pp": 0.01, "tg": 1.0}, source="fixture")
        self.assertEqual([r["phase"] for r in recs], ["pp", "tg"])
        for rec in recs:
            self.assertAlmostEqual(rec["global_hit_pct_count"], 80.0)
            self.assertAlmostEqual(rec["global_hit_pct_bytes"], 75.0)
            self.assertEqual(rec["per_gpu_hit_pct"], [82.5, 77.5])
            self.assertEqual(rec["tg_hits"], 100)
            self.assertEqual(rec["pp_miss_bytes"], 12800)
            self.assertEqual(rec["cpu_experts"], 4)
            self.assertAlmostEqual(rec["exposed_pcie_h2d_ms"], 1.25)
            self.assertEqual(rec["h2d_miss_bytes"], 25600)

    def test_roofline_math(self):
        ro = V.compute_roofline_metrics(
            "tg", tok_s=50.0, active_bytes_gb_per_token=2.6262, flops_per_token=5.893e9,
            h2d_miss_bytes=12340000, exposed_pcie_h2d_ms=0.8, elapsed_s=2.0)
        self.assertEqual(ro["roofs"]["dual_gddr6_gb_s"], 554.93)
        self.assertEqual(ro["roofs"]["dual_fp16_tflops"], 41.95)
        self.assertEqual(ro["roofs"]["pcie_gen3_gb_s"], 12.34)
        bw = 2.6262 * 50.0
        self.assertAlmostEqual(ro["achieved_bw_gb_s"], bw)
        self.assertAlmostEqual(ro["gddr6_dual_utilization_pct"], 100.0 * bw / 554.93)
        tf = 5.893e9 * 50.0 / 1e12
        self.assertAlmostEqual(ro["achieved_tflops"], tf)
        self.assertAlmostEqual(ro["fp16_dual_utilization_pct"], 100.0 * tf / 41.95)
        self.assertAlmostEqual(ro["h2d_nominal_ms_at_roof"], 1.0)
        self.assertAlmostEqual(ro["h2d_hidden_estimate_ms"], 0.2)
        self.assertAlmostEqual(ro["h2d_exposed_fraction_of_nominal_pct"], 80.0)
        self.assertAlmostEqual(ro["pcie_effective_gb_s"], 12340000 / 2.0 / 1e9)
        self.assertAlmostEqual(ro["pcie_gen3_utilization_pct"], 100.0 * (12340000 / 2.0 / 1e9) / 12.34)
        self.assertEqual(ro["pcie_utilization_method"], "wall_elapsed")

        ro_exposed = V.compute_roofline_metrics(
            "pp", tok_s=None, active_bytes_gb_per_token=2.6262, flops_per_token=5.893e9,
            h2d_miss_bytes=12340000, exposed_pcie_h2d_ms=1.0, elapsed_s=None)
        self.assertIsNone(ro_exposed["achieved_bw_gb_s"])
        self.assertAlmostEqual(ro_exposed["pcie_effective_gb_s"], 12.34)
        self.assertAlmostEqual(ro_exposed["pcie_gen3_utilization_pct"], 100.0)
        self.assertEqual(ro_exposed["pcie_utilization_method"], "exposed_window")

    def test_model_physics_lookup_qwen_and_nemochonk(self):
        oracles = SCRIPT_DIR.parent / "oracles"
        qwen = json.loads((oracles / "qwen36_oracle_summary.json").read_text())
        nemo = json.loads((oracles / "nemochonk_iq2s_oracle_summary.json").read_text())
        args_q = SimpleNamespace(active_bytes_gb_per_token=0.0, flops_per_token=0.0, model="qwen36")
        phys_q = V.load_model_physics(args_q, {"path": "q.json", "data": qwen})
        self.assertAlmostEqual(phys_q["active_bytes_gb_per_token"], 2.6262)
        self.assertAlmostEqual(phys_q["flops_per_token"], 5.893e9)
        self.assertTrue(phys_q["source"].startswith("configs.models."))
        args_n = SimpleNamespace(active_bytes_gb_per_token=0.0, flops_per_token=0.0, model="nemochonk")
        phys_n = V.load_model_physics(args_n, {"path": "n.json", "data": nemo})
        # Hardcoded 3.0964 GB/tok fallback deleted: no configs/models nemochonk entry yet => None (fail-closed).
        self.assertIsNone(phys_n["active_bytes_gb_per_token"])
        self.assertIsNone(phys_n["flops_per_token"])

    def test_step_profiles_jsonl_pp_tg(self):
        physics = {"active_bytes_gb_per_token": 2.6262, "flops_per_token": 5.893e9,
                   "source": "test"}
        moe_lines = [
            {"phase": "pp", "global_hit_count": 3, "global_hit_bytes": 3000,
             "h2d_miss_bytes": 1000, "per_gpu_hit_pct": [75.0, 75.0], "exposed_h2d_ms": 0.01},
            {"phase": "tg", "global_hit_count": 9, "global_hit_bytes": 9000,
             "h2d_miss_bytes": 1000, "per_gpu_hit_pct": [90.0, 90.0], "exposed_h2d_ms": 0.02},
        ]
        recs = V.build_step_profiles(moe_lines, {"pp": 200.0, "tg": 50.0}, physics,
                                     {"pp": 0.01, "tg": 1.0}, source="test")
        self.assertEqual([r["phase"] for r in recs], ["pp", "tg"])
        for rec in recs:
            self.assertEqual(rec["event"], "step_profile")
            self.assertEqual(rec["schema"], "t4x2_step_profile_v1")
            self.assertTrue(rec["moe_telemetry_present"])
            self.assertEqual(rec["global_hit_pct_count_method"], "estimated_from_avg_hit_bytes")
            self.assertIn("roofline", rec)
        self.assertAlmostEqual(recs[0]["global_hit_pct_bytes"], 75.0)
        self.assertAlmostEqual(recs[1]["global_hit_pct_bytes"], 90.0)
        self.assertAlmostEqual(recs[0]["roofline"]["achieved_bw_gb_s"], 2.6262 * 200.0)
        self.assertAlmostEqual(recs[1]["roofline"]["achieved_bw_gb_s"], 2.6262 * 50.0)
        with tempfile.TemporaryDirectory() as td:
            path = V.write_step_profiles(td, recs)
            lines = Path(path).read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual([json.loads(line)["phase"] for line in lines], ["pp", "tg"])
        # Unphased destructor snapshot is mapped to both pp and tg.
        unphased = V.build_step_profiles(
            [{"global_hit_count": 1, "global_hit_bytes": 100, "h2d_miss_bytes": 0}],
            {"pp": 10.0, "tg": 5.0}, physics, {}, source="log")
        self.assertEqual([r["phase"] for r in unphased], ["pp", "tg"])


class TeardownTests(unittest.TestCase):
    def test_gpu_teardown_bar_and_target(self):
        gpu = SimpleNamespace(available=True, peak_mib={0: 1000.0, 1: 900.0}, samples=7)
        post_zero = {0: {"used_mib": 0.0, "total_mib": 15000.0},
                     1: {"used_mib": 0.0, "total_mib": 15000.0}}
        res = V.gpu_teardown_check(gpu, post_zero, False)
        self.assertTrue(res["pass"])
        self.assertTrue(res["within_hard_bar"])
        self.assertTrue(res["at_target_0_0"])
        self.assertEqual(res["post_teardown_mib"], {"0": 0.0, "1": 0.0})
        self.assertEqual(res["peak_mib"], {"0": 1000.0, "1": 900.0})

        post_bar = {0: {"used_mib": 256.0, "total_mib": 15000.0},
                    1: {"used_mib": 128.0, "total_mib": 15000.0}}
        res_bar = V.gpu_teardown_check(gpu, post_bar, False)
        self.assertTrue(res_bar["pass"])
        self.assertTrue(res_bar["within_hard_bar"])
        self.assertFalse(res_bar["at_target_0_0"])

        post_over = {0: {"used_mib": 256.5, "total_mib": 15000.0},
                     1: {"used_mib": 0.0, "total_mib": 15000.0}}
        res_over = V.gpu_teardown_check(gpu, post_over, False)
        self.assertFalse(res_over["pass"])
        self.assertFalse(res_over["within_hard_bar"])

        gpu_off = SimpleNamespace(available=False, peak_mib={}, samples=0)
        self.assertTrue(V.gpu_teardown_check(gpu_off, {}, True)["pass"])
        self.assertFalse(V.gpu_teardown_check(gpu_off, {}, False)["pass"])

    def test_cgroup_oom_kill_zero_gate(self):
        self.assertTrue(V.cgroup_oom_ok({"available": True, "oom_kill": 0}, False))
        self.assertFalse(V.cgroup_oom_ok({"available": True, "oom_kill": 1}, True))
        self.assertTrue(V.cgroup_oom_ok({"available": False, "oom_kill": None}, True))
        self.assertFalse(V.cgroup_oom_ok({"available": False, "oom_kill": None}, False))


class DumpLayerTests(unittest.TestCase):
    def test_resident_and_spilled_numeric_bounds(self):
        resident_ok = V.evaluate_dump_record(
            {"layer": 0, "residency": "resident", "nan_count": 0, "inf_count": 0,
             "relative_l2": 0.001, "max_abs_diff": 0.0005}, "resident")
        self.assertTrue(resident_ok["pass"], resident_ok["failures"])
        self.assertEqual(resident_ok["max_abs_limit"], 1e-3)

        resident_bad = V.evaluate_dump_record(
            {"layer": 0, "residency": "resident", "nan_count": 0, "inf_count": 0,
             "relative_l2": 0.001, "max_abs_diff": 0.002}, "resident")
        self.assertFalse(resident_bad["pass"])
        self.assertTrue(any("max_abs" in f for f in resident_bad["failures"]))

        spilled_ok = V.evaluate_dump_record(
            {"layer": 1, "residency": "spilled", "nan_count": 0, "inf_count": 0,
             "relative_l2": 0.004, "max_abs_diff": 0.04}, "spilled")
        self.assertTrue(spilled_ok["pass"], spilled_ok["failures"])
        self.assertEqual(spilled_ok["max_abs_limit"], 5e-2)
        spilled_bad = V.evaluate_dump_record(
            {"layer": 1, "residency": "spilled", "nan_count": 0, "inf_count": 0,
             "relative_l2": 0.004, "max_abs_diff": 0.06}, "spilled")
        self.assertFalse(spilled_bad["pass"])
        # Resident bound is stricter than spilled for the same tensor.
        same_as_resident = V.evaluate_dump_record(
            {"layer": 1, "residency": "resident", "nan_count": 0, "inf_count": 0,
             "relative_l2": 0.004, "max_abs_diff": 0.04}, "resident")
        self.assertFalse(same_as_resident["pass"])

        rel_bad = V.evaluate_dump_record(
            {"layer": 2, "residency": "spilled", "nan_count": 0, "inf_count": 0,
             "relative_l2": 0.02, "max_abs_diff": 0.001}, "spilled")
        self.assertFalse(rel_bad["pass"])
        self.assertTrue(any("relative_L2" in f for f in rel_bad["failures"]))

    def test_nonfinite_and_error_flags_fail(self):
        nan = V.evaluate_dump_record(
            {"layer": 0, "residency": "spilled", "nan_count": 1, "inf_count": 0,
             "relative_l2": 0.0, "max_abs_diff": 0.0}, "spilled")
        self.assertFalse(nan["pass"])
        self.assertFalse(nan["nan_inf_ok"])
        inf = V.evaluate_dump_record(
            {"layer": 0, "residency": "spilled", "nan_count": 0, "inf_count": 2,
             "relative_l2": 0.0, "max_abs_diff": 0.0}, "spilled")
        self.assertFalse(inf["pass"])
        self.assertFalse(inf["nan_inf_ok"])
        err = V.evaluate_dump_record(
            {"layer": 3, "residency": "spilled", "ok": True, "error": "bad tap",
             "relative_l2": 0.0, "max_abs_diff": 0.0}, "spilled")
        self.assertFalse(err["pass"])
        self.assertTrue(any("error=" in f for f in err["failures"]))

    def test_ref_parity_diff_and_length_mismatch(self):
        actual = {"layer": 0, "values": [10.0, 20.0]}
        ref_ok = {"layer": 0, "values": [10.0, 20.04]}
        spilled = V.evaluate_dump_record(actual, "spilled", ref_ok)
        self.assertTrue(spilled["pass"], spilled["failures"])
        self.assertAlmostEqual(spilled["max_abs"], 0.04, places=6)
        self.assertTrue(spilled["relative_L2"] <= 1e-2)
        resident = V.evaluate_dump_record(actual, "resident", ref_ok)
        self.assertFalse(resident["pass"])
        self.assertTrue(any("max_abs" in f for f in resident["failures"]))

        ref_len = {"layer": 0, "values": [10.0, 20.0, 30.0]}
        bad_len = V.evaluate_dump_record(actual, "spilled", ref_len)
        self.assertFalse(bad_len["pass"])
        self.assertTrue(any("length mismatch" in f for f in bad_len["failures"]))

        embedded = V.evaluate_dump_record(
            {"layer": 2, "residency": "spilled", "values": [1.0, 2.0], "reference": [1.0, 2.001]},
            "spilled")
        self.assertTrue(embedded["pass"], embedded["failures"])

    def test_collect_layer_dumps_files_and_ref_parity(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            cand_dir = td_path / "cand"
            ok_dir = td_path / "ref_ok"
            bad_dir = td_path / "ref_bad"
            cand_dir.mkdir()
            ok_dir.mkdir()
            bad_dir.mkdir()
            (cand_dir / "layer_0.jsonl").write_text(json.dumps(
                {"layer": 0, "residency": "spilled", "ok": True, "nan_count": 0, "inf_count": 0,
                 "relative_l2": 0.002, "max_abs_diff": 0.03}) + "\n")
            (ok_dir / "layer_0.jsonl").write_text(json.dumps({"layer": 0, "residency": "spilled"}) + "\n")
            (bad_dir / "layer_0.jsonl").write_text(json.dumps({"layer": 7, "residency": "spilled"}) + "\n")
            args_ok = SimpleNamespace(mode="cap", dump_layer=str(cand_dir), dump_layer_ref=str(ok_dir))
            res_ok = V.collect_layer_dumps(args_ok, td, [])
            self.assertTrue(res_ok["pass"], res_ok["failures"])
            self.assertEqual(res_ok["checked"], 1)
            self.assertTrue(res_ok["nan_inf_zero"])
            args_bad = SimpleNamespace(mode="cap", dump_layer=str(cand_dir), dump_layer_ref=str(bad_dir))
            res_bad = V.collect_layer_dumps(args_bad, td, [])
            self.assertFalse(res_bad["pass"])
            self.assertTrue(any("no matching reference dump" in f for f in res_bad["failures"]))

            obs_dir = td_path / "obs"
            obs_dir.mkdir()
            (obs_dir / "layer_dump.jsonl").write_text(json.dumps(
                {"layer": 4, "residency": "resident", "ok": True, "nan_count": 0, "inf_count": 0,
                 "relative_l2": 0.001, "max_abs_diff": 0.0002}) + "\n")
            args_scan = SimpleNamespace(mode="full", dump_layer="", dump_layer_ref="")
            res_scan = V.collect_layer_dumps(args_scan, str(obs_dir), [])
            self.assertTrue(res_scan["pass"], res_scan["failures"])
            self.assertEqual(res_scan["checked"], 1)

            args_missing = SimpleNamespace(mode="full", dump_layer=str(td_path / "nope.jsonl"),
                                           dump_layer_ref="")
            res_missing = V.collect_layer_dumps(args_missing, str(obs_dir), [])
            self.assertFalse(res_missing["pass"])
            self.assertTrue(any("no layer dump found" in f for f in res_missing["failures"]))


class LaunchResolutionTests(unittest.TestCase):
    def _args(self, **kw):
        base = dict(t4x2_engine="", model="nemochonk", model_path="", moe_cache_mib=0,
                    split_mode="auto", p2p="auto", mode="full", ring_mib=256,
                    t4x2_tp_cache=1, p2p_matrix=True,
                    cap_vram_mib=0, dry_run=True, timeout=10.0)
        base.update(kw)
        return SimpleNamespace(**base)

    def _oracle(self):
        return {"path": "oracle.json", "data": {"model_filename": "model.gguf",
                                                "architecture": "nemochonk"}}

    def _fake_engine(self, td, split="tensor", p2p=True):
        script = Path(td) / "t4x2-engine"
        script.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "from pathlib import Path\n"
            "argv = sys.argv[1:]\n"
            "obs = Path(argv[argv.index('--obs-dir') + 1])\n"
            "obs.mkdir(parents=True, exist_ok=True)\n"
            f"mem = {{'event': 'memory_plan', 'launch_args': ['-m', 'model.gguf', '-sm', '{split}', "
            "'-ngl', '99', '-ts', '1,1', '--t4x2-tp-cache', '1'], "
            f"'env': ['T4X2_TP_CACHE=1', 'T4X2_TP_CACHE_GUARD_MIB=13887', 'T4X2_RING_MIB=256', 'T4X2_OBS_MOE=1'], "
            f"'split_mode': '{split}', "
            f"'moe_cache_mib': 0, 'p2p_matrix': {p2p!r}, 'has_spill': False, 'spilled_routed_gib': 0.0, "
            "'t4x2_tp_cache': 1, 'vram_guard_mib': 13887, "
            "'pin_cap_mib': 0, 'capacity': {'ar_count': 40}}\n"
            "(obs / 'obs.jsonl').write_text(json.dumps(mem) + '\\n')\n")
        script.chmod(0o755)
        return str(script)

    def test_resolve_launch_requires_plan_only_engine(self):
        # Fallback launch deleted: no --t4x2-engine => fail-closed.
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(SystemExit):
                V.resolve_launch(self._args(), self._oracle(), td, cap_mib=0)
        self.assertFalse(hasattr(V, "_sm75_flags"))

    def test_resolve_launch_uses_plan_only_verbatim(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self._fake_engine(td)
            launch = V.resolve_launch(self._args(t4x2_engine=eng, model_path="/tmp/m.gguf"),
                                      self._oracle(), td, cap_mib=0)
            self.assertEqual(launch["source"], "t4x2-engine")
            self.assertEqual(launch["env"]["T4X2_TP_CACHE"], "1")
            self.assertEqual(launch["env"]["T4X2_RING_MIB"], "256")
            self.assertEqual(launch["launch_args"][0], "-m")
            self.assertEqual(launch["launch_args"][1], "/tmp/m.gguf")
            self.assertTrue(launch["p2p"])
            self.assertEqual(launch["split_mode"], "tensor")

    def test_resolve_launch_regime_c_stays_tensor(self):
        # Regime C (p2p=false, SHM NCCL): still -sm tensor, never -sm layer.
        with tempfile.TemporaryDirectory() as td:
            eng = self._fake_engine(td, split="tensor", p2p=False)
            launch = V.resolve_launch(self._args(t4x2_engine=eng, p2p="off"),
                                      self._oracle(), td, cap_mib=0)
            self.assertFalse(launch["p2p"])
            self.assertEqual(launch["split_mode"], "tensor")
            la = launch["launch_args"]
            self.assertEqual(la[la.index("-sm") + 1], "tensor")

    def test_resolve_launch_tp1_layer_plan_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            eng = self._fake_engine(td, split="layer")
            with self.assertRaises(SystemExit):
                V.resolve_launch(self._args(t4x2_engine=eng), self._oracle(), td, cap_mib=0)

    def test_backend_env_tp1_unsets_graph_disable(self):
        args = SimpleNamespace(t4x2_tp_cache=1)
        launch = {"env": {"T4X2_TP_CACHE": "1"}}
        with unittest.mock.patch.dict("os.environ", {"GGML_CUDA_DISABLE_GRAPHS": "0"}):
            env = V.backend_env(args, launch, 0, "/tmp/obs")
        self.assertNotIn("GGML_CUDA_DISABLE_GRAPHS", env)
        self.assertEqual(env["T4X2_TP_CACHE"], "1")

    def test_parse_args_tp_cache_defaults_and_phase_gate(self):
        a = V.parse_args([])
        self.assertEqual(a.t4x2_tp_cache, 1)
        self.assertEqual(a.phase_profile, "phase3")
        b = V.parse_args(["--t4x2-tp-cache=1", "--phase-profile", "phase2"])
        self.assertEqual((b.t4x2_tp_cache, b.phase_profile), (1, "phase2"))
        with self.assertRaises(SystemExit):
            V.parse_args(["--t4x2-tp-cache", "0", "--phase-profile", "phase3"])
            self.assertFalse(launch["has_spill"])


HW_FIXTURE = {
    "vram_per_gpu_mib": 14911,
    "vram_safety_headroom_mib": 1024,
    "safety_ceiling_mib": 13887,
    "engine_cap20_guard_mib": 9600,
    "ring_min_mib": 128,
    "pinned_hard_cap_mib": 3072,
    "host_ram_ceiling_mib": 30720,
    "host_ram_headroom_mib": 5120,
    "gpu_count": 2,
}


def _passing_receipt(mode="full", phase="phase3", p2p=True, ar_count=40):
    bars = V.throughput_bars(phase, p2p, ar_count, mode)
    peak = 13887.0 if mode == "full" else 9600.0
    ids = list(range(256))
    prompts = [{
        "id": f"p{i}",
        "expected_token_ids": list(ids),
        "actual_token_ids": list(ids),
        "margins": [1.0] * 256,
        "expected_token_count": 256,
        "actual_token_count": 256,
        "exact_token_match": True,
        "logprob_ok": True,
        "max_abs_chosen_logprob_diff": 0.0,
        "ok": True,
        "failures": [],
    } for i in range(3)]
    return {
        "schema": "t4x2_verify_e2e_receipt_v1",
        "model": "nemochonk",
        "mode": mode,
        "phase_profile": phase,
        "p2p_matrix": p2p,
        "ar_count": ar_count,
        "parity": {"mode": mode, "pass": True, "prompts": prompts, "failures": []},
        "dump_layer": {"checked": 1, "pass": True,
                       "records": [{"layer": 0, "relative_L2": 0.001, "max_abs": 0.001}]},
        "gguf_fd_closed": True,
        "gguf_post_boot_read_bytes": 0,
        "rchar_delta": 0,
        "cgroup": {"oom_kill": 0, "anon_mib": 4096.0, "file_mib": 4096.0,
                   "memory_peak_mib": 10240.0},
        "vram_peak_mib": [peak, peak],
        "ledger_mib": [peak, peak],
        "pinned_mib": 256.0,
        "teardown_vram_mib": [0, 0],
        "meta_split1_syncs": 0,
        "host_call_overhead_pct": 1.0,
        "host_call_us_per_layer": 3.0,
        "counters_wired": True,
        "moe_telemetry": {
            "sync_counter": 12,
            "graph_recapture_count": 0,
            "spilled_expert_cpu_fallback_count": 0,
            "hot_eviction_on_miss_count": 0,
            "exposed_h2d_ms": 1.5,
            "counters_wired": True,
        },
        "throughput": {
            "full_decode_tok_s": bars["decode_tok_s"] if mode == "full" else None,
            "cap20_decode_tok_s": bars["decode_tok_s"] if mode == "cap" else None,
            "decode_tok_s": bars["decode_tok_s"],
            "pp256_tok_s": (bars["pp256_tok_s"] or 400.0),
            "pp1024_tok_s": bars["pp1024_tok_s"],
        },
        "receipt_path": "receipt.json",
    }


class ReceiptPredicateTests(unittest.TestCase):
    def _eval(self, receipt, phase=None):
        return V.evaluate_receipt_ok(receipt, dict(HW_FIXTURE),
                                     phase or receipt.get("phase_profile", "phase3"))

    def _assert_clause_fail(self, receipt, clause_key, needle, phase=None):
        ok = self._eval(receipt, phase=phase)
        self.assertFalse(ok)
        self.assertIs(receipt["ok"], False)
        self.assertFalse(receipt["clause_results"][clause_key], receipt["clause_results"])
        self.assertTrue(any(needle in r for r in receipt["failure_reasons"]),
                        receipt["failure_reasons"])

    def test_positive_phase3_full_regime_ab(self):
        r = _passing_receipt(mode="full", phase="phase3", p2p=True)
        self.assertTrue(self._eval(r), r["failure_reasons"])
        self.assertIs(r["ok"], True)
        self.assertEqual(r["failure_reasons"], [])

    def test_positive_phase3_cap_regime_ab(self):
        r = _passing_receipt(mode="cap", phase="phase3", p2p=True)
        self.assertTrue(self._eval(r), r["failure_reasons"])

    def test_positive_phase2_full_and_cap(self):
        for mode in ("full", "cap"):
            r = _passing_receipt(mode=mode, phase="phase2", p2p=True)
            self.assertEqual(r["throughput"]["pp1024_tok_s"], 650.0)
            self.assertTrue(self._eval(r), (mode, r["failure_reasons"]))

    def test_positive_regime_c_bar_formula(self):
        expected = {40: 73.0, 48: 72.0, 68: 70.0, 84: 68.0}
        for ar, bar in expected.items():
            bars = V.throughput_bars("phase3", False, ar, "full")
            self.assertEqual(bars["decode_tok_s"], bar)
            self.assertEqual(bar, float(math.floor(80 * 12.5 / (12.5 + ar * 0.02618))))
            r = _passing_receipt(mode="full", phase="phase3", p2p=False, ar_count=ar)
            self.assertTrue(self._eval(r), (ar, r["failure_reasons"]))
        r = _passing_receipt(mode="cap", phase="phase3", p2p=False, ar_count=48)
        self.assertTrue(self._eval(r), r["failure_reasons"])

    def test_clause1_mismatch_margin_ge_005_fails(self):
        r = _passing_receipt()
        r["parity"]["prompts"][0]["actual_token_ids"][10] = 99999
        r["parity"]["prompts"][0]["margins"][10] = 0.5
        self._assert_clause_fail(r, "clause1_parity", "clause1")

    def test_clause1_tie_mismatch_needs_dump_proof(self):
        # 1b: tie mismatch without layer tap
        r = _passing_receipt()
        r["parity"]["prompts"][1]["actual_token_ids"][12] = 99999
        r["parity"]["prompts"][1]["margins"][12] = 0.01
        r["dump_layer"] = {"checked": 0, "records": [], "pass": False}
        self._assert_clause_fail(r, "clause1_parity", "tie")
        # 1b: tie with tap exceeding rel_L2
        r2 = _passing_receipt()
        r2["parity"]["prompts"][1]["actual_token_ids"][12] = 99999
        r2["parity"]["prompts"][1]["margins"][12] = 0.01
        r2["dump_layer"]["records"][0]["relative_L2"] = 0.02
        self._assert_clause_fail(r2, "clause1_parity", "tie")
        # 1b: tie with tap exceeding max_abs_lp (Full limit 0.02)
        r3 = _passing_receipt()
        r3["parity"]["prompts"][1]["actual_token_ids"][12] = 99999
        r3["parity"]["prompts"][1]["margins"][12] = 0.01
        r3["dump_layer"]["records"][0]["max_abs"] = 0.03
        self._assert_clause_fail(r3, "clause1_parity", "tie")
        # tie WITH valid dump proof passes clause1 (and whole receipt)
        r4 = _passing_receipt()
        r4["parity"]["prompts"][1]["actual_token_ids"][12] = 99999
        r4["parity"]["prompts"][1]["margins"][12] = 0.01
        self.assertTrue(self._eval(r4), r4["failure_reasons"])

    def test_clause1_logprob_bound_fail_closed(self):
        # mx > limit must fail even when logprob_ok=True or omitted (both modes)
        for mode, limit in (("full", 0.02), ("cap", 0.10)):
            r = _passing_receipt(mode=mode)
            r["parity"]["prompts"][0]["max_abs_chosen_logprob_diff"] = limit + 0.01
            r["parity"]["prompts"][0]["logprob_ok"] = True
            self._assert_clause_fail(r, "clause1_parity", "clause1")
            r2 = _passing_receipt(mode=mode)
            r2["parity"]["prompts"][0]["max_abs_chosen_logprob_diff"] = limit + 0.01
            del r2["parity"]["prompts"][0]["logprob_ok"]
            self._assert_clause_fail(r2, "clause1_parity", "clause1")
            # logprob_ok=False alone also fails closed even with small mx
            r3 = _passing_receipt(mode=mode)
            r3["parity"]["prompts"][0]["max_abs_chosen_logprob_diff"] = 0.0
            r3["parity"]["prompts"][0]["logprob_ok"] = False
            self._assert_clause_fail(r3, "clause1_parity", "clause1")

    def test_clause2_post_boot_io(self):
        r = _passing_receipt(); r["gguf_fd_closed"] = False
        self._assert_clause_fail(r, "clause2_zero_post_boot_io", "clause2")
        r2 = _passing_receipt(); r2["gguf_post_boot_read_bytes"] = 4096
        self._assert_clause_fail(r2, "clause2_zero_post_boot_io", "clause2")
        r3 = _passing_receipt(); r3["rchar_delta"] = 123
        self._assert_clause_fail(r3, "clause2_zero_post_boot_io", "clause2")

    def test_clause3_cgroup(self):
        r = _passing_receipt(); r["cgroup"]["oom_kill"] = 1
        self._assert_clause_fail(r, "clause3_cgroup_safety", "clause3")
        r2 = _passing_receipt(); r2["cgroup"]["memory_peak_mib"] = 27000.0  # < ceiling, violates headroom
        self._assert_clause_fail(r2, "clause3_cgroup_safety", "clause3")

    def test_clause4_vram_and_ledger(self):
        r = _passing_receipt(); r["vram_peak_mib"] = [13888.0, 13887.0]
        self._assert_clause_fail(r, "clause4_vram_ledger", "clause4")
        r2 = _passing_receipt(mode="cap"); r2["vram_peak_mib"] = [9601.0, 9600.0]
        self._assert_clause_fail(r2, "clause4_vram_ledger", "clause4")
        r3 = _passing_receipt(); r3["ledger_mib"] = [13887.0 - 300.0, 13887.0]
        self._assert_clause_fail(r3, "clause4_vram_ledger", "clause4")

    def test_clause5_pinned(self):
        r = _passing_receipt(); r["pinned_mib"] = 513.0
        self._assert_clause_fail(r, "clause5_pinned_ceiling", "clause5")

    def test_clause6_teardown(self):
        r = _passing_receipt(); r["teardown_vram_mib"] = [0, 256]
        self._assert_clause_fail(r, "clause6_teardown", "clause6")

    def test_clause7_graph_sync(self):
        r = _passing_receipt(); r["meta_split1_syncs"] = 1
        self._assert_clause_fail(r, "clause7_graph_sync", "clause7")
        r2 = _passing_receipt(); r2["host_call_overhead_pct"] = 2.5
        self._assert_clause_fail(r2, "clause7_graph_sync", "clause7")
        r3 = _passing_receipt(); r3["host_call_us_per_layer"] = 6.5
        self._assert_clause_fail(r3, "clause7_graph_sync", "clause7")

    def test_clause8_counters(self):
        r = _passing_receipt(); r["moe_telemetry"]["sync_counter"] = None
        self._assert_clause_fail(r, "clause8_counters", "clause8")
        r2 = _passing_receipt(); r2["counters_wired"] = False; r2["moe_telemetry"]["counters_wired"] = False
        self._assert_clause_fail(r2, "clause8_counters", "clause8")
        r3 = _passing_receipt(); r3["moe_telemetry"]["spilled_expert_cpu_fallback_count"] = 1
        self._assert_clause_fail(r3, "clause8_counters", "clause8")
        r4 = _passing_receipt(); r4["moe_telemetry"]["hot_eviction_on_miss_count"] = 1
        self._assert_clause_fail(r4, "clause8_counters", "clause8")

    def test_clause9_throughput_bars(self):
        r = _passing_receipt(); r["throughput"]["full_decode_tok_s"] = 79.0; r["throughput"]["decode_tok_s"] = 79.0
        self._assert_clause_fail(r, "clause9_throughput", "clause9")
        r2 = _passing_receipt(phase="phase2"); r2["throughput"]["pp1024_tok_s"] = 649.0
        self._assert_clause_fail(r2, "clause9_throughput", "clause9", phase="phase2")
        r3 = _passing_receipt(phase="phase3", p2p=False, ar_count=68)
        r3["throughput"]["full_decode_tok_s"] = 69.0; r3["throughput"]["decode_tok_s"] = 69.0
        self._assert_clause_fail(r3, "clause9_throughput", "clause9", phase="phase3")
        r4 = _passing_receipt(); r4["throughput"]["pp1024_tok_s"] = 749.0
        self._assert_clause_fail(r4, "clause9_throughput", "clause9", phase="phase3")

    def test_impossible_formatter_and_append(self):
        r = _passing_receipt()
        r["throughput"]["pp1024_tok_s"] = 100.0
        self.assertFalse(self._eval(r))
        entry = V.format_impossible_entry(r, diagnosis="model-ceiling")
        for needle in ("Status:", "Diagnosis: model-ceiling", "Model/Harness:",
                       "Goal:", "Exact Failing Check + Receipt Path:", "nsys <= 5% residual",
                       "Next Time Try:"):
            self.assertIn(needle, entry)
        self.assertIn("clause9", entry)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "IMPOSSIBLE.md"
            written = V.append_impossible_entry(path, r, diagnosis="model-ceiling")
            self.assertTrue(written)
            self.assertIn("Diagnosis: model-ceiling", path.read_text())
            # Passing receipt: no-op, file untouched
            ok_r = _passing_receipt()
            self.assertTrue(self._eval(ok_r))
            before = path.read_text()
            self.assertEqual(V.append_impossible_entry(path, ok_r), "")
            self.assertEqual(path.read_text(), before)
        with self.assertRaises(ValueError):
            V.format_impossible_entry(r, diagnosis="bogus")


class ProcAndTpMoeTests(unittest.TestCase):
    def test_parse_proc_io_rchar(self):
        text = "rchar: 12345\nwchar: 999\nsyscr: 7\n"
        self.assertEqual(V.parse_proc_io_rchar(text), 12345)
        self.assertIsNone(V.parse_proc_io_rchar("wchar: 1\n"))
        self.assertIsNone(V.parse_proc_io_rchar("rchar: nope\n"))

    def test_open_gguf_fds_from_targets(self):
        targets = ["/tmp/model.gguf", "socket:[123]", "/dev/null", "/kaggle/input/m.gguf"]
        self.assertEqual(V.open_gguf_fds_from_targets(targets),
                         ["/tmp/model.gguf", "/kaggle/input/m.gguf"])
        self.assertEqual(V.open_gguf_fds_from_targets([]), [])
        self.assertTrue(V.gguf_fd_is_closed(__import__("os").getpid()) in (True, False))

    def test_normalize_moe_tp_cache_fields(self):
        raw = {
            "hits": 10, "misses": 2, "h2d_miss_bytes": 2048,
            "pinned_mib": 256, "cold_pool_mib": 6407, "hot_bank_mib": 11061,
            "gguf_fd_closed": True, "gguf_post_boot_read_bytes": 0,
            "sync_counter": 3, "graph_recapture_count": 0,
            "spilled_expert_cpu_fallback_count": 0, "hot_eviction_on_miss_count": 0,
            "exposed_h2d_ms": 2.5,
        }
        out = V.normalize_moe_record(raw)
        self.assertEqual(out["pinned_mib"], 256.0)
        self.assertEqual(out["cold_pool_mib"], 6407.0)
        self.assertEqual(out["hot_bank_mib"], 11061.0)
        self.assertEqual(out["tg_hits"], 10)
        self.assertEqual(out["tg_misses"], 2)
        self.assertEqual(out["h2d_miss_bytes"], 2048)
        self.assertIs(out["gguf_fd_closed"], True)
        self.assertEqual(out["gguf_post_boot_read_bytes"], 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
