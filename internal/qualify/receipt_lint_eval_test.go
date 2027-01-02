package qualify_test

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func v1FullCellFixture() map[string]any {
	mkIDs := func(n int) []any {
		out := make([]any, n)
		for i := range out {
			out[i] = float64(i + 1)
		}
		return out
	}
	mkMargins := func(n int) []any {
		out := make([]any, n)
		for i := range out {
			out[i] = 1.0
		}
		return out
	}
	mkPrompt := func(id string, n int, eos bool, lpDiff float64) map[string]any {
		p := map[string]any{
			"id":                          id,
			"expected_token_ids":          mkIDs(n),
			"actual_token_ids":            mkIDs(n),
			"margins":                     mkMargins(n),
			"first_diff":                  -1,
			"max_abs_chosen_logprob_diff": lpDiff,
			"predicted_n":                 n,
		}
		if eos {
			p["eos_reached"] = true
		}
		return p
	}
	return map[string]any{
		"schema":            "t4x2_run4_phase3_receipt_v1",
		"evidence_label":    "MEASURED",
		"teardown_vram_mib": []any{0, 0},
		"p2p_matrix":        true,
		"ar_count":          40,
		"full_cell": map[string]any{
			"pinned_mib":                258.0,
			"gguf_fd_closed":            1,
			"gguf_post_boot_read_bytes": 0,
			"rchar_delta_post_workload": 0,
			"peak_vram_mib":             map[string]any{"gpu0": 13525.0, "gpu1": 13525.0},
			"ledger_mib":                []any{13500.0, 13500.0},
			"teardown_vram_mib":         []any{0, 0},
			"host_call_overhead_pct":    1.5,
			"host_call_us_per_layer":    2.1,
			"cgroup": map[string]any{
				"anon_bytes":        float64(15421 * 1048576),
				"file_bytes":        float64(2062 * 1048576),
				"memory_peak_bytes": float64(30720 * 1048576),
				"oom_kill_delta":    0,
			},
			"parity": map[string]any{
				"prompts": []any{
					mkPrompt("p1_short", 256, false, 0.056),
					mkPrompt("p2_math", 81, true, 0.104),
					mkPrompt("p3_code", 256, false, 0.027),
				},
			},
			"obs_final": map[string]any{
				"sync_counter":                      0,
				"graph_recapture_count":             0,
				"spilled_expert_cpu_fallback_count": 0,
				"hot_eviction_on_miss_count":        0,
				"exposed_h2d_ms":                    1.2,
				"counters_wired":                    true,
				"gguf_fd_closed":                    1,
				"gguf_post_boot_read_bytes":         0,
			},
			"throughput": map[string]any{
				"decode256_tok_s": []any{82.0, 81.0, 83.0},
				"pp256":           map[string]any{"tok_s": 360.0},
				"pp1024":          map[string]any{"tok_s": 760.0},
			},
		},
	}
}

func cloneV1(t *testing.T, m map[string]any) map[string]any {
	t.Helper()
	raw, err := json.Marshal(m)
	if err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var out map[string]any
	if err := dec.Decode(&out); err != nil {
		t.Fatal(err)
	}
	return out
}

func TestNormalizeCommittedV1ReceiptPassesAll9Clauses(t *testing.T) {
	data := cloneV1(t, v1FullCellFixture())
	profile, rec, has := qualify.NormalizeCommittedV1Receipt(data, "full_cell")
	if !has || profile != "phase3" {
		t.Fatalf("profile=%q has=%v want phase3/true", profile, has)
	}
	if rec["p2p_matrix"] != true {
		t.Fatalf("p2p_matrix=%v want true", rec["p2p_matrix"])
	}
	if rec["counters_wired"] != true {
		t.Fatalf("counters_wired=%v want true", rec["counters_wired"])
	}
	if rec["ledger_mib"] == nil || rec["host_call_overhead_pct"] == nil || rec["host_call_us_per_layer"] == nil || rec["ar_count"] == nil {
		t.Fatalf("telemetry dropped: ledger=%v hc_pct=%v hc_us=%v ar=%v",
			rec["ledger_mib"], rec["host_call_overhead_pct"], rec["host_call_us_per_layer"], rec["ar_count"])
	}
	if !evalReceipt(t, rec, profile) {
		t.Fatalf("valid normalized v1 receipt must pass all 9 clauses: %v", rec["failure_reasons"])
	}

	ev, err := qualify.MachinePredicateEvaluation(data, hwFixture)
	if err != nil || ev == nil || !ev.OK || ev.ClausesPassed != 9 || len(ev.FailedClauses) != 0 {
		t.Fatalf("MachinePredicateEvaluation=%+v err=%v want all 9 pass", ev, err)
	}
}

func TestNormalizeCommittedV1ReceiptAdversarialFailClosed(t *testing.T) {
	fullCell := func(d map[string]any) map[string]any { return d["full_cell"].(map[string]any) }
	promptAt := func(d map[string]any, idx int) map[string]any {
		return fullCell(d)["parity"].(map[string]any)["prompts"].([]any)[idx].(map[string]any)
	}

	cases := []struct {
		name   string
		clause string
		mutate func(map[string]any)
	}{
		{
			name:   "truncated_prompt_without_eos",
			clause: "clause1_parity",
			mutate: func(d map[string]any) {
				delete(promptAt(d, 1), "eos_reached")
			},
		},
		{
			name:   "non_tie_mismatch_margin_ge_005",
			clause: "clause1_parity",
			mutate: func(d map[string]any) {
				p := promptAt(d, 0)
				p["actual_token_ids"].([]any)[5] = 99999
				p["margins"].([]any)[5] = 0.05
			},
		},
		{
			name:   "tie_mismatch_without_dump_proof",
			clause: "clause1_parity",
			mutate: func(d map[string]any) {
				p := promptAt(d, 0)
				p["actual_token_ids"].([]any)[5] = 99999
				p["margins"].([]any)[5] = 0.01
			},
		},
		{
			name:   "anon_plus_file_over_25600",
			clause: "clause3_cgroup_safety",
			mutate: func(d map[string]any) {
				cg := fullCell(d)["cgroup"].(map[string]any)
				cg["anon_bytes"] = float64(23000 * 1048576)
				cg["file_bytes"] = float64(2601 * 1048576)
			},
		},
		{
			name:   "memory_peak_over_30720",
			clause: "clause3_cgroup_safety",
			mutate: func(d map[string]any) {
				fullCell(d)["cgroup"].(map[string]any)["memory_peak_bytes"] = float64(30721 * 1048576)
			},
		},
		{
			name:   "oom_kill_gt_0",
			clause: "clause3_cgroup_safety",
			mutate: func(d map[string]any) {
				fullCell(d)["cgroup"].(map[string]any)["oom_kill_delta"] = 1
			},
		},
		{
			name:   "missing_ledger_mib",
			clause: "clause4_vram_ledger",
			mutate: func(d map[string]any) {
				delete(fullCell(d), "ledger_mib")
			},
		},
		{
			name:   "counters_wired_false",
			clause: "clause8_counters",
			mutate: func(d map[string]any) {
				fullCell(d)["obs_final"].(map[string]any)["counters_wired"] = false
			},
		},
		{
			name:   "counters_wired_omitted",
			clause: "clause8_counters",
			mutate: func(d map[string]any) {
				delete(fullCell(d)["obs_final"].(map[string]any), "counters_wired")
			},
		},
		{
			name:   "missing_ar_count_regime_c",
			clause: "clause9_throughput",
			mutate: func(d map[string]any) {
				d["p2p_matrix"] = false
				delete(d, "ar_count")
			},
		},
		{
			name:   "missing_host_call_us_per_layer",
			clause: "clause7_graph_sync",
			mutate: func(d map[string]any) {
				delete(fullCell(d), "host_call_us_per_layer")
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			data := cloneV1(t, v1FullCellFixture())
			tc.mutate(data)
			ev, err := qualify.MachinePredicateEvaluation(data, hwFixture)
			if err != nil || ev == nil {
				t.Fatalf("ev=%v err=%v", ev, err)
			}
			if ev.OK || ev.ClauseResults[tc.clause] {
				t.Fatalf("%s must fail %s: ev=%+v", tc.name, tc.clause, ev)
			}
			for name, passed := range ev.ClauseResults {
				if name != tc.clause && !passed {
					t.Fatalf("%s caused unexpected extra failure %s: ev=%+v", tc.name, name, ev)
				}
			}
		})
	}
}

func TestNormalizeCommittedV1ReceiptRegimeCWithArCount(t *testing.T) {
	data := cloneV1(t, v1FullCellFixture())
	data["p2p_matrix"] = false
	data["ar_count"] = 40 // Regime C bar: floor(80*12.5/(12.5+40*0.02618)) = 73, pp256=340, pp1024=700
	thr := data["full_cell"].(map[string]any)["throughput"].(map[string]any)
	thr["decode256_tok_s"] = []any{73.0, 74.0, 75.0}
	thr["pp256"] = map[string]any{"tok_s": 340.0}
	thr["pp1024"] = map[string]any{"tok_s": 700.0}
	ev, err := qualify.MachinePredicateEvaluation(data, hwFixture)
	if err != nil || ev == nil || !ev.OK || ev.ClausesPassed != 9 {
		t.Fatalf("Regime C with ar_count=40 should pass all 9 clauses: ev=%+v err=%v", ev, err)
	}
}

func TestRun4FullCellCgroupPassesWhileCap20FailsClosed(t *testing.T) {
	root := qualifyRepoRoot(t)
	raw, err := os.ReadFile(filepath.Join(root, "t4x2-kaggle-engine", "bench", "run4_phase3_receipt.json"))
	if err != nil {
		t.Fatal(err)
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var data map[string]any
	if err := dec.Decode(&data); err != nil {
		t.Fatal(err)
	}
	profile, fullRec, has := qualify.NormalizeCommittedV1Receipt(data, "full_cell")
	if !has || profile != "phase3" {
		t.Fatalf("profile=%q has=%v", profile, has)
	}
	_, _ = qualify.EvaluateReceiptOK(fullRec, hwFixture, profile)
	if !fullRec["clause_results"].(map[string]bool)["clause3_cgroup_safety"] {
		t.Fatalf("run4 full_cell clause3_cgroup_safety should pass with pre-latched 30720 MiB peak: %v", fullRec["failure_reasons"])
	}
	_, capRec, _ := qualify.NormalizeCommittedV1Receipt(data, "cap20_cell")
	_, _ = qualify.EvaluateReceiptOK(capRec, hwFixture, profile)
	if capRec["clause_results"].(map[string]bool)["clause3_cgroup_safety"] {
		t.Fatalf("run4 cap20_cell missing memory_peak_bytes must fail clause3_cgroup_safety")
	}
}
