package tests

import (
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func TestReceiptLintAdversarialClauseAndTamperGuards(t *testing.T) {
	hw := rlHW(t)
	base := rlPassingReceipt()

	// Valid receipt with natural EOS (<256), non-zero exact-match logprob diff,
	// and pre-latched memory_peak_mib == 30,720 MiB passes all 9 clauses.
	valid := rlClone(t, base)
	p1 := valid["parity"].(map[string]any)["prompts"].([]any)[1].(map[string]any)
	p1["expected_token_ids"] = p1["expected_token_ids"].([]any)[:81]
	p1["actual_token_ids"] = p1["actual_token_ids"].([]any)[:81]
	p1["margins"] = p1["margins"].([]any)[:81]
	p1["eos_reached"] = true
	p1["max_abs_chosen_logprob_diff"] = 0.104
	valid["cgroup"].(map[string]any)["anon_mib"] = 20000.0
	valid["cgroup"].(map[string]any)["file_mib"] = 5600.0
	valid["cgroup"].(map[string]any)["memory_peak_mib"] = 30720.0
	if ok, err := qualify.EvaluateReceiptOK(valid, hw, "phase3"); err != nil || !ok {
		t.Fatalf("valid receipt with EOS + 30720 peak must pass: ok=%v err=%v reasons=%v", ok, err, valid["failure_reasons"])
	}

	prompt0 := func(m map[string]any) map[string]any {
		return m["parity"].(map[string]any)["prompts"].([]any)[0].(map[string]any)
	}
	cases := []struct {
		name   string
		clause string
		mutate func(map[string]any)
	}{
		{
			name:   "truncated_prompt_without_eos",
			clause: "clause1_parity",
			mutate: func(m map[string]any) {
				p := prompt0(m)
				p["expected_token_ids"] = p["expected_token_ids"].([]any)[:81]
				p["actual_token_ids"] = p["actual_token_ids"].([]any)[:81]
			},
		},
		{
			name:   "non_tie_mismatch",
			clause: "clause1_parity",
			mutate: func(m map[string]any) {
				p := prompt0(m)
				p["actual_token_ids"].([]any)[3] = 777
				p["margins"].([]any)[3] = 0.05
			},
		},
		{
			name:   "tie_mismatch_without_dump_proof",
			clause: "clause1_parity",
			mutate: func(m map[string]any) {
				p := prompt0(m)
				p["actual_token_ids"].([]any)[3] = 777
				p["margins"].([]any)[3] = 0.01
			},
		},
		{
			name:   "anon_plus_file_exceeds_25600",
			clause: "clause3_cgroup_safety",
			mutate: func(m map[string]any) {
				cg := m["cgroup"].(map[string]any)
				cg["anon_mib"] = 20000.0
				cg["file_mib"] = 5601.0
			},
		},
		{
			name:   "memory_peak_exceeds_30720",
			clause: "clause3_cgroup_safety",
			mutate: func(m map[string]any) {
				m["cgroup"].(map[string]any)["memory_peak_mib"] = 30721.0
			},
		},
		{
			name:   "oom_kill_nonzero",
			clause: "clause3_cgroup_safety",
			mutate: func(m map[string]any) {
				m["cgroup"].(map[string]any)["oom_kill"] = 1
			},
		},
		{
			name:   "missing_ledger_mib",
			clause: "clause4_vram_ledger",
			mutate: func(m map[string]any) {
				delete(m, "ledger_mib")
			},
		},
		{
			name:   "counters_wired_false",
			clause: "clause8_counters",
			mutate: func(m map[string]any) {
				m["counters_wired"] = false
				m["moe_telemetry"].(map[string]any)["counters_wired"] = false
			},
		},
		{
			name:   "missing_ar_count_regime_c",
			clause: "clause9_throughput",
			mutate: func(m map[string]any) {
				m["p2p_matrix"] = false
				delete(m, "ar_count")
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			m := rlClone(t, base)
			tc.mutate(m)
			ok, err := qualify.EvaluateReceiptOK(m, hw, "phase3")
			if err != nil {
				t.Fatalf("unexpected err: %v", err)
			}
			cr := m["clause_results"].(map[string]bool)
			if ok || cr[tc.clause] {
				t.Fatalf("%s must fail %s: ok=%v cr=%v reasons=%v", tc.name, tc.clause, ok, cr, m["failure_reasons"])
			}
			for name, passed := range cr {
				if name != tc.clause && !passed {
					t.Fatalf("%s caused unexpected extra failure %s: reasons=%v", tc.name, name, m["failure_reasons"])
				}
			}
		})
	}

	// Tampered machine_predicate_evaluation on a v1 receipt must be rejected by CheckReceiptBytes.
	v1 := map[string]any{
		"schema":            "t4x2_run4_phase3_receipt_v1",
		"evidence_label":    "MEASURED",
		"teardown_vram_mib": []any{0, 0},
		"full_cell": map[string]any{
			"pinned_mib":                258.0,
			"gguf_fd_closed":            1,
			"gguf_post_boot_read_bytes": 0,
			"rchar_delta_post_workload": 0,
			"teardown_vram_mib":         []any{0, 0},
		},
		"machine_predicate_evaluation": map[string]any{
			"ok":             true,
			"profile":        "phase3",
			"clauses_passed": 9,
			"clause_results": map[string]any{},
			"failed_clauses": []any{},
		},
	}
	errs := qualify.CheckReceiptBytes("run_tampered_v1_receipt.json", rlMarshal(t, v1), false, hw)
	if !strings.Contains(rlJoinErrs(errs), "machine_predicate_evaluation.ok=True != evaluate_receipt_ok False") {
		t.Fatalf("tampered v1 errs=%v", errs)
	}
}
