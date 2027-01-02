package qualify_test

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

var hwFixture = map[string]any{
	"vram_per_gpu_mib":         14911,
	"vram_safety_headroom_mib": 1024,
	"safety_ceiling_mib":       13887,
	"engine_cap20_guard_mib":   9600,
	"ring_min_mib":             128,
	"pinned_hard_cap_mib":      3072,
	"host_ram_ceiling_mib":     30720,
	"host_ram_headroom_mib":    5120,
	"gpu_count":                2,
}

func passingReceipt(mode, phase string, p2p bool, arCount int64) map[string]any {
	arP := &arCount
	bars, err := qualify.ThroughputBarsFor(phase, p2p, arP, mode)
	if err != nil {
		panic(err)
	}
	peak := 13887.0
	if mode == "cap" {
		peak = 9600.0
	}
	ids := make([]any, 256)
	margins := make([]any, 256)
	for i := range ids {
		ids[i] = float64(i)
		margins[i] = 1.0
	}
	prompt := func(id string) map[string]any {
		expIDs := append([]any{}, ids...)
		actIDs := append([]any{}, ids...)
		return map[string]any{
			"id": id, "expected_token_ids": expIDs, "actual_token_ids": actIDs,
			"margins": margins, "expected_token_count": 256, "actual_token_count": 256,
			"exact_token_match": true, "logprob_ok": true,
			"max_abs_chosen_logprob_diff": 0.0, "ok": true, "failures": []any{},
		}
	}
	pp256 := 400.0
	if bars.PP256TokS != nil {
		pp256 = *bars.PP256TokS
	}
	var fullDecode, capDecode any
	if mode == "full" {
		fullDecode = bars.DecodeTokS
	} else {
		capDecode = bars.DecodeTokS
	}
	return map[string]any{
		"schema": "t4x2_verify_e2e_receipt_v1", "model": "nemochonk",
		"mode": mode, "phase_profile": phase, "p2p_matrix": p2p, "ar_count": arCount,
		"parity": map[string]any{
			"mode": mode, "pass": true, "failures": []any{},
			"prompts": []any{prompt("p0"), prompt("p1"), prompt("p2")},
		},
		"dump_layer": map[string]any{
			"checked": 1, "pass": true,
			"records": []any{map[string]any{"layer": 0, "relative_L2": 0.001, "max_abs": 0.001}},
		},
		"gguf_fd_closed": true, "gguf_post_boot_read_bytes": 0, "rchar_delta": 0,
		"cgroup": map[string]any{
			"oom_kill": 0, "anon_mib": 4096.0, "file_mib": 4096.0, "memory_peak_mib": 10240.0,
		},
		"vram_peak_mib": []any{peak, peak}, "ledger_mib": []any{peak, peak},
		"pinned_mib": 256.0, "teardown_vram_mib": []any{0, 0},
		"meta_split1_syncs": 0, "host_call_overhead_pct": 1.0, "host_call_us_per_layer": 3.0,
		"counters_wired": true,
		"moe_telemetry": map[string]any{
			"sync_counter": 12, "graph_recapture_count": 0,
			"spilled_expert_cpu_fallback_count": 0, "hot_eviction_on_miss_count": 0,
			"exposed_h2d_ms": 1.5, "counters_wired": true,
		},
		"throughput": map[string]any{
			"full_decode_tok_s": fullDecode, "cap20_decode_tok_s": capDecode,
			"decode_tok_s": bars.DecodeTokS, "pp256_tok_s": pp256, "pp1024_tok_s": bars.PP1024TokS,
		},
		"receipt_path": "receipt.json",
	}
}

func evalReceipt(t *testing.T, receipt map[string]any, phase string) bool {
	t.Helper()
	if phase == "" {
		phase, _ = receipt["phase_profile"].(string)
	}
	hw := map[string]any{}
	for k, v := range hwFixture {
		hw[k] = v
	}
	ok, err := qualify.EvaluateReceiptOK(receipt, hw, phase)
	if err != nil {
		t.Fatalf("EvaluateReceiptOK: %v", err)
	}
	return ok
}

func assertClauseFail(t *testing.T, receipt map[string]any, clauseKey, needle, phase string) {
	t.Helper()
	if evalReceipt(t, receipt, phase) {
		t.Fatalf("expected fail for %s: reasons=%v", clauseKey, receipt["failure_reasons"])
	}
	if receipt["ok"] != false {
		t.Fatalf("ok must be false: %v", receipt["ok"])
	}
	cr := receipt["clause_results"].(map[string]bool)
	if cr[clauseKey] {
		t.Fatalf("clause %s must fail: %v", clauseKey, cr)
	}
	for _, r := range receipt["failure_reasons"].([]string) {
		if strings.Contains(r, needle) {
			return
		}
	}
	t.Fatalf("failure_reasons=%v missing needle %q", receipt["failure_reasons"], needle)
}

func receiptPrompt(receipt map[string]any, p int) map[string]any {
	prompts := receipt["parity"].(map[string]any)["prompts"].([]any)
	return prompts[p].(map[string]any)
}

func receiptMoe(receipt map[string]any) map[string]any {
	return receipt["moe_telemetry"].(map[string]any)
}

func TestReceiptPositivePhase3FullRegimeAB(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	if !evalReceipt(t, r, "") || r["ok"] != true {
		t.Fatalf("ok=%v reasons=%v", r["ok"], r["failure_reasons"])
	}
	if len(r["failure_reasons"].([]string)) != 0 {
		t.Fatalf("reasons=%v", r["failure_reasons"])
	}
}

func TestReceiptPositivePhase3CapRegimeAB(t *testing.T) {
	r := passingReceipt("cap", "phase3", true, 40)
	if !evalReceipt(t, r, "") {
		t.Fatalf("reasons=%v", r["failure_reasons"])
	}
}

func TestReceiptPositivePhase2FullAndCap(t *testing.T) {
	for _, mode := range []string{"full", "cap"} {
		r := passingReceipt(mode, "phase2", true, 40)
		if r["throughput"].(map[string]any)["pp1024_tok_s"] != 650.0 {
			t.Fatalf("%s pp1024=%v", mode, r["throughput"])
		}
		if !evalReceipt(t, r, "") {
			t.Fatalf("%s reasons=%v", mode, r["failure_reasons"])
		}
	}
}

func TestReceiptPositiveRegimeCBarFormula(t *testing.T) {
	want := map[int64]float64{40: 73, 48: 72, 68: 70, 84: 68}
	for ar, bar := range want {
		bars, err := qualify.ThroughputBarsFor("phase3", false, &ar, "full")
		if err != nil {
			t.Fatal(err)
		}
		if bars.DecodeTokS != bar {
			t.Fatalf("ar=%d bar=%v want %v", ar, bars.DecodeTokS, bar)
		}
		r := passingReceipt("full", "phase3", false, ar)
		if !evalReceipt(t, r, "") {
			t.Fatalf("ar=%d reasons=%v", ar, r["failure_reasons"])
		}
	}
	r := passingReceipt("cap", "phase3", false, 48)
	if !evalReceipt(t, r, "") {
		t.Fatalf("cap regime C reasons=%v", r["failure_reasons"])
	}
}

func TestClause1MismatchMarginGE005Fails(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	p0 := receiptPrompt(r, 0)
	p0["actual_token_ids"].([]any)[10] = 99999
	p0["margins"].([]any)[10] = 0.5
	assertClauseFail(t, r, "clause1_parity", "clause1", "")
}

func TestClause1TieMismatchNeedsDumpProof(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	p1 := receiptPrompt(r, 1)
	ids := append([]any{}, p1["actual_token_ids"].([]any)...)
	ids[12] = 99999
	p1["actual_token_ids"] = ids
	margins := append([]any{}, p1["margins"].([]any)...)
	margins[12] = 0.01
	p1["margins"] = margins
	r["dump_layer"] = map[string]any{"checked": 0, "records": []any{}, "pass": false}
	assertClauseFail(t, r, "clause1_parity", "tie", "")

	r2 := passingReceipt("full", "phase3", true, 40)
	p2 := receiptPrompt(r2, 1)
	ids2 := append([]any{}, p2["actual_token_ids"].([]any)...)
	ids2[12] = 99999
	p2["actual_token_ids"] = ids2
	m2 := append([]any{}, p2["margins"].([]any)...)
	m2[12] = 0.01
	p2["margins"] = m2
	r2["dump_layer"].(map[string]any)["records"].([]any)[0].(map[string]any)["relative_L2"] = 0.02
	assertClauseFail(t, r2, "clause1_parity", "tie", "")

	r3 := passingReceipt("full", "phase3", true, 40)
	p3 := receiptPrompt(r3, 1)
	ids3 := append([]any{}, p3["actual_token_ids"].([]any)...)
	ids3[12] = 99999
	p3["actual_token_ids"] = ids3
	m3 := append([]any{}, p3["margins"].([]any)...)
	m3[12] = 0.01
	p3["margins"] = m3
	r3["dump_layer"].(map[string]any)["records"].([]any)[0].(map[string]any)["max_abs"] = 0.03
	assertClauseFail(t, r3, "clause1_parity", "tie", "")

	// Tie WITH valid dump proof passes clause1 (and whole receipt).
	r4 := passingReceipt("full", "phase3", true, 40)
	p4 := receiptPrompt(r4, 1)
	ids4 := append([]any{}, p4["actual_token_ids"].([]any)...)
	ids4[12] = 99999
	p4["actual_token_ids"] = ids4
	m4 := append([]any{}, p4["margins"].([]any)...)
	m4[12] = 0.01
	p4["margins"] = m4
	if !evalReceipt(t, r4, "") {
		t.Fatalf("tie with dump proof must pass: %v", r4["failure_reasons"])
	}
}

func TestClause1LogprobBoundFailClosed(t *testing.T) {
	mkTie := func(r map[string]any) map[string]any {
		p0 := receiptPrompt(r, 0)
		ids := append([]any{}, p0["actual_token_ids"].([]any)...)
		ids[10] = 99999
		p0["actual_token_ids"] = ids
		margins := append([]any{}, p0["margins"].([]any)...)
		margins[10] = 0.01
		p0["margins"] = margins
		return p0
	}
	for _, tc := range []struct {
		mode  string
		limit float64
	}{{"full", 0.02}, {"cap", 0.10}} {
		// Exact greedy match passes even when max_abs_chosen_logprob_diff > limit.
		rExact := passingReceipt(tc.mode, "phase3", true, 40)
		pExact := receiptPrompt(rExact, 0)
		pExact["max_abs_chosen_logprob_diff"] = tc.limit + 0.05
		pExact["logprob_ok"] = false
		if !evalReceipt(t, rExact, "") {
			t.Fatalf("%s exact greedy match must pass with logprob delta: %v", tc.mode, rExact["failure_reasons"])
		}

		// Tie mismatch with max_abs > limit fails closed even if logprob_ok=true.
		r := passingReceipt(tc.mode, "phase3", true, 40)
		p0 := mkTie(r)
		p0["max_abs_chosen_logprob_diff"] = tc.limit + 0.01
		p0["logprob_ok"] = true
		assertClauseFail(t, r, "clause1_parity", "clause1", "")

		// Tie mismatch with max_abs > limit and omitted logprob_ok fails closed.
		r2 := passingReceipt(tc.mode, "phase3", true, 40)
		p2 := mkTie(r2)
		p2["max_abs_chosen_logprob_diff"] = tc.limit + 0.01
		delete(p2, "logprob_ok")
		assertClauseFail(t, r2, "clause1_parity", "clause1", "")

		// Tie mismatch with logprob_ok=false fails closed.
		r3 := passingReceipt(tc.mode, "phase3", true, 40)
		p3 := mkTie(r3)
		p3["max_abs_chosen_logprob_diff"] = 0.0
		p3["logprob_ok"] = false
		assertClauseFail(t, r3, "clause1_parity", "clause1", "")
	}
}

func TestClause1NaturalEOSUnder256(t *testing.T) {
	// Natural EOS at 81 tokens with matching length passes.
	r := passingReceipt("full", "phase3", true, 40)
	p1 := receiptPrompt(r, 1)
	p1["expected_token_ids"] = p1["expected_token_ids"].([]any)[:81]
	p1["actual_token_ids"] = p1["actual_token_ids"].([]any)[:81]
	p1["margins"] = p1["margins"].([]any)[:81]
	p1["eos_reached"] = true
	p1["max_abs_chosen_logprob_diff"] = 0.104
	if !evalReceipt(t, r, "") {
		t.Fatalf("natural EOS under 256 must pass: %v", r["failure_reasons"])
	}

	// Truncated prompt under 256 without eos_reached fails closed.
	r2 := passingReceipt("full", "phase3", true, 40)
	p2 := receiptPrompt(r2, 1)
	p2["expected_token_ids"] = p2["expected_token_ids"].([]any)[:81]
	p2["actual_token_ids"] = p2["actual_token_ids"].([]any)[:81]
	assertClauseFail(t, r2, "clause1_parity", "eos_reached", "")

	// Natural EOS with mismatched length fails closed.
	r3 := passingReceipt("full", "phase3", true, 40)
	p3 := receiptPrompt(r3, 1)
	p3["expected_token_ids"] = p3["expected_token_ids"].([]any)[:81]
	p3["actual_token_ids"] = p3["actual_token_ids"].([]any)[:80]
	p3["eos_reached"] = true
	assertClauseFail(t, r3, "clause1_parity", "clause1", "")
}

func TestClause2PostBootIO(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	r["gguf_fd_closed"] = false
	assertClauseFail(t, r, "clause2_zero_post_boot_io", "clause2", "")
	r2 := passingReceipt("full", "phase3", true, 40)
	r2["gguf_post_boot_read_bytes"] = 4096
	assertClauseFail(t, r2, "clause2_zero_post_boot_io", "clause2", "")
	r3 := passingReceipt("full", "phase3", true, 40)
	r3["rchar_delta"] = 123
	assertClauseFail(t, r3, "clause2_zero_post_boot_io", "clause2", "")
}

func TestClause3Cgroup(t *testing.T) {
	// Pre-latched memory_peak_mib at ceiling (30,720 MiB) passes when anon+file <= 25,600.
	rOK := passingReceipt("full", "phase3", true, 40)
	rOK["cgroup"].(map[string]any)["anon_mib"] = 20000.0
	rOK["cgroup"].(map[string]any)["file_mib"] = 5600.0
	rOK["cgroup"].(map[string]any)["memory_peak_mib"] = 30720.0
	if !evalReceipt(t, rOK, "") {
		t.Fatalf("pre-latched 30720 MiB peak with 25600 MiB live must pass: %v", rOK["failure_reasons"])
	}

	r := passingReceipt("full", "phase3", true, 40)
	r["cgroup"].(map[string]any)["oom_kill"] = 1
	assertClauseFail(t, r, "clause3_cgroup_safety", "clause3", "")

	r2 := passingReceipt("full", "phase3", true, 40)
	r2["cgroup"].(map[string]any)["memory_peak_mib"] = 30721.0 // exceeds ceiling (30720)
	assertClauseFail(t, r2, "clause3_cgroup_safety", "clause3", "")

	r3 := passingReceipt("full", "phase3", true, 40)
	r3["cgroup"].(map[string]any)["anon_mib"] = 20000.0
	r3["cgroup"].(map[string]any)["file_mib"] = 5601.0 // anon+file exceeds ceiling-headroom (25600)
	assertClauseFail(t, r3, "clause3_cgroup_safety", "clause3", "")
}

func TestClause4VRAMAndLedger(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	r["vram_peak_mib"] = []any{13888.0, 13887.0}
	assertClauseFail(t, r, "clause4_vram_ledger", "clause4", "")
	r2 := passingReceipt("cap", "phase3", true, 40)
	r2["vram_peak_mib"] = []any{9601.0, 9600.0}
	assertClauseFail(t, r2, "clause4_vram_ledger", "clause4", "")
	r3 := passingReceipt("full", "phase3", true, 40)
	r3["ledger_mib"] = []any{13887.0 - 300.0, 13887.0}
	assertClauseFail(t, r3, "clause4_vram_ledger", "clause4", "")
}

func TestClause5Pinned(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	r["pinned_mib"] = 513.0
	assertClauseFail(t, r, "clause5_pinned_ceiling", "clause5", "")
}

func TestClause6Teardown(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	r["teardown_vram_mib"] = []any{0, 256}
	assertClauseFail(t, r, "clause6_teardown", "clause6", "")
}

func TestClause7GraphSync(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	r["meta_split1_syncs"] = 1
	assertClauseFail(t, r, "clause7_graph_sync", "clause7", "")
	r2 := passingReceipt("full", "phase3", true, 40)
	r2["host_call_overhead_pct"] = 2.5
	assertClauseFail(t, r2, "clause7_graph_sync", "clause7", "")
	r3 := passingReceipt("full", "phase3", true, 40)
	r3["host_call_us_per_layer"] = 6.5
	assertClauseFail(t, r3, "clause7_graph_sync", "clause7", "")
}

func TestClause8Counters(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	receiptMoe(r)["sync_counter"] = nil
	assertClauseFail(t, r, "clause8_counters", "clause8", "")
	r2 := passingReceipt("full", "phase3", true, 40)
	r2["counters_wired"] = false
	receiptMoe(r2)["counters_wired"] = false
	assertClauseFail(t, r2, "clause8_counters", "clause8", "")
	r3 := passingReceipt("full", "phase3", true, 40)
	receiptMoe(r3)["spilled_expert_cpu_fallback_count"] = 1
	assertClauseFail(t, r3, "clause8_counters", "clause8", "")
	r4 := passingReceipt("full", "phase3", true, 40)
	receiptMoe(r4)["hot_eviction_on_miss_count"] = 1
	assertClauseFail(t, r4, "clause8_counters", "clause8", "")
}

func TestClause9ThroughputBars(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	r["throughput"].(map[string]any)["full_decode_tok_s"] = 79.0
	r["throughput"].(map[string]any)["decode_tok_s"] = 79.0
	assertClauseFail(t, r, "clause9_throughput", "clause9", "")
	r2 := passingReceipt("full", "phase2", true, 40)
	r2["throughput"].(map[string]any)["pp1024_tok_s"] = 649.0
	assertClauseFail(t, r2, "clause9_throughput", "clause9", "phase2")
	r3 := passingReceipt("full", "phase3", false, 68)
	r3["throughput"].(map[string]any)["full_decode_tok_s"] = 69.0
	r3["throughput"].(map[string]any)["decode_tok_s"] = 69.0
	assertClauseFail(t, r3, "clause9_throughput", "clause9", "phase3")
	r4 := passingReceipt("full", "phase3", true, 40)
	r4["throughput"].(map[string]any)["pp1024_tok_s"] = 749.0
	assertClauseFail(t, r4, "clause9_throughput", "clause9", "phase3")
}

func TestImpossibleFormatterAndAppend(t *testing.T) {
	r := passingReceipt("full", "phase3", true, 40)
	r["throughput"].(map[string]any)["pp1024_tok_s"] = 100.0
	if evalReceipt(t, r, "") {
		t.Fatal("expected clause9 failure")
	}
	entry, err := qualify.FormatImpossibleEntry(r, "model-ceiling", "", "")
	if err != nil {
		t.Fatal(err)
	}
	for _, needle := range []string{"Status:", "Diagnosis: model-ceiling", "Model/Harness:",
		"Goal:", "Exact Failing Check + Receipt Path:", "nsys <= 5% residual", "Next Time Try:"} {
		if !strings.Contains(entry, needle) {
			t.Fatalf("entry missing %q:\n%s", needle, entry)
		}
	}
	if !strings.Contains(entry, "clause9") {
		t.Fatalf("entry must name clause9:\n%s", entry)
	}
	path := filepath.Join(t.TempDir(), "IMPOSSIBLE.md")
	written, err := qualify.AppendImpossibleEntry(path, r, "model-ceiling", "", "")
	if err != nil || written == "" {
		t.Fatalf("append: written=%q err=%v", written, err)
	}
	raw, _ := os.ReadFile(path)
	if !strings.Contains(string(raw), "Diagnosis: model-ceiling") {
		t.Fatalf("file=%s", raw)
	}
	// Passing receipt: no-op, file untouched.
	okR := passingReceipt("full", "phase3", true, 40)
	if !evalReceipt(t, okR, "") {
		t.Fatal("passing receipt must eval ok")
	}
	before, _ := os.ReadFile(path)
	again, err := qualify.AppendImpossibleEntry(path, okR, "", "", "")
	if err != nil || again != "" {
		t.Fatalf("passing append must be no-op: %q %v", again, err)
	}
	after, _ := os.ReadFile(path)
	if string(before) != string(after) {
		t.Fatal("passing append touched file")
	}
	if _, err := qualify.FormatImpossibleEntry(r, "bogus", "", ""); err == nil {
		t.Fatal("bogus diagnosis must error")
	}
}
