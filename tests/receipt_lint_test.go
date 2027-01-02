package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func rlBenchDir(t *testing.T) string {
	t.Helper()
	return filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "bench")
}

func rlHW(t *testing.T) map[string]any {
	t.Helper()
	hw, err := qualify.LoadHardwareConfig(filepath.Join(repoRoot(t), "configs", "hardware", "t4x2.json"))
	if err != nil {
		t.Fatal(err)
	}
	return hw
}

func rlDecode(t *testing.T, raw []byte) map[string]any {
	t.Helper()
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		t.Fatal(err)
	}
	m, ok := v.(map[string]any)
	if !ok {
		t.Fatalf("root is %T", v)
	}
	return m
}

func rlReadReceipt(t *testing.T, path string) map[string]any {
	t.Helper()
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	return rlDecode(t, raw)
}

func rlMarshal(t *testing.T, data map[string]any) []byte {
	t.Helper()
	b, err := json.Marshal(data)
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func rlJoinErrs(errs []string) string { return strings.Join(errs, "\n") }

var rlReceiptNames = []string{
	"m1_physics_receipt.json", "m2_qwen36_receipt.json", "m3_nemochonk_receipt.json",
	"run1a_phase05b_spike_receipt.json", "run1b_phase1_receipt.json",
	"run3_phase2_receipt.json", "run4_phase3_receipt.json",
}

// Golden: python3 lint_receipts.py -> PASS (7 receipts), exit 0.
func TestReceiptLintCommittedReceiptsPass(t *testing.T) {
	bench := rlBenchDir(t)
	for _, name := range rlReceiptNames {
		if _, err := os.Stat(filepath.Join(bench, name)); err != nil {
			t.Fatalf("committed receipt %s: %v", name, err)
		}
	}
	for _, args := range [][]string{{bench}, nil} {
		checked, errs, fatal := qualify.LintReceipts(args, false)
		if fatal != "" || len(errs) != 0 {
			t.Fatalf("args=%v fatal=%q errs=%v", args, fatal, errs)
		}
		if len(checked) != 7 {
			t.Fatalf("args=%v checked=%d want 7 (%v)", args, len(checked), checked)
		}
	}
	hw := rlHW(t)
	for _, name := range rlReceiptNames {
		if errs := qualify.CheckReceiptFile(filepath.Join(bench, name), false, hw); len(errs) != 0 {
			t.Fatalf("%s: %v", name, errs)
		}
	}
}

// Golden machine evaluations frozen from lint_receipts.machine_predicate_evaluation.
func TestReceiptLintMachineGoldens(t *testing.T) {
	bench := rlBenchDir(t)
	hw := rlHW(t)
	wantClauses := map[string]bool{
		"clause1_parity": false, "clause2_zero_post_boot_io": true,
		"clause3_cgroup_safety": false, "clause4_vram_ledger": false,
		"clause5_pinned_ceiling": true, "clause6_teardown": true,
		"clause7_graph_sync": false, "clause8_counters": false,
		"clause9_throughput": false,
	}
	wantFailed := []string{"clause1_parity", "clause3_cgroup_safety", "clause4_vram_ledger", "clause7_graph_sync", "clause8_counters", "clause9_throughput"}
	for name, profile := range map[string]string{
		"run3_phase2_receipt.json": "phase2",
		"run4_phase3_receipt.json": "phase3",
	} {
		data := rlReadReceipt(t, filepath.Join(bench, name))
		ev, err := qualify.MachinePredicateEvaluation(data, hw)
		if err != nil || ev == nil {
			t.Fatalf("%s: ev=%v err=%v", name, ev, err)
		}
		if ev.OK || ev.Profile != profile || ev.ClausesPassed != 3 ||
			!reflect.DeepEqual(ev.ClauseResults, wantClauses) ||
			!reflect.DeepEqual(ev.FailedClauses, wantFailed) {
			t.Fatalf("%s: %+v", name, ev)
		}
	}
	// Non run3/run4 receipts have no machine profile.
	for _, name := range []string{"m1_physics_receipt.json", "run1a_phase05b_spike_receipt.json"} {
		data := rlReadReceipt(t, filepath.Join(bench, name))
		if ev, err := qualify.MachinePredicateEvaluation(data, hw); ev != nil || err != nil {
			t.Fatalf("%s: ev=%v err=%v want nil", name, ev, err)
		}
	}
}

func TestReceiptLintSecretPatternsAllFail(t *testing.T) {
	if len(qualify.SecretPatterns) != 7 {
		t.Fatalf("patterns=%d want 7", len(qualify.SecretPatterns))
	}
	for _, pat := range qualify.SecretPatterns {
		raw := []byte(fmt.Sprintf(`{"note":%q}`, pat))
		errs := qualify.CheckReceiptBytes("x.json", raw, false, nil)
		want := "forbidden secret/URL pattern '" + pat + "'"
		if len(errs) != 1 || !strings.Contains(errs[0], want) {
			t.Fatalf("pattern %q: errs=%v want %q", pat, errs, want)
		}
	}
	// Case-insensitive (text is lowered before matching).
	for _, upper := range []string{"TOKEN=ABC", "KAGGLE.COM/KERNELS", "Bearer xyz"} {
		raw := []byte(fmt.Sprintf(`{"note":%q}`, upper))
		if errs := qualify.CheckReceiptBytes("x.json", raw, false, nil); len(errs) != 1 {
			t.Fatalf("upper %q: errs=%v", upper, errs)
		}
	}
}

// Negative fixtures mirroring test_lint_receipts.py::test_negative_fixtures.
func TestReceiptLintNegativeFixtures(t *testing.T) {
	bench := rlBenchDir(t)
	base := rlReadReceipt(t, filepath.Join(bench, "run1a_phase05b_spike_receipt.json"))
	hw := rlHW(t)
	if errs := qualify.CheckReceiptBytes("run_test_receipt.json", rlMarshal(t, base), false, hw); len(errs) != 0 {
		t.Fatalf("base run1a must pass: %v", errs)
	}
	cases := []struct {
		label  string
		mutate func(map[string]any)
		want   string
	}{
		{"tmp_path", func(m map[string]any) { m["note"] = "artifact /tmp/spike.nsys-rep" }, "forbidden /tmp/ path: '/tmp/spike.nsys-rep'"},
		{"secret_token", func(m map[string]any) { m["note"] = "token=deadbeefdeadbeef" }, "forbidden secret/URL pattern 'token='"},
		{"oversize", func(m map[string]any) { m["padding"] = strings.Repeat("x", 32768+100) }, "size "},
		{"argv_bloat", func(m map[string]any) { m["argv"] = []any{"--flag=" + strings.Repeat("x", 600)} }, "argv/command /argv exceeds 512 chars"},
		{"bad_teardown", func(m map[string]any) { m["teardown_vram_mib"] = []any{105, 3} }, "teardown_vram_mib != [0, 0]"},
		{"missing_schema", func(m map[string]any) { delete(m, "schema") }, "missing required v1 field 'schema'"},
		{"missing_evidence", func(m map[string]any) { delete(m, "evidence_label") }, "missing required v1 field 'evidence_label'"},
		{"invalid_root_and_json", nil, ""},
	}
	for _, tc := range cases {
		t.Run(tc.label, func(t *testing.T) {
			if tc.mutate == nil {
				if errs := qualify.CheckReceiptBytes("run_test_receipt.json", []byte("{not json"), false, hw); len(errs) == 0 || !strings.Contains(rlJoinErrs(errs), "invalid JSON/text") {
					t.Fatalf("bad json errs=%v", errs)
				}
				if errs := qualify.CheckReceiptBytes("x.json", []byte("[1,2]"), false, hw); len(errs) == 0 || !strings.Contains(rlJoinErrs(errs), "root must be a JSON object") {
					t.Fatalf("bad root errs=%v", errs)
				}
				return
			}
			data := rlDecode(t, rlMarshal(t, base))
			tc.mutate(data)
			errs := qualify.CheckReceiptBytes("run_test_receipt.json", rlMarshal(t, data), false, hw)
			if len(errs) == 0 || !strings.Contains(rlJoinErrs(errs), tc.want) {
				t.Fatalf("%s: errs=%v want contains %q", tc.label, errs, tc.want)
			}
		})
	}
}

func TestReceiptLintTamperedMachinePredicate(t *testing.T) {
	bench := rlBenchDir(t)
	good := rlReadReceipt(t, filepath.Join(bench, "run4_phase3_receipt.json"))
	hw := rlHW(t)
	if ev := good["machine_predicate_evaluation"].(map[string]any); ev["clauses_passed"].(json.Number).String() != "3" {
		t.Fatalf("run4 clauses_passed=%v want 3", ev["clauses_passed"])
	}
	clone := func() map[string]any { return rlDecode(t, rlMarshal(t, good)) }

	tampered := clone()
	tampered["machine_predicate_evaluation"].(map[string]any)["clause_results"].(map[string]any)["clause8_counters"] = true
	var failed []any
	for _, f := range tampered["machine_predicate_evaluation"].(map[string]any)["failed_clauses"].([]any) {
		if f != "clause8_counters" {
			failed = append(failed, f)
		}
	}
	tampered["machine_predicate_evaluation"].(map[string]any)["failed_clauses"] = failed
	errs := qualify.CheckReceiptBytes("run_tamper_receipt.json", rlMarshal(t, tampered), false, hw)
	if !strings.Contains(rlJoinErrs(errs), "machine_predicate_evaluation.clause_results") || !strings.Contains(rlJoinErrs(errs), "'clause8_counters': True") {
		t.Fatalf("tampered errs=%v", errs)
	}

	stripped := clone()
	delete(stripped, "machine_predicate_evaluation")
	errs = qualify.CheckReceiptBytes("run_tamper_receipt.json", rlMarshal(t, stripped), false, hw)
	if !strings.Contains(rlJoinErrs(errs), "missing machine_predicate_evaluation") {
		t.Fatalf("stripped errs=%v", errs)
	}

	flipped := clone()
	flipped["receipt_ok"] = true
	errs = qualify.CheckReceiptBytes("run_tamper_receipt.json", rlMarshal(t, flipped), false, hw)
	if !strings.Contains(rlJoinErrs(errs), "receipt_ok=True != evaluate_receipt_ok False") {
		t.Fatalf("receipt_ok errs=%v", errs)
	}
	if errs := qualify.CheckReceiptBytes("run_tamper_receipt.json", rlMarshal(t, clone()), false, hw); len(errs) != 0 {
		t.Fatalf("untouched run4 must pass: %v", errs)
	}
}

// Golden: --strict-v1 on m1 (tier-1 receipt) fails /tmp + schema + teardown.
func TestReceiptLintStrictV1M1Golden(t *testing.T) {
	bench := rlBenchDir(t)
	errs := qualify.CheckReceiptFile(filepath.Join(bench, "m1_physics_receipt.json"), true, rlHW(t))
	joined := rlJoinErrs(errs)
	for _, want := range []string{
		"forbidden /tmp/ path: '/tmp/t4x2-bench/bin/microbench_t4x2'",
		"missing required v1 field 'schema'",
		"teardown_vram_mib != [0, 0]",
	} {
		if !strings.Contains(joined, want) {
			t.Fatalf("strict m1 errs=%v want %q", errs, want)
		}
	}
	_, _, fatal := qualify.LintReceipts([]string{filepath.Join(t.TempDir(), "missing.json")}, false)
	if !strings.Contains(fatal, "lint_receipts: missing path:") {
		t.Fatalf("missing fatal=%q", fatal)
	}
	// Explicit empty directory must fail closed (no silent fallback to bench dir).
	checked, errs, fatal := qualify.LintReceipts([]string{t.TempDir()}, false)
	if fatal == "" || !strings.Contains(fatal, "no receipts found") || len(checked) != 0 || len(errs) != 0 {
		t.Fatalf("empty explicit dir must fail closed: checked=%d fatal=%q errs=%v", len(checked), fatal, errs)
	}
}

func rlPassingReceipt() map[string]any {
	mkPrompt := func() map[string]any {
		ids := make([]any, 256)
		margins := make([]any, 256)
		return map[string]any{
			"id": "p0", "expected_token_ids": ids, "actual_token_ids": ids,
			"margins": margins, "max_abs_chosen_logprob_diff": 0.01,
		}
	}
	return map[string]any{
		"mode":                      "full",
		"parity":                    map[string]any{"prompts": []any{mkPrompt(), mkPrompt(), mkPrompt()}},
		"gguf_fd_closed":            true,
		"gguf_post_boot_read_bytes": 0,
		"rchar_delta":               0,
		"cgroup":                    map[string]any{"oom_kill": 0, "anon_mib": 100.0, "file_mib": 100.0, "memory_peak_mib": 200.0},
		"vram_peak_mib":             []any{1000.0, 1000.0},
		"ledger_mib":                []any{1000.0, 1000.0},
		"pinned_mib":                100.0,
		"teardown_vram_mib":         []any{0, 0},
		"meta_split1_syncs":         0,
		"host_call_overhead_pct":    1.0,
		"host_call_us_per_layer":    3.0,
		"counters_wired":            true,
		"moe_telemetry": map[string]any{
			"sync_counter": 5, "graph_recapture_count": 1,
			"spilled_expert_cpu_fallback_count": 0, "hot_eviction_on_miss_count": 0,
			"exposed_h2d_ms": 1.5, "counters_wired": true,
		},
		"p2p_matrix": true,
		"throughput": map[string]any{"full_decode_tok_s": 80.0, "pp256_tok_s": 350.0, "pp1024_tok_s": 750.0},
	}
}

func rlClone(t *testing.T, rec map[string]any) map[string]any {
	t.Helper()
	raw := rlMarshal(t, rec)
	dec := json.NewDecoder(bytes.NewReader(raw))
	var v map[string]any
	if err := dec.Decode(&v); err != nil {
		t.Fatal(err)
	}
	return v
}

func TestEvaluateReceiptOKAllPassAndPerClauseFailures(t *testing.T) {
	hw := map[string]any{
		"safety_ceiling_mib": 13887.0, "pinned_hard_cap_mib": 3072.0,
		"host_ram_ceiling_mib": 30720.0, "host_ram_headroom_mib": 5120.0,
	}
	base := rlPassingReceipt()
	rec := rlClone(t, base)
	ok, err := qualify.EvaluateReceiptOK(rec, hw, "phase3")
	if err != nil || !ok || rec["ok"] != true {
		t.Fatalf("passing: ok=%v err=%v reasons=%v", ok, err, rec["failure_reasons"])
	}
	if cr := rec["clause_results"].(map[string]bool); len(cr) != 9 {
		t.Fatalf("clauses=%v", cr)
	} else {
		for name, v := range cr {
			if !v {
				t.Fatalf("clause %s unexpectedly false", name)
			}
		}
	}
	// phase2/p2p: pp256 bar is None, so missing pp256 still passes.
	rec2 := rlClone(t, base)
	rec2["throughput"].(map[string]any)["pp1024_tok_s"] = 650.0
	delete(rec2["throughput"].(map[string]any), "pp256_tok_s")
	if ok, _ := qualify.EvaluateReceiptOK(rec2, hw, "phase2"); !ok {
		t.Fatalf("phase2 variant should pass: %v", rec2["failure_reasons"])
	}

	prompt0 := func(m map[string]any) map[string]any {
		return m["parity"].(map[string]any)["prompts"].([]any)[0].(map[string]any)
	}
	cases := []struct {
		clause string
		mutate func(map[string]any)
		reason string
	}{
		{"clause1_parity", func(m map[string]any) {
			m["parity"].(map[string]any)["prompts"] = m["parity"].(map[string]any)["prompts"].([]any)[:2]
		}, "clause1 governing parity"},
		{"clause1_parity", func(m map[string]any) {
			p := prompt0(m)
			p["expected_token_ids"] = p["expected_token_ids"].([]any)[:255]
			p["actual_token_ids"] = p["actual_token_ids"].([]any)[:255]
		}, "clause1 governing parity"},
		{"clause1_parity", func(m map[string]any) {
			p := prompt0(m)
			p["actual_token_ids"].([]any)[0] = 999
			p["margins"].([]any)[0] = 1.0
		}, "clause1 governing parity"},
		{"clause2_zero_post_boot_io", func(m map[string]any) { m["gguf_fd_closed"] = false }, "clause2 zero post-boot"},
		{"clause3_cgroup_safety", func(m map[string]any) { m["cgroup"].(map[string]any)["oom_kill"] = 1 }, "clause3 cgroup safety"},
		{"clause4_vram_ledger", func(m map[string]any) { m["vram_peak_mib"] = []any{99999.0, 1000.0} }, "clause4 VRAM"},
		{"clause4_vram_ledger", func(m map[string]any) { delete(m, "ledger_mib") }, "clause4 ledger closure"},
		{"clause4_vram_ledger", func(m map[string]any) { m["ledger_mib"] = []any{1000.0, 1257.0} }, "clause4 ledger closure"},
		{"clause5_pinned_ceiling", func(m map[string]any) { m["pinned_mib"] = 513.0 }, "clause5 pinned ceiling"},
		{"clause6_teardown", func(m map[string]any) { m["teardown_vram_mib"] = []any{1, 0} }, "clause6 teardown"},
		{"clause7_graph_sync", func(m map[string]any) { m["meta_split1_syncs"] = 1 }, "clause7 graph & sync"},
		{"clause7_graph_sync", func(m map[string]any) { m["host_call_us_per_layer"] = 7.0 }, "clause7 graph & sync"},
		{"clause7_graph_sync", func(m map[string]any) { delete(m, "host_call_us_per_layer") }, "clause7 graph & sync"},
		{"clause7_graph_sync", func(m map[string]any) { delete(m, "host_call_overhead_pct") }, "clause7 graph & sync"},
		{"clause8_counters", func(m map[string]any) { m["counters_wired"] = false }, "clause8 counters"},
		{"clause8_counters", func(m map[string]any) { m["moe_telemetry"].(map[string]any)["spilled_expert_cpu_fallback_count"] = 1 }, "clause8 counters"},
		{"clause8_counters", func(m map[string]any) {
			m["moe_telemetry"].(map[string]any)["sync_counter"] = 0
			m["nsys"] = map[string]any{"cudaStreamSynchronize_calls": 42}
		}, "unwired constant-zero sync_counter=0"},
		{"clause9_throughput", func(m map[string]any) { m["throughput"].(map[string]any)["full_decode_tok_s"] = 79.0 }, "clause9 throughput"},
		{"clause9_throughput", func(m map[string]any) { m["throughput"].(map[string]any)["pp1024_tok_s"] = 749.0 }, "clause9 throughput"},
	}
	for i, tc := range cases {
		m := rlClone(t, base)
		tc.mutate(m)
		ok, err := qualify.EvaluateReceiptOK(m, hw, "phase3")
		cr := m["clause_results"].(map[string]bool)
		if err != nil || ok || cr[tc.clause] {
			t.Fatalf("case %d (%s): ok=%v err=%v clauses=%v reasons=%v", i, tc.clause, ok, err, cr, m["failure_reasons"])
		}
		for name, v := range cr {
			if name != tc.clause && !v {
				t.Fatalf("case %d (%s): unexpected extra failure %s reasons=%v", i, tc.clause, name, m["failure_reasons"])
			}
		}
		if !strings.Contains(fmt.Sprint(m["failure_reasons"]), tc.reason) {
			t.Fatalf("case %d: reasons=%v want %q", i, m["failure_reasons"], tc.reason)
		}
	}
	if _, err := qualify.EvaluateReceiptOK(rlClone(t, base), hw, "phase9"); err == nil {
		t.Fatal("invalid profile must error")
	}
}

// Golden bars frozen from verify_e2e.throughput_bars.
func TestThroughputBarsGolden(t *testing.T) {
	i64 := func(n int64) *int64 { return &n }
	fv := func(p *float64) any {
		if p == nil {
			return nil
		}
		return *p
	}
	cases := []struct {
		profile, mode string
		p2p           any
		ar            *int64
		decode        float64
		pp256         any
		pp1024        float64
	}{
		{"phase2", "full", true, nil, 80, nil, 650},
		{"phase2", "cap", true, nil, 60, nil, 650},
		{"phase2", "cap", false, nil, 55, nil, 650},
		{"phase2", "full", false, i64(8), 78, nil, 650},
		{"phase2", "full", false, i64(16), 77, nil, 650},
		{"phase3", "full", true, nil, 80, 350.0, 750},
		{"phase3", "cap", true, nil, 60, 350.0, 750},
		{"phase3", "cap", false, nil, 55, 340.0, 700},
		{"phase3", "full", false, i64(8), 78, 340.0, 700},
		{"phase3", "full", nil, i64(16), 77, 340.0, 700},
	}
	for i, tc := range cases {
		b, err := qualify.ThroughputBarsFor(tc.profile, tc.p2p, tc.ar, tc.mode)
		if err != nil {
			t.Fatalf("case %d: %v", i, err)
		}
		if b.DecodeTokS != tc.decode || !reflect.DeepEqual(fv(b.PP256TokS), tc.pp256) || b.PP1024TokS != tc.pp1024 {
			t.Fatalf("case %d: bars=%+v want decode=%v pp256=%v pp1024=%v", i, b, tc.decode, tc.pp256, tc.pp1024)
		}
	}
	if _, err := qualify.ThroughputBarsFor("phase3", false, nil, "full"); err == nil || !strings.Contains(err.Error(), "Regime C full decode bar requires ar_count") {
		t.Fatalf("ar nil err=%v", err)
	}
	if _, err := qualify.ThroughputBarsFor("phase9", true, nil, "full"); err == nil {
		t.Fatal("bad profile must error")
	}
	if _, err := qualify.ThroughputBarsFor("phase2", true, nil, "bogus"); err == nil {
		t.Fatal("bad mode must error")
	}
}

func TestLoadHardwareConfigDerivesCeiling(t *testing.T) {
	dir := t.TempDir()
	p := filepath.Join(dir, "hw.json")
	if err := os.WriteFile(p, []byte(`{"vram_per_gpu_mib":1000,"vram_safety_headroom_mib":100}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, err := qualify.LoadHardwareConfig(p)
	if err != nil {
		t.Fatal(err)
	}
	if got := cfg["safety_ceiling_mib"]; got == nil || fmt.Sprint(got) != "900" {
		t.Fatalf("derived ceiling=%v want 900", got)
	}
	if err := os.WriteFile(p, []byte(`{"safety_ceiling_mib":42,"vram_per_gpu_mib":1000,"vram_safety_headroom_mib":100}`), 0o644); err != nil {
		t.Fatal(err)
	}
	cfg, _ = qualify.LoadHardwareConfig(p)
	if fmt.Sprint(cfg["safety_ceiling_mib"]) != "42" {
		t.Fatalf("explicit ceiling=%v want 42", cfg["safety_ceiling_mib"])
	}
	if _, err := qualify.LoadHardwareConfig(filepath.Join(dir, "nope.json")); err == nil {
		t.Fatal("missing config must error")
	}
	cfg, err = qualify.LoadHardwareConfig("")
	if err != nil {
		t.Fatalf("default config: %v", err)
	}
	if fmt.Sprint(cfg["safety_ceiling_mib"]) != "13887" {
		t.Fatalf("default ceiling=%v want 13887", cfg["safety_ceiling_mib"])
	}
}
