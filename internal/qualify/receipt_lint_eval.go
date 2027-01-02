package qualify

import (
	"sort"
	"strings"
)

func medianFloat(vals any) any {
	list := asList(vals)
	var fs []float64
	for _, v := range list {
		if f, ok := medianNum(v); ok {
			fs = append(fs, f)
		}
	}
	if len(fs) == 0 {
		return nil
	}
	sort.Float64s(fs)
	mid := len(fs) / 2
	if len(fs)%2 == 1 {
		return fs[mid]
	}
	return (fs[mid-1] + fs[mid]) / 2.0
}

func medianNum(v any) (float64, bool) {
	switch x := v.(type) {
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	}
	f := Fnum(v)
	if f == nil {
		return 0, false
	}
	return *f, true
}

func ppTokS(thr map[string]any, keys ...string) any {
	for _, k := range keys {
		v := thr[k]
		if m, ok := v.(map[string]any); ok {
			return m["tok_s"]
		}
		if _, ok := medianNum(v); ok {
			if _, isBool := v.(bool); !isBool {
				return v
			}
		}
	}
	return nil
}

func intOrZero(v any) int64 {
	if !pyTruthy(v) {
		return 0
	}
	n, err := pythonInt(v)
	if err != nil {
		return 0
	}
	return n
}

func falsyMap(m map[string]any, key string) map[string]any {
	v := m[key]
	if !pyTruthy(v) {
		return map[string]any{}
	}
	return asMap(v)
}

func firstNonNil(vals ...any) any {
	for _, v := range vals {
		if v != nil {
			return v
		}
	}
	return nil
}

// NormalizeCommittedV1Receipt maps a committed Run 3/4 receipt cell onto
// evaluate_receipt_ok's input shape honestly (missing stays missing).
// Returns profile ("phase2"/"phase3") and whether a profile applies.
func NormalizeCommittedV1Receipt(data map[string]any, cell string) (string, map[string]any, bool) {
	if cell == "" {
		cell = "full_cell"
	}
	schema := pyStr(data["schema"])
	profile := ""
	hasProfile := true
	switch {
	case strings.Contains(schema, "run3"):
		profile = "phase2"
	case strings.Contains(schema, "run4"):
		profile = "phase3"
	default:
		hasProfile = false
	}
	c := asMap(data[cell])
	mode := "full"
	if strings.HasPrefix(cell, "cap") {
		mode = "cap"
	}
	parityIn := falsyMap(c, "parity")
	promptSrc := asList(parityIn["prompts"])
	prompts := make([]any, 0, len(promptSrc))
	for _, pv := range promptSrc {
		p := asMap(pv)
		expRaw := orPick(p["expected_token_ids"], p["expected_ids"])
		actRaw := orPick(p["actual_token_ids"], p["actual_ids"], p["generated_token_ids"])
		expList := asList(expRaw)
		actList := asList(actRaw)
		var expected, actual, margins any
		if expList != nil || actList != nil {
			expected = expRaw
			actual = actRaw
			margins = orPick(p["margins"], p["actual_margins"])
		} else {
			n := intOrZero(p["match_prefix64"])
			expBuf := make([]any, n)
			actBuf := make([]any, n)
			marginBuf := make([]any, n)
			for i := range marginBuf {
				marginBuf[i] = p["margin_at_first_diff_top1_top2"]
			}
			expected = expBuf
			actual = actBuf
			margins = marginBuf
		}
		pm := map[string]any{
			"id":                          p["id"],
			"expected_token_ids":          expected,
			"actual_token_ids":            actual,
			"margins":                     margins,
			"first_diff":                  p["first_diff"],
			"max_abs_chosen_logprob_diff": firstNonNil(p["max_abs_chosen_logprob_diff"], p["max_abs_lp_diff_prefix64"]),
		}
		if v, ok := p["expected_margins"]; ok {
			pm["expected_margins"] = v
		}
		if v, ok := p["logprob_ok"]; ok {
			pm["logprob_ok"] = v
		}
		if v, ok := p["eos_reached"]; ok {
			pm["eos_reached"] = v
		}
		if pn := firstNonNil(p["predicted_n"], deepGet(p, "timings", "predicted_n")); pn != nil {
			pm["predicted_n"] = pn
		}
		prompts = append(prompts, pm)
	}
	obs := falsyMap(c, "obs_final")
	cg := falsyMap(c, "cgroup")
	thrVal := orPick(c["throughput"], c["throughput_from_server_slot_logs"])
	thr := asMap(thrVal)
	decodeMed := medianFloat(thr["decode256_tok_s"])
	peak := asMap(c["peak_vram_mib"])
	var fullDecode, capDecode any
	if mode == "full" {
		fullDecode = decodeMed
	} else {
		capDecode = decodeMed
	}
	mib := func(v any) any {
		f := Fnum(v)
		if f == nil {
			return nil
		}
		return *f / 1048576
	}
	fdClosedRaw := firstNonNil(c["gguf_fd_closed"], obs["gguf_fd_closed"])
	postReadBytes := firstNonNil(c["gguf_post_boot_read_bytes"], obs["gguf_post_boot_read_bytes"])
	countersWired := firstNonNil(obs["counters_wired"], c["counters_wired"], data["counters_wired"]) == true
	rec := map[string]any{
		"mode":                      mode,
		"parity":                    map[string]any{"prompts": prompts, "pass": false, "failures": []any{}},
		"dump_layer":                firstNonNil(c["dump_layer"], data["dump_layer"]),
		"gguf_fd_closed":            pyTruthy(fdClosedRaw),
		"gguf_post_boot_read_bytes": postReadBytes,
		"rchar_delta":               c["rchar_delta_post_workload"],
		"cgroup": map[string]any{
			"oom_kill":        cg["oom_kill_delta"],
			"anon_mib":        mib(cg["anon_bytes"]),
			"file_mib":        mib(cg["file_bytes"]),
			"memory_peak_mib": mib(cg["memory_peak_bytes"]),
		},
		"vram_peak_mib":          []any{peak["gpu0"], peak["gpu1"]},
		"ledger_mib":             firstNonNil(c["ledger_mib"], deepGet(c, "vram", "ledger_mib"), data["ledger_mib"], deepGet(data, "vram", "ledger_mib")),
		"pinned_mib":             c["pinned_mib"],
		"teardown_vram_mib":      c["teardown_vram_mib"],
		"meta_split1_syncs":      obs["sync_counter"],
		"host_call_overhead_pct": firstNonNil(c["host_call_overhead_pct"], obs["host_call_overhead_pct"], data["host_call_overhead_pct"]),
		"host_call_us_per_layer": firstNonNil(c["host_call_us_per_layer"], obs["host_call_us_per_layer"], data["host_call_us_per_layer"]),
		"counters_wired":         countersWired,
		"moe_telemetry": map[string]any{
			"sync_counter":                      obs["sync_counter"],
			"graph_recapture_count":             obs["graph_recapture_count"],
			"spilled_expert_cpu_fallback_count": obs["spilled_expert_cpu_fallback_count"],
			"hot_eviction_on_miss_count":        obs["hot_eviction_on_miss_count"],
			"exposed_h2d_ms":                    obs["exposed_h2d_ms"],
			"counters_wired":                    countersWired,
		},
		"p2p_matrix": firstNonNil(c["p2p_matrix"], deepGet(c, "launch_b", "p2p"), data["p2p_matrix"], deepGet(data, "launch_b", "p2p")),
		"ar_count":   firstNonNil(c["ar_count"], deepGet(c, "capacity", "ar_count"), data["ar_count"], deepGet(data, "capacity", "ar_count")),
		"throughput": map[string]any{
			"full_decode_tok_s":  fullDecode,
			"cap20_decode_tok_s": capDecode,
			"decode_tok_s":       decodeMed,
			"pp256_tok_s":        ppTokS(thr, "pp256", "pp256_tok_s"),
			"pp1024_tok_s":       ppTokS(thr, "pp1024", "pp1024_tok_s"),
		},
	}
	return profile, rec, hasProfile
}

// MachinePredEval mirrors machine_predicate_evaluation's return dict.
type MachinePredEval struct {
	OK            bool            `json:"ok"`
	Profile       string          `json:"profile"`
	ClausesPassed int             `json:"clauses_passed"`
	ClauseResults map[string]bool `json:"clause_results"`
	FailedClauses []string        `json:"failed_clauses"`
}

// MachinePredicateEvaluation computes the expected machine gate for a
// receipt (evaluating full_cell and, when present, cap20_cell), or nil
// when no run3/run4 profile applies.
func MachinePredicateEvaluation(data map[string]any, hw map[string]any) (*MachinePredEval, error) {
	profile, rec, has := NormalizeCommittedV1Receipt(data, "full_cell")
	if !has {
		return nil, nil
	}
	ok, err := EvaluateReceiptOK(rec, hw, profile)
	if err != nil {
		return nil, err
	}
	clauses := map[string]bool{}
	if cr, ok2 := rec["clause_results"].(map[string]bool); ok2 {
		for k, v := range cr {
			clauses[k] = v
		}
	}
	if capCell, hasCap := data["cap20_cell"].(map[string]any); hasCap && len(capCell) > 0 {
		_, capRec, _ := NormalizeCommittedV1Receipt(data, "cap20_cell")
		capOK, cerr := EvaluateReceiptOK(capRec, hw, profile)
		if cerr != nil {
			return nil, cerr
		}
		ok = ok && capOK
		if capCR, ok2 := capRec["clause_results"].(map[string]bool); ok2 {
			for k, v := range capCR {
				if prev, exists := clauses[k]; exists {
					clauses[k] = prev && v
				} else {
					clauses[k] = v
				}
			}
		}
	}
	passed := 0
	var failed []string
	for k, v := range clauses {
		if v {
			passed++
		} else {
			failed = append(failed, k)
		}
	}
	sort.Strings(failed)
	if failed == nil {
		failed = []string{}
	}
	return &MachinePredEval{OK: ok, Profile: profile, ClausesPassed: passed, ClauseResults: clauses, FailedClauses: failed}, nil
}
