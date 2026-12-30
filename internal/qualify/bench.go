package qualify

import (
	"fmt"
	"sort"
)

// Bench planning/sweeps ported from verify_e2e.py build_bench_cases /
// run_bench / bench_phase_metrics (split from e2e.go, <=500-line rule).

func medianOf(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	sorted := append([]float64{}, vals...)
	sort.Float64s(sorted)
	mid := len(sorted) / 2
	if len(sorted)%2 == 1 {
		return sorted[mid]
	}
	return (sorted[mid-1] + sorted[mid]) / 2
}

// RunBench mirrors run_bench over injected completers (A/B daemons).
func RunBench(o E2EOptions, daemons map[string]CompletionFunc, baseline map[string]any) map[string]any {
	cases := BuildBenchCases(o, baseline)
	order := InterleavedOrder(o.Repeats)
	caseResults := map[string]any{}
	var failures []string
	candCap := CandidateCapMiB(o)
	for _, tc := range cases {
		perLabel := map[string][]float64{"A": {}, "B": {}}
		var runRecords []any
		for repIdx, label := range order {
			complete := daemons[label]
			var resp CompletionResult
			var err error
			if complete == nil {
				err = CompletionError("no daemon for label " + label)
			} else {
				nPred := int(FnumVal(tc["n_predict"]))
				resp, err = complete(strVal(tc["prompt"]), nPred)
			}
			timings := map[string]any{}
			var metric *float64
			okRun := false
			errTxt := ""
			if err != nil {
				errTxt = err.Error()
			} else {
				for k, v := range resp.Timings {
					timings[k] = v
				}
				key := "predicted_per_second"
				if tc["kind"] == "pp" {
					key = "prompt_per_second"
				}
				if v, ok2 := resp.Timings[key]; ok2 && finiteVal(v) {
					vv := v
					metric = &vv
					okRun = true
				} else {
					errTxt = fmt.Sprintf("missing finite timings.%s", key)
				}
			}
			if !okRun {
				failures = append(failures, fmt.Sprintf("bench %s run %d/%s: %s", tc["id"], repIdx, label, nullStr(errTxt)))
			} else {
				perLabel[label] = append(perLabel[label], *metric)
			}
			var metricAny any
			if metric != nil {
				metricAny = *metric
			}
			capMib := 0
			if label == "B" {
				capMib = candCap
			}
			runRecords = append(runRecords, map[string]any{
				"index": repIdx, "label": label, "cap_vram_mib": capMib,
				"tok_s": metricAny, "timings": timings,
				"generated_token_count": len(resp.Tokens), "ok": okRun, "error": nullStr(errTxt),
			})
		}
		summary := map[string]any{}
		for _, label := range []string{"A", "B"} {
			vals := perLabel[label]
			if len(vals) > 0 {
				mn, mx := vals[0], vals[0]
				for _, v := range vals {
					if v < mn {
						mn = v
					}
					if v > mx {
						mx = v
					}
				}
				summary[label] = map[string]any{
					"median_tok_s": medianOf(vals), "min_tok_s": mn, "max_tok_s": mx, "n": len(vals),
				}
			}
		}
		if a, okA := summary["A"].(map[string]any); okA {
			if b, okB := summary["B"].(map[string]any); okB {
				am := a["median_tok_s"].(float64)
				if am > 0 {
					summary["B_over_A"] = b["median_tok_s"].(float64) / am
				}
			}
		}
		caseResults[strVal(tc["id"])] = map[string]any{
			"kind": tc["kind"], "n_predict": tc["n_predict"], "target_m": tc["target_m"],
			"runs": runRecords, "summary": summary,
		}
	}
	ppSummary := map[string]any{}
	tgSummary := map[string]any{}
	for cid, recAny := range caseResults {
		rec := recAny.(map[string]any)
		if rec["kind"] == "pp" {
			ppSummary[cid] = rec["summary"]
		} else {
			tgSummary[cid] = rec["summary"]
		}
	}
	if failures == nil {
		failures = []string{}
	}
	return map[string]any{
		"order": order, "repeats": o.Repeats, "cases": caseResults,
		"pp": ppSummary, "tg": tgSummary, "pass": len(failures) == 0, "failures": failures,
	}
}

func FnumVal(v any) float64 {
	if f := Fnum(v); f != nil {
		return *f
	}
	return 0
}

func nullStr(s string) any {
	if s == "" {
		return nil
	}
	return s
}

func selectPhaseCase(o E2EOptions, cases map[string]any, kind string) string {
	var ids []string
	for cid, recAny := range cases {
		if rec := asMap(recAny); rec != nil && rec["kind"] == kind {
			ids = append(ids, cid)
		}
	}
	if len(ids) == 0 {
		return ""
	}
	sort.Strings(ids)
	wanted := ""
	if kind == "pp" {
		mx := 0
		for _, m := range o.PPLengths {
			if m > mx {
				mx = m
			}
		}
		wanted = fmt.Sprintf("pp_m%d", mx)
	} else {
		mx := 0
		for _, n := range o.TGTokens {
			if n > mx {
				mx = n
			}
		}
		wanted = fmt.Sprintf("tg_n%d", mx)
	}
	hasB := func(cid string) bool {
		rec := asMap(cases[cid])
		if rec == nil {
			return false
		}
		sum := asMap(rec["summary"])
		return sum != nil && sum["B"] != nil
	}
	if wanted != "" && hasB(wanted) {
		return wanted
	}
	for _, cid := range ids {
		if hasB(cid) {
			return cid
		}
	}
	return ""
}

// BenchPhaseMetrics mirrors bench_phase_metrics (B-label medians).
func BenchPhaseMetrics(o E2EOptions, bench map[string]any) (map[string]*float64, map[string]*float64) {
	phaseTokS := map[string]*float64{"pp": nil, "tg": nil}
	phaseElapsedS := map[string]*float64{"pp": nil, "tg": nil}
	cases := asMap(bench["cases"])
	if cases == nil {
		return phaseTokS, phaseElapsedS
	}
	casesAny := map[string]any{}
	for k, v := range cases {
		casesAny[k] = v
	}
	for _, kind := range []string{"pp", "tg"} {
		cid := selectPhaseCase(o, casesAny, kind)
		if cid == "" {
			continue
		}
		rec := asMap(cases[cid])
		var runToks, runElapsed []float64
		for _, rawRun := range asList(rec["runs"]) {
			run := asMap(rawRun)
			if run == nil || run["label"] != "B" || run["ok"] != true {
				continue
			}
			if f := Fnum(run["tok_s"]); f != nil {
				runToks = append(runToks, *f)
			}
			timings := asMap(run["timings"])
			key := "predicted_ms"
			if kind == "pp" {
				key = "prompt_ms"
			}
			if timings != nil {
				if f := Fnum(timings[key]); f != nil && *f > 0 {
					runElapsed = append(runElapsed, *f/1000.0)
				}
			}
		}
		if len(runToks) > 0 {
			v := medianOf(runToks)
			phaseTokS[kind] = &v
		}
		if len(runElapsed) > 0 {
			v := medianOf(runElapsed)
			phaseElapsedS[kind] = &v
		}
	}
	return phaseTokS, phaseElapsedS
}
