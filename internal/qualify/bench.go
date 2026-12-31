package qualify

import (
	"fmt"
	"sort"
)

// Bench phase metric helpers (split from e2e.go, <=500-line rule).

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

func FnumVal(v any) float64 {
	if f := Fnum(v); f != nil {
		return *f
	}
	return 0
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
