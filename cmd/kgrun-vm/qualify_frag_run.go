package main

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// ---- bench (case planning + interleaved A/B/A sweep) ----

type vmBenchCase struct {
	ID       string
	Kind     string
	Prompt   string
	NPredict int
	TargetM  any
}

func vmBuildCases(cfg qualifyConfig) []vmBenchCase {
	var cases []vmBenchCase
	base := "The quick brown fox jumps over the lazy dog. "
	for _, m := range cfg.PPLengths {
		reps := int(math.Ceil(float64(m) / 9.0))
		if reps < 1 {
			reps = 1
		}
		cases = append(cases, vmBenchCase{
			ID: fmt.Sprintf("pp_m%d", m), Kind: "pp",
			Prompt: strings.Repeat(base, reps), NPredict: 1, TargetM: float64(m),
		})
	}
	for _, p := range cfg.Prompts {
		pid := vmStr(p["id"])
		if pid == "" {
			pid = "prompt"
		}
		var targetM any = float64(0)
		if f, ok := finiteNumber(p["prompt_token_count"]); ok {
			targetM = f
		}
		cases = append(cases, vmBenchCase{
			ID: "pp_" + pid, Kind: "pp", Prompt: vmStr(p["prompt_text"]),
			NPredict: 1, TargetM: targetM,
		})
	}
	tgPrompt := "The capital of France is"
	if len(cfg.Prompts) > 0 && vmStr(cfg.Prompts[0]["prompt_text"]) != "" {
		tgPrompt = vmStr(cfg.Prompts[0]["prompt_text"])
	}
	for _, n := range cfg.TGTokens {
		cases = append(cases, vmBenchCase{
			ID: fmt.Sprintf("tg_n%d", n), Kind: "tg", Prompt: tgPrompt,
			NPredict: n, TargetM: float64(0),
		})
	}
	return cases
}

func vmMedianOf(vals []float64) float64 {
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

func vmRunBench(cfg qualifyConfig, daemons map[string]vmCompleter) map[string]any {
	cases := vmBuildCases(cfg)
	var order []string
	for i := 0; i < cfg.Repeats; i++ {
		order = append(order, "A", "B", "A")
	}
	caseResults := map[string]any{}
	var failures []string
	for _, tc := range cases {
		perLabel := map[string][]float64{"A": {}, "B": {}}
		runRecords := []any{}
		for repIdx, label := range order {
			complete := daemons[label]
			var resp *completionResult
			var err error
			if complete == nil {
				err = fmt.Errorf("no daemon for label %s", label)
			} else {
				resp, err = complete(tc.Prompt, tc.NPredict)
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
				if tc.Kind == "pp" {
					key = "prompt_per_second"
				}
				if v, ok2 := resp.Timings[key]; ok2 && !math.IsNaN(v) && !math.IsInf(v, 0) {
					vv := v
					metric = &vv
					okRun = true
				} else {
					errTxt = fmt.Sprintf("missing finite timings.%s", key)
				}
			}
			if !okRun {
				failures = append(failures, fmt.Sprintf("bench %s run %d/%s: %s", tc.ID, repIdx, label, errTxt))
			} else {
				perLabel[label] = append(perLabel[label], *metric)
			}
			var metricAny any
			if metric != nil {
				metricAny = *metric
			}
			capMib := 0
			if label == "B" {
				capMib = cfg.CapVRAMMiB
			}
			genCount := 0
			if resp != nil {
				genCount = len(resp.Tokens)
			}
			var errAny any
			if errTxt != "" {
				errAny = errTxt
			}
			runRecords = append(runRecords, map[string]any{
				"index": repIdx, "label": label, "cap_vram_mib": capMib,
				"tok_s": metricAny, "timings": timings,
				"generated_token_count": genCount, "ok": okRun, "error": errAny,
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
					"median_tok_s": vmMedianOf(vals), "min_tok_s": mn, "max_tok_s": mx, "n": len(vals),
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
		caseResults[tc.ID] = map[string]any{
			"kind": tc.Kind, "n_predict": tc.NPredict, "target_m": tc.TargetM,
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
		"order": order, "repeats": cfg.Repeats, "cases": caseResults,
		"pp": ppSummary, "tg": tgSummary, "pass": len(failures) == 0, "failures": failures,
	}
}

func vmBenchMedian(bench map[string]any, cid string) any {
	cases, _ := bench["cases"].(map[string]any)
	rec, _ := cases[cid].(map[string]any)
	if rec == nil {
		return nil
	}
	summary, _ := rec["summary"].(map[string]any)
	b, _ := summary["B"].(map[string]any)
	if b == nil {
		return nil
	}
	return b["median_tok_s"]
}

func vmResolveLedger(launch *vmLaunch, lastMoe map[string]any) any {
	if launch != nil && launch.Capacity != nil {
		for _, k := range []string{"ledger_mib", "per_gpu_ledger_mib", "vram_ledger_mib"} {
			if v, ok := launch.Capacity[k]; ok && v != nil {
				return v
			}
		}
	}
	if lastMoe != nil {
		if v, ok := lastMoe["ledger_mib"]; ok && v != nil {
			return v
		}
	}
	return nil
}
