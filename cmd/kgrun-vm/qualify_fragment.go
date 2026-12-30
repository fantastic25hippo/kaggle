package main

import (
	"encoding/json"
	"fmt"
	"math"
)

// Fragment mode: the QualifyVMRequest stdin contract sent by
// `kgrun qualify --profile` (internal/qualify.RunE2E) answered with
// the receipt fragment on stdout that mergeReceiptFragment folds
// into the 9-clause receipt. Field names mirror QualifyVMRequest
// exactly. Embedded in qualifyConfig so one JSON decode serves all
// modes: fragment (launch_*/prompts), lifecycle (backends[]), and
// single-shot (--base-url /completion probe, slice 1).
type vmLaunch struct {
	Binary           string            `json:"binary,omitempty"`
	LaunchArgs       []string          `json:"launch_args,omitempty"`
	Env              map[string]string `json:"env,omitempty"`
	P2P              *bool             `json:"p2p,omitempty"`
	HasSpill         *bool             `json:"has_spill,omitempty"`
	SpilledRoutedGiB float64           `json:"spilled_routed_gib,omitempty"`
	Capacity         map[string]any    `json:"capacity,omitempty"`
}

type qualifyFragmentConfig struct {
	Model        string           `json:"model,omitempty"`
	Mode         string           `json:"mode,omitempty"`
	PhaseProfile string           `json:"phase_profile,omitempty"`
	BaselineKey  string           `json:"baseline_key,omitempty"`
	Backend      string           `json:"backend,omitempty"`
	BackendA     string           `json:"backend_a,omitempty"`
	Prompts      []map[string]any `json:"prompts,omitempty"`
	PPLengths    []int            `json:"pp_lengths,omitempty"`
	TGTokens     []int            `json:"tg_tokens,omitempty"`
	Repeats      int              `json:"repeats,omitempty"`
	RingMiB      int              `json:"ring_mib,omitempty"`
	T4X2TPCache  int              `json:"t4x2_tp_cache,omitempty"`
	P2P          string           `json:"p2p,omitempty"`
	CapVRAMMiB   int              `json:"cap_vram_mib,omitempty"`
	LaunchA      *vmLaunch        `json:"launch_a,omitempty"`
	LaunchB      *vmLaunch        `json:"launch_b,omitempty"`
}

func (c qualifyConfig) isFragmentMode() bool {
	if c.LaunchA != nil || c.LaunchB != nil || len(c.Prompts) > 0 {
		return true
	}
	if c.BaseURL == "" && len(c.Backends) == 0 && c.Prompt == "" {
		return c.Model != "" || c.Mode != "" || c.Backend != "" || c.BackendA != ""
	}
	return false
}

// ---- small JSON-value helpers (prompts arrive as generic maps) ----

func vmNumInt(v any) (int64, bool) {
	switch n := v.(type) {
	case float64:
		if n == math.Trunc(n) && !math.IsInf(n, 0) && !math.IsNaN(n) {
			return int64(n), true
		}
	case int:
		return int64(n), true
	case json.Number:
		iv, err := n.Int64()
		return iv, err == nil
	}
	return 0, false
}

func vmIntList(v any) []int64 {
	lst, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]int64, 0, len(lst))
	for _, e := range lst {
		if n, ok := vmNumInt(e); ok {
			out = append(out, n)
		} else {
			out = append(out, 0)
		}
	}
	return out
}

func vmFloatList(v any) []float64 {
	lst, ok := v.([]any)
	if !ok {
		return nil
	}
	out := make([]float64, 0, len(lst))
	for _, e := range lst {
		if f, ok := finiteNumber(e); ok {
			out = append(out, f)
		} else {
			out = append(out, 0)
		}
	}
	return out
}

func vmStr(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

func vmFirstInt(raw map[string]any, keys ...string) any {
	for _, k := range keys {
		v, ok := raw[k]
		if !ok {
			continue
		}
		if _, isBool := v.(bool); isBool {
			continue
		}
		if n, ok := vmNumInt(v); ok {
			return n
		}
	}
	return nil
}

func vmNullableFloat(v any) any {
	if f, ok := finiteNumber(v); ok {
		return f
	}
	return nil
}

type vmCompleter func(prompt string, nPredict int) (*completionResult, error)

// vmRunParity mirrors internal/qualify.RunParity's output map:
// greedy token-id exactness + chosen-logprob bound, fail-closed
// when the baseline carries no expected logprobs.
func vmRunParity(mode string, prompts []map[string]any, complete vmCompleter) map[string]any {
	limit := 0.02
	if mode != "full" {
		limit = 0.10
	}
	promptsOut := []any{}
	failures := []string{}
	if len(prompts) == 0 {
		failures = append(failures, "oracle baseline has no prompts")
	}
	for idx, p := range prompts {
		pid := vmStr(p["id"])
		if pid == "" {
			pid = fmt.Sprintf("p%d", idx)
		}
		expectedIDs := vmIntList(p["generated_token_ids"])
		expectedLP := vmFloatList(p["chosen_logprobs"])
		promptText := vmStr(p["prompt_text"])
		nPredict := len(expectedIDs)
		if nPredict == 0 {
			nPredict = 64
		}
		var runFailures []string
		var actualIDs []int64
		var actualLP []float64
		marginsAny := []any{}
		matched := 0
		exact := false
		var maxAbs any
		lpOK := false
		timingsAny := map[string]any{}
		resp, cerr := complete(promptText, nPredict)
		if cerr != nil {
			runFailures = append(runFailures, fmt.Sprintf("completion error: %s", cerr.Error()))
		} else {
			for k, v := range resp.Timings {
				timingsAny[k] = v
			}
			actualIDs = resp.TokensAsInt64()
			actualLP = resp.Logprobs
			for _, m := range resp.Margins {
				if m == nil {
					marginsAny = append(marginsAny, nil)
				} else {
					marginsAny = append(marginsAny, *m)
				}
			}
			for i := 0; i < len(actualIDs) && i < len(expectedIDs); i++ {
				if actualIDs[i] == expectedIDs[i] {
					matched++
				}
			}
			exact = len(actualIDs) == len(expectedIDs)
			if exact {
				for i := range actualIDs {
					if actualIDs[i] != expectedIDs[i] {
						exact = false
						break
					}
				}
			}
			if !exact {
				if len(actualIDs) != len(expectedIDs) {
					runFailures = append(runFailures, fmt.Sprintf("token id length mismatch got %d expected %d", len(actualIDs), len(expectedIDs)))
				} else {
					firstBad := -1
					for i := range actualIDs {
						if actualIDs[i] != expectedIDs[i] {
							firstBad = i
							break
						}
					}
					runFailures = append(runFailures, fmt.Sprintf("token ids mismatch %d/%d first_diff=%d", matched, len(expectedIDs), firstBad))
				}
			}
			if len(expectedLP) > 0 {
				if len(actualLP) != len(expectedLP) {
					runFailures = append(runFailures, fmt.Sprintf("chosen_logprobs count %d != %d", len(actualLP), len(expectedLP)))
				} else {
					mx := 0.0
					for i := range actualLP {
						if d := math.Abs(actualLP[i] - expectedLP[i]); d > mx {
							mx = d
						}
					}
					maxAbs = mx
					lpOK = !math.IsNaN(mx) && !math.IsInf(mx, 0) && mx <= limit
					if !lpOK {
						runFailures = append(runFailures, fmt.Sprintf("chosen logprob max_abs %.6f > %v", mx, limit))
					}
				}
			} else {
				runFailures = append(runFailures, "no expected chosen_logprobs in oracle baseline (fail-closed)")
			}
		}
		ok := len(runFailures) == 0
		for _, f := range runFailures {
			failures = append(failures, fmt.Sprintf("parity %s: %s", pid, f))
		}
		var expMargins any
		if _, present := p["margins"]; present {
			expMargins = p["margins"]
		}
		idsAny := func(ids []int64) []any {
			out := make([]any, len(ids))
			for i, id := range ids {
				out[i] = id
			}
			return out
		}
		if runFailures == nil {
			runFailures = []string{}
		}
		promptsOut = append(promptsOut, map[string]any{
			"id": pid, "expected_token_ids": idsAny(expectedIDs),
			"actual_token_ids": idsAny(actualIDs), "margins": marginsAny,
			"expected_margins":     expMargins,
			"expected_token_count": len(expectedIDs), "actual_token_count": len(actualIDs),
			"matched_tokens": matched, "exact_token_match": exact,
			"expected_logprobs": len(expectedLP), "matched_logprobs": len(actualLP),
			"max_abs_chosen_logprob_diff": maxAbs, "max_abs_limit": limit,
			"logprob_ok": lpOK, "timings": timingsAny, "ok": ok,
			"failures": runFailures,
		})
	}
	return map[string]any{
		"mode": mode, "max_abs_limit": limit, "prompts": promptsOut,
		"pass": len(failures) == 0, "failures": failures,
	}
}

func (r *completionResult) TokensAsInt64() []int64 {
	out := make([]int64, len(r.Tokens))
	for i, t := range r.Tokens {
		out[i] = int64(t)
	}
	return out
}
