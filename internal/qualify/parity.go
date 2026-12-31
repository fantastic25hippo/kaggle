package qualify

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
)

// Go port of the /completion parity surface of verify_e2e.py:
// parse_completion_response (multi-shape chosen-logprob extraction),
// http_completion, run_parity, plus oracle resolution (find_oracle /
// pick_baseline). Golden contract frozen from verify_e2e.py @ main
// (48-test python suite green); verify_e2e.py itself is deleted only
// after the live T4x2 A/B /completion parity gate passes.

// CompletionError mirrors verify_e2e.CompletionError (loud parse/RPC failure).
type CompletionError string

func (e CompletionError) Error() string { return string(e) }

// CompletionResult mirrors parse_completion_response's return dict.
type CompletionResult struct {
	Tokens                     []int64            `json:"tokens"`
	CpIDs                      []int64            `json:"cp_ids"`
	ChosenLogprobs             []float64          `json:"chosen_logprobs"`
	Margins                    []*float64         `json:"margins"`
	Timings                    map[string]float64 `json:"timings"`
	CompletionProbabilitiesLen int                `json:"completion_probabilities_len"`
	TokensLen                  int                `json:"tokens_len"`
}

func finiteVal(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) }

func parityNumInt(v any) (int64, bool) {
	switch x := v.(type) {
	case int:
		return int64(x), true
	case int64:
		return x, true
	case float64:
		if math.IsNaN(x) || math.IsInf(x, 0) || x != math.Trunc(x) {
			return 0, false
		}
		return int64(x), true
	case json.Number:
		n, err := x.Int64()
		return n, err == nil
	}
	return 0, false
}

func parityIntList(v any) []int64 {
	lst := asList(v)
	out := make([]int64, 0, len(lst))
	for _, e := range lst {
		if n, ok := parityNumInt(e); ok {
			out = append(out, n)
		} else {
			out = append(out, 0)
		}
	}
	return out
}

func parityFloatList(v any) []float64 {
	lst := asList(v)
	out := make([]float64, 0, len(lst))
	for _, e := range lst {
		if f := Fnum(e); f != nil {
			out = append(out, *f)
		} else {
			out = append(out, 0)
		}
	}
	return out
}

// ChosenLogprob mirrors _chosen_logprob: first finite numeric chosen
// logprob across item["logprob"], item["top_logprobs"][0]["logprob"],
// item["probs"][0]["logprob"] (llama-server 7635c1fd emits the first two;
// older builds emit probs[0]).
func ChosenLogprob(item map[string]any, idx int) (float64, error) {
	prefix := fmt.Sprintf("completion_probabilities[%d]", idx)
	type cand struct {
		label string
		val   any
	}
	var cands []cand
	if v, ok := item["logprob"]; ok {
		cands = append(cands, cand{prefix + ".logprob", v})
	}
	if top := asList(item["top_logprobs"]); len(top) > 0 {
		if m := asMap(top[0]); m != nil {
			cands = append(cands, cand{prefix + ".top_logprobs[0].logprob", m["logprob"]})
		}
	}
	if probs := asList(item["probs"]); len(probs) > 0 {
		if m := asMap(probs[0]); m != nil {
			cands = append(cands, cand{prefix + ".probs[0].logprob", m["logprob"]})
		}
	}
	for _, c := range cands {
		if f := Fnum(c.val); f != nil {
			return *f, nil
		}
	}
	return 0, CompletionError(fmt.Sprintf("%s logprob missing (checked logprob, top_logprobs[0].logprob, probs[0].logprob)", prefix))
}

func secondLogprob(item map[string]any) any {
	if top := asList(item["top_logprobs"]); len(top) > 1 {
		if m := asMap(top[1]); m != nil {
			if v, ok := m["logprob"]; ok {
				return v
			}
		}
	}
	if probs := asList(item["probs"]); len(probs) > 1 {
		if m := asMap(probs[1]); m != nil {
			return m["logprob"]
		}
	}
	return nil
}

// ParseCompletionResponse mirrors parse_completion_response: required
// timings keys, non-empty completion_probabilities with per-item id +
// chosen logprob, top1-top2 margins (nil when only top-1 emitted), and
// tokens falling back to cp_ids when the body omits "tokens".
func ParseCompletionResponse(body map[string]any) (CompletionResult, error) {
	if body == nil {
		return CompletionResult{}, CompletionError("completion response is not a JSON object")
	}
	timingsRaw := asMap(body["timings"])
	if timingsRaw == nil {
		return CompletionResult{}, CompletionError("missing timings object in /completion response")
	}
	outTimings := map[string]float64{}
	for _, key := range []string{"prompt_per_second", "predicted_per_second", "prompt_ms", "predicted_ms"} {
		v, present := timingsRaw[key]
		f := Fnum(v)
		if !present || f == nil {
			return CompletionResult{}, CompletionError(fmt.Sprintf("missing/invalid timings.%s in /completion response", key))
		}
		outTimings[key] = *f
	}
	cp := asList(body["completion_probabilities"])
	if len(cp) == 0 {
		return CompletionResult{}, CompletionError("missing completion_probabilities in /completion response")
	}
	res := CompletionResult{Timings: outTimings}
	for idx, rawItem := range cp {
		item := asMap(rawItem)
		if item == nil {
			return CompletionResult{}, CompletionError(fmt.Sprintf("completion_probabilities[%d] is not an object", idx))
		}
		lp, err := ChosenLogprob(item, idx)
		if err != nil {
			return CompletionResult{}, err
		}
		tid, ok := parityNumInt(item["id"])
		if !ok {
			return CompletionResult{}, CompletionError(fmt.Sprintf("completion_probabilities[%d].id missing", idx))
		}
		res.CpIDs = append(res.CpIDs, tid)
		res.ChosenLogprobs = append(res.ChosenLogprobs, lp)
		var margin *float64
		if sf := Fnum(secondLogprob(item)); sf != nil {
			m := lp - *sf
			margin = &m
		}
		res.Margins = append(res.Margins, margin)
	}
	if raw, present := body["tokens"]; present && raw != nil {
		lst := asList(raw)
		if lst == nil {
			return CompletionResult{}, CompletionError("invalid tokens array in /completion response")
		}
		toks := make([]int64, 0, len(lst))
		for _, e := range lst {
			n, ok := parityNumInt(e)
			if !ok {
				return CompletionResult{}, CompletionError("invalid tokens array in /completion response")
			}
			toks = append(toks, n)
		}
		res.Tokens = toks
		if len(res.Tokens) == 0 {
			// llama-server 7635c1fd returns "tokens": [] live
			// (MEASURED PR-4b gate); generated ids are cp_ids.
			res.Tokens = res.CpIDs
		}
	} else {
		res.Tokens = res.CpIDs
	}
	if len(res.Tokens) == 0 {
		return CompletionResult{}, CompletionError("empty tokens in /completion response")
	}
	for _, optKey := range []string{"prompt_n", "predicted_n"} {
		if f := Fnum(timingsRaw[optKey]); f != nil {
			outTimings[optKey] = *f
		}
	}
	res.CompletionProbabilitiesLen = len(cp)
	res.TokensLen = len(res.Tokens)
	return res, nil
}

// HTTPCompletion mirrors http_completion: POST /completion with greedy
// decoding (temperature 0, top_k 1, n_probs 2, cache_prompt false).
func HTTPCompletion(ctx context.Context, hc *http.Client, baseURL, prompt string, nPredict, seed int, timeout time.Duration) (CompletionResult, error) {
	if hc == nil {
		hc = http.DefaultClient
	}
	payload := map[string]any{
		"prompt": prompt, "n_predict": nPredict, "temperature": 0,
		"top_k": 1, "seed": seed, "n_probs": 2, "cache_prompt": false,
	}
	raw, _ := json.Marshal(payload)
	url := strings.TrimRight(baseURL, "/") + "/completion"
	reqCtx := ctx
	var cancel context.CancelFunc
	if timeout > 0 {
		reqCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return CompletionResult{}, CompletionError(err.Error())
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := hc.Do(req)
	if err != nil {
		return CompletionResult{}, CompletionError(fmt.Sprintf("request failed %s: %v", url, err))
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		detail := string(body)
		if len(detail) > 500 {
			detail = detail[:500]
		}
		return CompletionResult{}, CompletionError(fmt.Sprintf("HTTP %d from %s: %s", resp.StatusCode, url, detail))
	}
	dec := json.NewDecoder(bytes.NewReader(body))
	var parsed map[string]any
	if err := dec.Decode(&parsed); err != nil {
		snip := string(body)
		if len(snip) > 200 {
			snip = snip[:200]
		}
		return CompletionResult{}, CompletionError(fmt.Sprintf("invalid JSON from %s: %s", url, snip))
	}
	if parsed == nil {
		return CompletionResult{}, CompletionError("completion response is not a JSON object")
	}
	return ParseCompletionResponse(parsed)
}

// HTTPHealth mirrors http_health: true iff GET /health returns 2xx.
func HTTPHealth(ctx context.Context, hc *http.Client, baseURL string, timeout time.Duration) bool {
	if hc == nil {
		hc = http.DefaultClient
	}
	reqCtx := ctx
	var cancel context.CancelFunc
	if timeout > 0 {
		reqCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(reqCtx, http.MethodGet, strings.TrimRight(baseURL, "/")+"/health", nil)
	if err != nil {
		return false
	}
	resp, err := hc.Do(req)
	if err != nil {
		return false
	}
	defer httpbody.DrainAndClose(resp.Body)
	return resp.StatusCode >= 200 && resp.StatusCode < 300
}

// CompletionFunc is the daemon seam used by RunParity / RunBench.
type CompletionFunc func(prompt string, nPredict int) (CompletionResult, error)

// RunParity mirrors run_parity: greedy token-id exactness plus chosen
// logprob bound (FULL_MAX_ABS_LOGP full / CAP_MAX_ABS_LOGP cap), failing
// closed when the oracle baseline carries no expected logprobs. Returns
// the receipt-shaped map (mode/max_abs_limit/prompts/pass/failures).
func RunParity(mode string, baseline map[string]any, complete CompletionFunc) map[string]any {
	limit := FullMaxAbsLogP
	if mode != "full" {
		limit = CapMaxAbsLogP
	}
	var promptsOut []any
	var failures []string
	prompts := asList(baseline["prompts"])
	if len(prompts) == 0 {
		failures = append(failures, "oracle baseline has no prompts")
	}
	for idx, rawP := range prompts {
		p := asMap(rawP)
		if p == nil {
			p = map[string]any{}
		}
		expectedIDs := parityIntList(p["generated_token_ids"])
		expectedLP := parityFloatList(p["chosen_logprobs"])
		pid, _ := p["id"].(string)
		if pid == "" {
			pid = fmt.Sprintf("p%d", idx)
		}
		promptText, _ := p["prompt_text"].(string)
		nPredict := len(expectedIDs)
		if nPredict == 0 {
			nPredict = 64
		}
		var runFailures []string
		var actualIDs []int64
		var actualLP []float64
		var margins []any
		matched := 0
		exact := false
		var maxAbs *float64
		lpOK := false
		timings := map[string]float64{}
		resp, cerr := complete(promptText, nPredict)
		if cerr != nil {
			runFailures = append(runFailures, fmt.Sprintf("completion error: %s", cerr.Error()))
		} else {
			timings = resp.Timings
			if timings == nil {
				timings = map[string]float64{}
			}
			actualIDs = resp.Tokens
			actualLP = resp.ChosenLogprobs
			for _, m := range resp.Margins {
				if m == nil {
					margins = append(margins, nil)
				} else {
					margins = append(margins, *m)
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
					lpOK = false
					runFailures = append(runFailures, fmt.Sprintf("chosen_logprobs count %d != %d", len(actualLP), len(expectedLP)))
				} else {
					mx := 0.0
					for i := range actualLP {
						if d := math.Abs(actualLP[i] - expectedLP[i]); d > mx {
							mx = d
						}
					}
					maxAbs = &mx
					lpOK = finiteVal(mx) && mx <= limit
					if !lpOK {
						runFailures = append(runFailures, fmt.Sprintf("chosen logprob max_abs %.6f > %v", mx, limit))
					}
				}
			} else {
				lpOK = false
				runFailures = append(runFailures, "no expected chosen_logprobs in oracle baseline (fail-closed)")
			}
		}
		ok := len(runFailures) == 0
		for _, f := range runFailures {
			failures = append(failures, fmt.Sprintf("parity %s: %s", pid, f))
		}
		var expMargins any
		if asList(p["margins"]) != nil {
			expMargins = p["margins"]
		}
		timingsAny := map[string]any{}
		for k, v := range timings {
			timingsAny[k] = v
		}
		var maxAbsAny any
		if maxAbs != nil {
			maxAbsAny = *maxAbs
		}
		idsAny := func(ids []int64) []any {
			out := make([]any, len(ids))
			for i, id := range ids {
				out[i] = id
			}
			return out
		}
		if margins == nil {
			margins = []any{}
		}
		promptsOut = append(promptsOut, map[string]any{
			"id": pid, "expected_token_ids": idsAny(expectedIDs),
			"actual_token_ids": idsAny(actualIDs), "margins": margins,
			"expected_margins":     expMargins,
			"expected_token_count": len(expectedIDs), "actual_token_count": len(actualIDs),
			"matched_tokens": matched, "exact_token_match": exact,
			"expected_logprobs": len(expectedLP), "matched_logprobs": len(actualLP),
			"max_abs_chosen_logprob_diff": maxAbsAny, "max_abs_limit": limit,
			"logprob_ok": lpOK, "timings": timingsAny, "ok": ok,
			"failures": runFailures,
		})
	}
	if promptsOut == nil {
		promptsOut = []any{}
	}
	if failures == nil {
		failures = []string{}
	}
	return map[string]any{
		"mode": mode, "max_abs_limit": limit, "prompts": promptsOut,
		"pass": len(failures) == 0, "failures": failures,
	}
}
