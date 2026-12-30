package qualify_test

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func completionBody(tokens []int, logprobs []float64) map[string]any {
	cp := make([]any, len(tokens))
	for i := range tokens {
		cp[i] = map[string]any{"id": tokens[i], "probs": []any{map[string]any{"logprob": logprobs[i]}}}
	}
	return map[string]any{
		"tokens":                   tokensAny(tokens),
		"completion_probabilities": cp,
		"timings": map[string]any{
			"prompt_per_second": 100.0, "predicted_per_second": 50.0,
			"prompt_ms": 10.0, "predicted_ms": 20.0,
			"prompt_n": 4, "predicted_n": float64(len(tokens)),
		},
	}
}

func tokensAny(tokens []int) []any {
	out := make([]any, len(tokens))
	for i, t := range tokens {
		out[i] = t
	}
	return out
}

func TestHTTPCompletionHappyPath(t *testing.T) {
	var sentPath string
	var sentBody map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.URL.Path == "/health" {
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		sentPath = r.URL.Path
		_ = json.NewDecoder(r.Body).Decode(&sentBody)
		body := completionBody([]int{11, 22, 33}, []float64{-0.1, -0.2, -0.3})
		body["timings"].(map[string]any)["prompt_per_second"] = 123.5
		body["timings"].(map[string]any)["predicted_per_second"] = 45.5
		_ = json.NewEncoder(w).Encode(body)
	}))
	defer srv.Close()
	if !qualify.HTTPHealth(context.Background(), srv.Client(), srv.URL, 2*time.Second) {
		t.Fatal("http_health should be true")
	}
	res, err := qualify.HTTPCompletion(context.Background(), srv.Client(), srv.URL, "hello", 3, 42, 5*time.Second)
	if err != nil {
		t.Fatalf("HTTPCompletion: %v", err)
	}
	if sentPath != "/completion" {
		t.Fatalf("path=%q", sentPath)
	}
	if sentBody["prompt"] != "hello" || sentBody["n_predict"] != float64(3) ||
		sentBody["temperature"] != float64(0) || sentBody["top_k"] != float64(1) ||
		sentBody["seed"] != float64(42) || sentBody["n_probs"] != float64(2) ||
		sentBody["cache_prompt"] != false {
		t.Fatalf("sent body=%v", sentBody)
	}
	if len(res.Tokens) != 3 || res.Tokens[0] != 11 || res.Tokens[1] != 22 || res.Tokens[2] != 33 {
		t.Fatalf("tokens=%v", res.Tokens)
	}
	if len(res.ChosenLogprobs) != 3 || res.ChosenLogprobs[0] != -0.1 {
		t.Fatalf("logprobs=%v", res.ChosenLogprobs)
	}
	if res.Timings["prompt_per_second"] != 123.5 || res.Timings["predicted_per_second"] != 45.5 {
		t.Fatalf("timings=%v", res.Timings)
	}
	if res.Timings["predicted_n"] != 3 {
		t.Fatalf("predicted_n=%v", res.Timings["predicted_n"])
	}
}

func TestParseMissingTimingsRaisesLoudly(t *testing.T) {
	body := completionBody([]int{1, 2}, []float64{-0.1, -0.2})
	delete(body, "timings")
	if _, err := qualify.ParseCompletionResponse(body); err == nil {
		t.Fatal("expected error for missing timings")
	}
	if _, err := qualify.ParseCompletionResponse(map[string]any{
		"timings": map[string]any{},
		"completion_probabilities": []any{
			map[string]any{"id": 1, "probs": []any{map[string]any{"logprob": 0.0}}},
		},
	}); err == nil {
		t.Fatal("expected error for empty timings")
	}
}

func TestParseMissingCompletionProbabilitiesRaisesLoudly(t *testing.T) {
	body := completionBody([]int{1, 2}, []float64{-0.1, -0.2})
	delete(body, "completion_probabilities")
	if _, err := qualify.ParseCompletionResponse(body); err == nil {
		t.Fatal("expected error for missing completion_probabilities")
	}
	if _, err := qualify.ParseCompletionResponse(map[string]any{
		"timings":                  map[string]any{"prompt_per_second": 1, "predicted_per_second": 1, "prompt_ms": 1, "predicted_ms": 1},
		"completion_probabilities": []any{},
	}); err == nil {
		t.Fatal("expected error for empty completion_probabilities")
	}
}

func TestParseMissingLogprobRaisesLoudly(t *testing.T) {
	body := completionBody([]int{1, 2}, []float64{-0.1, -0.2})
	body["completion_probabilities"].([]any)[0].(map[string]any)["probs"] = []any{map[string]any{}}
	if _, err := qualify.ParseCompletionResponse(body); err == nil {
		t.Fatal("expected error for missing logprob")
	}
}

func TestParse7635c1fdCompletionProbabilitiesShape(t *testing.T) {
	body := map[string]any{
		"tokens": []any{11751, 11, 264},
		"completion_probabilities": []any{
			map[string]any{"id": 11751, "logprob": -0.0123, "top_logprobs": []any{
				map[string]any{"id": 11751, "logprob": -0.0123},
				map[string]any{"id": 99, "logprob": -4.5},
			}},
			map[string]any{"id": 11, "logprob": -0.0456, "top_logprobs": []any{
				map[string]any{"id": 11, "logprob": -0.0456},
			}},
			map[string]any{"id": 264, "top_logprobs": []any{
				map[string]any{"id": 264, "logprob": -0.0789},
				map[string]any{"id": 271, "logprob": -3.1},
			}},
		},
		"timings": map[string]any{
			"prompt_per_second": 20.9, "predicted_per_second": 63.5,
			"prompt_ms": 239.1, "predicted_ms": 991.2, "prompt_n": 5, "predicted_n": 3,
		},
	}
	res, err := qualify.ParseCompletionResponse(body)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(res.Tokens) != 3 || res.Tokens[0] != 11751 || res.Tokens[2] != 264 {
		t.Fatalf("tokens=%v", res.Tokens)
	}
	want := []float64{-0.0123, -0.0456, -0.0789}
	for i := range want {
		if res.ChosenLogprobs[i] != want[i] {
			t.Fatalf("chosen[%d]=%v want %v", i, res.ChosenLogprobs[i], want[i])
		}
	}
	if res.CompletionProbabilitiesLen != 3 || res.Timings["predicted_per_second"] != 63.5 {
		t.Fatalf("cp_len=%d timings=%v", res.CompletionProbabilitiesLen, res.Timings)
	}
	// Margins: item0 top1-top2 = -0.0123-(-4.5); item1 single -> nil.
	if res.Margins[0] == nil || *res.Margins[0] < 4.48 || *res.Margins[0] > 4.49 {
		t.Fatalf("margin0=%v", res.Margins[0])
	}
	if res.Margins[1] != nil {
		t.Fatalf("margin1 should be nil, got %v", *res.Margins[1])
	}
	// Mixed legacy probs item.
	body["completion_probabilities"].([]any)[2] = map[string]any{
		"id": 264, "probs": []any{map[string]any{"logprob": -0.0789}},
	}
	res2, err := qualify.ParseCompletionResponse(body)
	if err != nil || res2.ChosenLogprobs[2] != -0.0789 {
		t.Fatalf("mixed legacy: res=%v err=%v", res2.ChosenLogprobs, err)
	}
	// Direct top-level logprob with no lists.
	body["completion_probabilities"] = []any{map[string]any{"id": 11751, "logprob": -0.5}}
	res3, err := qualify.ParseCompletionResponse(body)
	if err != nil || res3.ChosenLogprobs[0] != -0.5 {
		t.Fatalf("direct logprob: %v %v", res3, err)
	}
	// Non-finite / non-numeric chosen logprob fails loudly.
	body["completion_probabilities"] = []any{map[string]any{"id": 11751, "logprob": "nan"}}
	if _, err := qualify.ParseCompletionResponse(body); err == nil {
		t.Fatal("expected error for string logprob")
	}
}

func TestParseTokensFallbackToCpIDs(t *testing.T) {
	body := completionBody([]int{5, 6}, []float64{-0.1, -0.2})
	delete(body, "tokens")
	res, err := qualify.ParseCompletionResponse(body)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	if len(res.Tokens) != 2 || res.Tokens[0] != 5 || res.Tokens[1] != 6 {
		t.Fatalf("tokens should fall back to cp_ids, got %v", res.Tokens)
	}
	if len(res.CpIDs) != 2 || res.CpIDs[0] != 5 {
		t.Fatalf("cp_ids=%v", res.CpIDs)
	}
	// Invalid tokens array fails loudly.
	body2 := completionBody([]int{5, 6}, []float64{-0.1, -0.2})
	body2["tokens"] = []any{"x", 6}
	if _, err := qualify.ParseCompletionResponse(body2); err == nil {
		t.Fatal("expected error for invalid tokens")
	}
	// Empty tokens list (live 7635c1fd always sends []) falls
	// back to cp_ids, same as omitted.
	body3 := completionBody([]int{5, 6}, []float64{-0.1, -0.2})
	body3["tokens"] = []any{}
	res3, err := qualify.ParseCompletionResponse(body3)
	if err != nil {
		t.Fatalf("parse empty tokens: %v", err)
	}
	if len(res3.Tokens) != 2 || res3.Tokens[0] != 5 || res3.Tokens[1] != 6 {
		t.Fatalf("empty tokens should fall back to cp_ids, got %v", res3.Tokens)
	}
}

type fakeCompleter struct {
	tokens   []int64
	logprobs []float64
	err      string
	calls    [][2]any
	pp, tg   float64
}

func (f *fakeCompleter) complete(prompt string, nPredict int) (qualify.CompletionResult, error) {
	f.calls = append(f.calls, [2]any{prompt, nPredict})
	if f.err != "" {
		return qualify.CompletionResult{}, qualify.CompletionError(f.err)
	}
	toks := f.tokens
	if toks == nil {
		toks = make([]int64, nPredict)
		for i := range toks {
			toks[i] = 7
		}
	}
	lps := f.logprobs
	if lps == nil {
		lps = make([]float64, len(toks))
		for i := range lps {
			lps[i] = -0.1
		}
	}
	pp, tg := f.pp, f.tg
	if pp == 0 {
		pp = 100
	}
	if tg == 0 {
		tg = 100
	}
	return qualify.CompletionResult{
		Tokens: toks, CpIDs: toks, ChosenLogprobs: lps,
		Margins: make([]*float64, len(toks)),
		Timings: map[string]float64{
			"prompt_per_second": pp, "predicted_per_second": tg,
			"prompt_ms": 10, "predicted_ms": 50,
		},
	}, nil
}

func parityBaseline(ids []int64, lps []float64) map[string]any {
	if ids == nil {
		ids = []int64{1, 2, 3, 4}
	}
	if lps == nil {
		lps = []float64{-0.1, -0.2, -0.3, -0.4}
	}
	idAny := make([]any, len(ids))
	for i, id := range ids {
		idAny[i] = id
	}
	lpAny := make([]any, len(lps))
	for i, lp := range lps {
		lpAny[i] = lp
	}
	return map[string]any{"prompts": []any{map[string]any{
		"id": "p1", "prompt_text": "prompt",
		"generated_token_ids": idAny, "chosen_logprobs": lpAny,
	}}}
}

func TestRunParityExactPass(t *testing.T) {
	d := &fakeCompleter{tokens: []int64{1, 2, 3, 4}, logprobs: []float64{-0.1, -0.2, -0.3, -0.4}}
	res := qualify.RunParity("full", parityBaseline(nil, nil), d.complete)
	if res["pass"] != true {
		t.Fatalf("pass=%v failures=%v", res["pass"], res["failures"])
	}
	if len(d.calls) != 1 || d.calls[0][0] != "prompt" || d.calls[0][1] != 4 {
		t.Fatalf("calls=%v", d.calls)
	}
	p := res["prompts"].([]any)[0].(map[string]any)
	if p["exact_token_match"] != true || p["logprob_ok"] != true {
		t.Fatalf("prompt=%v", p)
	}
	if p["max_abs_chosen_logprob_diff"] != 0.0 || p["actual_token_count"] != 4 {
		t.Fatalf("prompt=%v", p)
	}
}

func TestRunParityTokenMismatchFails(t *testing.T) {
	d := &fakeCompleter{tokens: []int64{1, 9, 3, 4}, logprobs: []float64{-0.1, -0.2, -0.3, -0.4}}
	res := qualify.RunParity("full", parityBaseline(nil, nil), d.complete)
	if res["pass"] != false {
		t.Fatal("expected fail")
	}
	p := res["prompts"].([]any)[0].(map[string]any)
	if p["exact_token_match"] != false || p["matched_tokens"] != 3 {
		t.Fatalf("prompt=%v", p)
	}
	found := false
	for _, f := range res["failures"].([]string) {
		if strings.Contains(f, "first_diff=1") {
			found = true
		}
	}
	if !found {
		t.Fatalf("failures=%v", res["failures"])
	}
}

func TestRunParityLengthMismatchFailsWithoutSliceMasking(t *testing.T) {
	for _, toks := range [][]int64{{1, 2, 3}, {1, 2, 3, 4, 5}} {
		lps := make([]float64, len(toks))
		for i := range lps {
			lps[i] = -0.1
		}
		d := &fakeCompleter{tokens: toks, logprobs: lps}
		res := qualify.RunParity("full", parityBaseline(nil, nil), d.complete)
		if res["pass"] != false {
			t.Fatalf("expected fail for %v", toks)
		}
		found := false
		for _, f := range res["failures"].([]string) {
			if strings.Contains(f, "length mismatch") {
				found = true
			}
		}
		p := res["prompts"].([]any)[0].(map[string]any)
		if !found || p["exact_token_match"] != false || p["logprob_ok"] != false {
			t.Fatalf("toks=%v failures=%v prompt=%v", toks, res["failures"], p)
		}
	}
}

func TestRunParityLogprobBoundFullVsCap(t *testing.T) {
	offset := []float64{-0.1, -0.2, -0.33, -0.4} // max abs diff 0.03
	d := &fakeCompleter{tokens: []int64{1, 2, 3, 4}, logprobs: offset}
	full := qualify.RunParity("full", parityBaseline(nil, nil), d.complete)
	if full["pass"] != false {
		t.Fatal("full mode must fail at 0.03 > 0.02")
	}
	p := full["prompts"].([]any)[0].(map[string]any)
	mx := p["max_abs_chosen_logprob_diff"].(float64)
	if p["logprob_ok"] != false || mx < 0.029 || mx > 0.031 {
		t.Fatalf("full prompt=%v", p)
	}
	capRes := qualify.RunParity("cap", parityBaseline(nil, nil), d.complete)
	if capRes["pass"] != true {
		t.Fatalf("cap mode must pass at 0.03 <= 0.10: %v", capRes["failures"])
	}
	if capRes["prompts"].([]any)[0].(map[string]any)["logprob_ok"] != true {
		t.Fatal("cap logprob_ok should be true")
	}
}

func TestOracleSummaryNemochonkQwen36(t *testing.T) {
	root := qualifyRepoRoot(t)
	oracleDir := root + "/t4x2-kaggle-engine/oracles"
	cases := []struct {
		model, wantFull, wantCap string
	}{
		{"nemochonk", "baseline_cpu_spillover", "baseline_cpu_spillover"},
		{"qwen36", "baseline_full_vram", "baseline_20gib_cap_40pct_spill"},
	}
	for _, tc := range cases {
		oracle, err := qualify.FindOracle(tc.model, "", oracleDir, nil)
		if err != nil {
			t.Fatalf("%s FindOracle: %v", tc.model, err)
		}
		for mode, want := range map[string]string{"full": tc.wantFull, "cap": tc.wantCap} {
			key, baseline, err := qualify.PickBaseline(oracle, mode)
			if err != nil {
				t.Fatalf("%s/%s PickBaseline: %v", tc.model, mode, err)
			}
			if key != want {
				t.Fatalf("%s/%s baseline=%q want %q", tc.model, mode, key, want)
			}
			// Oracle summary check: 3 prompts x 64 ids/logprobs (golden).
			prompts := baseline["prompts"].([]any)
			if len(prompts) != 3 {
				t.Fatalf("%s/%s prompts=%d want 3", tc.model, mode, len(prompts))
			}
			for _, rp := range prompts {
				p := rp.(map[string]any)
				if len(p["generated_token_ids"].([]any)) != 64 || len(p["chosen_logprobs"].([]any)) != 64 {
					t.Fatalf("%s/%s prompt %v ids/lps len mismatch", tc.model, mode, p["id"])
				}
			}
		}
	}
}
