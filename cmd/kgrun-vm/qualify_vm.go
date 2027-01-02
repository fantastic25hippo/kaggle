package main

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

	"github.com/fantastic25hippo/kaggle/internal/vmutil"
)

// qualify-vm executes the QualifyVMRequest fragment protocol for
// `kgrun qualify --profile phase2|phase3`: launches A/B backend daemons,
// runs greedy parity and interleaved A/B/A benchmarks under the 50ms GPU
// monitor, reads cgroup + /proc/<pid>/{io,fd}, shuts down cleanly, and
// emits a JSON receipt fragment on stdout.
type qualifyConfig struct {
	qualifyFragmentConfig
	TimeoutSec        float64 `json:"timeout_sec,omitempty"`
	StartupTimeoutSec float64 `json:"startup_timeout_sec,omitempty"`
	Host              string  `json:"host,omitempty"`
	ObsDir            string  `json:"obs_dir,omitempty"`
}

type completionResult struct {
	Tokens    []int              `json:"tokens"`
	CpIDs     []int              `json:"cp_ids"`
	Logprobs  []float64          `json:"logprobs"`
	Margins   []*float64         `json:"margins"`
	Timings   map[string]float64 `json:"timings"`
	CPListLen int                `json:"completion_probabilities_len"`
	TokensLen int                `json:"tokens_len"`
}

// chosenLogprob extracts the chosen-token logprob across shapes:
// logprob, top_logprobs[0].logprob, probs[0].logprob.
func chosenLogprob(item map[string]any, idx int) (float64, error) {
	type cand struct {
		label string
		val   any
	}
	var candidates []cand
	if v, ok := item["logprob"]; ok {
		candidates = append(candidates, cand{fmt.Sprintf("completion_probabilities[%d].logprob", idx), v})
	}
	if top, ok := item["top_logprobs"].([]any); ok && len(top) > 0 {
		if m, ok := top[0].(map[string]any); ok {
			candidates = append(candidates, cand{fmt.Sprintf("completion_probabilities[%d].top_logprobs[0].logprob", idx), m["logprob"]})
		}
	}
	if probs, ok := item["probs"].([]any); ok && len(probs) > 0 {
		if m, ok := probs[0].(map[string]any); ok {
			candidates = append(candidates, cand{fmt.Sprintf("completion_probabilities[%d].probs[0].logprob", idx), m["logprob"]})
		}
	}
	for _, c := range candidates {
		if f, ok := vmutil.FiniteFloat(c.val); ok {
			return f, nil
		}
	}
	return 0, fmt.Errorf("completion_probabilities[%d] logprob missing (checked logprob, top_logprobs[0].logprob, probs[0].logprob)", idx)
}

func secondLogprob(item map[string]any) any {
	if top, ok := item["top_logprobs"].([]any); ok && len(top) > 1 {
		if m, ok := top[1].(map[string]any); ok {
			return m["logprob"]
		}
	}
	if probs, ok := item["probs"].([]any); ok && len(probs) > 1 {
		if m, ok := probs[1].(map[string]any); ok {
			return m["logprob"]
		}
	}
	return nil
}

// parseCompletionResponse parses a llama-server /completion response.
func parseCompletionResponse(body map[string]any) (*completionResult, error) {
	if body == nil {
		return nil, fmt.Errorf("completion response is not a JSON object")
	}
	timingsRaw, ok := body["timings"].(map[string]any)
	if !ok {
		return nil, fmt.Errorf("missing timings object in /completion response")
	}
	outTimings := map[string]float64{}
	for _, key := range []string{"prompt_per_second", "predicted_per_second", "prompt_ms", "predicted_ms"} {
		v, ok := vmutil.FiniteFloat(timingsRaw[key])
		if !ok {
			return nil, fmt.Errorf("missing/invalid timings.%s in /completion response", key)
		}
		outTimings[key] = v
	}
	cpRaw, ok := body["completion_probabilities"].([]any)
	if !ok || len(cpRaw) == 0 {
		return nil, fmt.Errorf("missing completion_probabilities in /completion response")
	}
	res := &completionResult{Timings: outTimings, CPListLen: len(cpRaw)}
	for idx, raw := range cpRaw {
		item, ok := raw.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("completion_probabilities[%d] is not an object", idx)
		}
		lp, err := chosenLogprob(item, idx)
		if err != nil {
			return nil, err
		}
		tid, isNum := vmutil.FiniteFloat(item["id"])
		if !isNum || tid != math.Trunc(tid) {
			return nil, fmt.Errorf("completion_probabilities[%d].id missing", idx)
		}
		res.CpIDs = append(res.CpIDs, int(tid))
		res.Logprobs = append(res.Logprobs, lp)
		var margin *float64
		if second, ok := vmutil.FiniteFloat(secondLogprob(item)); ok {
			m := lp - second
			margin = &m
		}
		res.Margins = append(res.Margins, margin)
	}
	if tokensRaw, present := body["tokens"]; present && tokensRaw != nil {
		arr, ok := tokensRaw.([]any)
		if !ok {
			return nil, fmt.Errorf("invalid tokens array in /completion response")
		}
		for _, t := range arr {
			f, ok := vmutil.FiniteFloat(t)
			if !ok || f != math.Trunc(f) {
				return nil, fmt.Errorf("invalid tokens array in /completion response")
			}
			res.Tokens = append(res.Tokens, int(f))
		}
		if len(res.Tokens) == 0 {
			// llama-server 7635c1fd returns "tokens": [] live
			// (MEASURED PR-4b gate); generated ids are cp_ids.
			res.Tokens = res.CpIDs
		}
	} else {
		res.Tokens = res.CpIDs
	}
	if len(res.Tokens) == 0 {
		return nil, fmt.Errorf("empty tokens in /completion response")
	}
	res.TokensLen = len(res.Tokens)
	for _, opt := range []string{"prompt_n", "predicted_n"} {
		if v, ok := vmutil.FiniteFloat(timingsRaw[opt]); ok {
			outTimings[opt] = v
		}
	}
	return res, nil
}

// httpCompletion posts the deterministic greedy payload to /completion.
func httpCompletion(ctx context.Context, baseURL, prompt string, nPredict, seed int, timeout time.Duration, client *http.Client) (*completionResult, error) {
	if seed == 0 {
		seed = 42
	}
	payload := map[string]any{
		"prompt":       prompt,
		"n_predict":    nPredict,
		"temperature":  0,
		"top_k":        1,
		"seed":         seed,
		"n_probs":      2,
		"cache_prompt": false,
	}
	raw, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	url := strings.TrimRight(baseURL, "/") + "/completion"
	reqCtx := ctx
	var cancel context.CancelFunc
	if timeout > 0 {
		reqCtx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}
	req, err := http.NewRequestWithContext(reqCtx, http.MethodPost, url, bytes.NewReader(raw))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	if client == nil {
		client = &http.Client{}
	}
	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("request failed %s: %w", url, err)
	}
	defer resp.Body.Close() //nolint:errcheck
	bodyRaw, _ := io.ReadAll(resp.Body)
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("HTTP %d from %s: %s", resp.StatusCode, url, truncate(string(bodyRaw), 500))
	}
	var body map[string]any
	if err := json.Unmarshal(bodyRaw, &body); err != nil {
		return nil, fmt.Errorf("invalid JSON from %s: %s", url, truncate(string(bodyRaw), 200))
	}
	if body == nil {
		return nil, fmt.Errorf("completion response is not a JSON object")
	}
	return parseCompletionResponse(body)
}

func truncate(s string, n int) string {
	if len(s) > n {
		return s[:n]
	}
	return s
}

// ---- qualify-vm runner ----

type qualifyDeps struct {
	httpClient   *http.Client
	gpuQueryFn   func() map[int]gpuRow
	startBackend backendStarter
	cgroupRoot   string
	procSelf     string
	procRoot     string
	psRun        psRunner
}

func defaultQualifyDeps() qualifyDeps {
	return qualifyDeps{
		httpClient:   &http.Client{},
		startBackend: defaultBackendStarter,
		cgroupRoot:   "/sys/fs/cgroup",
		procSelf:     "/proc/self/cgroup",
		procRoot:     "/proc",
		psRun:        defaultPSRunner,
	}
}

func secondsOr(v float64, def time.Duration) time.Duration {
	if v > 0 {
		return time.Duration(v * float64(time.Second))
	}
	return def
}

const qualifyVMUsage = "usage: kgrun-vm qualify-vm [--config path]  (QualifyVMRequest JSON on stdin when --config omitted)\n"

func runQualifyVM(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	cfg, _, code, ok := loadJSONConfigCLI[qualifyConfig]("qualify-vm", qualifyVMUsage, args, stdin, stdout, stderr)
	if !ok {
		return code
	}
	frag, err := runQualifyFragment(context.Background(), cfg, defaultQualifyDeps())
	if err != nil {
		fmt.Fprintf(stderr, "kgrun-vm qualify-vm: %v\n", err)
		return 1
	}
	_ = json.NewEncoder(stdout).Encode(frag)
	return 0
}
