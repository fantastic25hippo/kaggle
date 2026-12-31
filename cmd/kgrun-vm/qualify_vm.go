package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// qualify-vm is the Go port of verify_e2e.py's VM-local execution
// layer (BackendDaemon, GpuMonitor, /completion parity probe,
// cgroup/proc/ps/teardown checks). Two modes:
//   - single-shot: --base-url of an already-running server, one
//     /completion probe (for clean live A/B diff vs verify_e2e.py);
//   - lifecycle: config.backends launches each daemon in A/B/A order
//     (first two entries, then repeat of the first), probes it under
//     the 50ms GPU monitor, reads cgroup + /proc/<pid>/{io,fd},
//     shuts it down, and verifies [0, 0] MiB teardown VRAM.
type qualifyConfig struct {
	qualifyFragmentConfig
	BaseURL           string           `json:"base_url,omitempty"`
	Prompt            string           `json:"prompt,omitempty"`
	NPredict          int              `json:"n_predict,omitempty"`
	Seed              int              `json:"seed,omitempty"`
	TimeoutSec        float64          `json:"timeout_sec,omitempty"`
	StartupTimeoutSec float64          `json:"startup_timeout_sec,omitempty"`
	Pid               int              `json:"pid,omitempty"`
	Host              string           `json:"host,omitempty"`
	ObsDir            string           `json:"obs_dir,omitempty"`
	Backends          []qualifyBackend `json:"backends,omitempty"`
}

type qualifyBackend struct {
	Name       string            `json:"name"`
	Binary     string            `json:"binary"`
	LaunchArgs []string          `json:"launch_args,omitempty"`
	Env        map[string]string `json:"env,omitempty"`
	BackendArg []string          `json:"backend_arg,omitempty"`
	Port       int               `json:"port,omitempty"`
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
		if f, ok := finiteNumber(c.val); ok {
			return f, nil
		}
	}
	return 0, fmt.Errorf("completion_probabilities[%d] logprob missing (checked logprob, top_logprobs[0].logprob, probs[0].logprob)", idx)
}

func finiteNumber(v any) (float64, bool) {
	switch n := v.(type) {
	case float64:
		if !math.IsInf(n, 0) && !math.IsNaN(n) {
			return n, true
		}
	case int:
		return float64(n), true
	case json.Number:
		f, err := n.Float64()
		return f, err == nil && !math.IsInf(f, 0) && !math.IsNaN(f)
	}
	return 0, false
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

// parseCompletionResponse ports parse_completion_response exactly.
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
		v, ok := finiteNumber(timingsRaw[key])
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
		tid, isNum := finiteNumber(item["id"])
		if !isNum || tid != math.Trunc(tid) {
			return nil, fmt.Errorf("completion_probabilities[%d].id missing", idx)
		}
		res.CpIDs = append(res.CpIDs, int(tid))
		res.Logprobs = append(res.Logprobs, lp)
		var margin *float64
		if second, ok := finiteNumber(secondLogprob(item)); ok {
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
			f, ok := finiteNumber(t)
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
		if v, ok := finiteNumber(timingsRaw[opt]); ok {
			outTimings[opt] = v
		}
	}
	return res, nil
}

// httpCompletion posts the exact verify_e2e payload to /completion.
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

type qualifyProbeResult struct {
	Name        string             `json:"name,omitempty"`
	Pid         int                `json:"pid,omitempty"`
	Tokens      []int              `json:"tokens"`
	CpIDs       []int              `json:"cp_ids"`
	Logprobs    []float64          `json:"logprobs"`
	Margins     []*float64         `json:"margins"`
	Timings     map[string]float64 `json:"timings"`
	GpuMonitor  gpuMonitorResult   `json:"gpu_monitor"`
	Cgroup      cgroupResult       `json:"cgroup"`
	ProcIO      procIOResult       `json:"proc_io"`
	GgufFdsOpen int                `json:"gguf_fds_open"`
	StderrTail  string             `json:"stderr_tail"`
}

type qualifyOutput struct {
	Mode            string               `json:"mode"`
	Results         []qualifyProbeResult `json:"results,omitempty"`
	Tokens          []int                `json:"tokens,omitempty"`
	CpIDs           []int                `json:"cp_ids,omitempty"`
	Logprobs        []float64            `json:"logprobs,omitempty"`
	Margins         []*float64           `json:"margins,omitempty"`
	Timings         map[string]float64   `json:"timings,omitempty"`
	GpuMonitor      gpuMonitorResult     `json:"gpu_monitor"`
	Cgroup          cgroupResult         `json:"cgroup"`
	ProcIO          procIOResult         `json:"proc_io"`
	GgufFdsOpen     int                  `json:"gguf_fds_open"`
	TeardownVramMiB []float64            `json:"teardown_vram_mib"`
	Ps              *psCheckResult       `json:"ps,omitempty"`
	StderrTail      string               `json:"stderr_tail"`
}

func secondsOr(v float64, def time.Duration) time.Duration {
	if v > 0 {
		return time.Duration(v * float64(time.Second))
	}
	return def
}

func (cfg qualifyConfig) probeResult(name string, pid int, comp *completionResult, mon *gpuMonitor, deps qualifyDeps, stderrTail string) qualifyProbeResult {
	ggufOpen, ggufErr := ggufFdsOpen(deps.procRoot, pid)
	if ggufErr != nil {
		ggufOpen = -1
	}
	return qualifyProbeResult{
		Name:        name,
		Pid:         pid,
		Tokens:      comp.Tokens,
		CpIDs:       comp.CpIDs,
		Logprobs:    comp.Logprobs,
		Margins:     comp.Margins,
		Timings:     comp.Timings,
		GpuMonitor:  mon.snapshot(),
		Cgroup:      readCgroup(deps.cgroupRoot, deps.procSelf),
		ProcIO:      readProcIO(deps.procRoot, pid),
		GgufFdsOpen: ggufOpen,
		StderrTail:  stderrTail,
	}
}

func runQualifyVMWith(ctx context.Context, cfg qualifyConfig, deps qualifyDeps) (*qualifyOutput, error) {
	timeout := secondsOr(cfg.TimeoutSec, 900*time.Second)
	seed := cfg.Seed
	if seed == 0 {
		seed = 42
	}
	mon := newGPUMonitor(deps.gpuQueryFn)
	out := &qualifyOutput{Cgroup: readCgroup(deps.cgroupRoot, deps.procSelf)}
	if len(cfg.Backends) == 0 {
		// Single-shot probe against an already-running server.
		if cfg.BaseURL == "" {
			return nil, fmt.Errorf("qualify-vm: base_url required for single-shot probe (or backends for lifecycle mode)")
		}
		out.Mode = "single-shot"
		comp, err := httpCompletion(ctx, cfg.BaseURL, cfg.Prompt, cfg.NPredict, seed, timeout, deps.httpClient)
		if err != nil {
			return nil, err
		}
		pr := cfg.probeResult("", cfg.Pid, comp, mon, deps, "")
		out.Tokens, out.CpIDs, out.Logprobs, out.Margins, out.Timings = pr.Tokens, pr.CpIDs, pr.Logprobs, pr.Margins, pr.Timings
		out.GpuMonitor, out.ProcIO, out.GgufFdsOpen = pr.GpuMonitor, pr.ProcIO, pr.GgufFdsOpen
		out.TeardownVramMiB = mon.teardownVRAMMiB()
		ps := psCleanCheck("", os.Getpid(), deps.psRun)
		out.Ps = &ps
		return out, nil
	}
	// Lifecycle: A/B/A over the first two backend entries.
	out.Mode = "lifecycle"
	host := cfg.Host
	if host == "" {
		host = "127.0.0.1"
	}
	seq := cfg.Backends
	if len(seq) >= 2 {
		seq = []qualifyBackend{cfg.Backends[0], cfg.Backends[1], cfg.Backends[0]}
	}
	startupTimeout := secondsOr(cfg.StartupTimeoutSec, 900*time.Second)
	mon.start()
	defer mon.stop()
	for _, b := range seq {
		env := make([]string, 0, len(b.Env))
		keys := make([]string, 0, len(b.Env))
		for k := range b.Env {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			env = append(env, k+"="+b.Env[k])
		}
		obsDir := filepath.Join(cfg.ObsDir, b.Name)
		d := &backendDaemon{
			name: b.Name, binary: b.Binary, launchArgs: b.LaunchArgs, env: env,
			host: host, port: b.Port, obsDir: obsDir, backendArg: b.BackendArg,
			startBackend: deps.startBackend, startupTimeout: startupTimeout,
			requestTimeout: timeout, httpClient: deps.httpClient,
		}
		if err := d.start(); err != nil {
			return nil, err
		}
		comp, err := d.complete(ctx, cfg.Prompt, cfg.NPredict)
		pid := 0
		if d.proc != nil {
			pid = d.proc.Pid()
		}
		if err != nil {
			_ = d.shutdown()
			return nil, fmt.Errorf("backend %s completion: %w", b.Name, err)
		}
		pr := cfg.probeResult(b.Name, pid, comp, mon, deps, "")
		pr.StderrTail = d.logTail(600)
		d.shutdown()
		out.Results = append(out.Results, pr)
	}
	mon.stop()
	out.GpuMonitor = mon.snapshot()
	out.TeardownVramMiB = mon.teardownVRAMMiB()
	backend := ""
	if len(cfg.Backends) > 0 {
		backend = cfg.Backends[0].Binary
	}
	ps := psCleanCheck(backend, os.Getpid(), deps.psRun)
	out.Ps = &ps
	if len(out.Results) > 0 {
		last := out.Results[len(out.Results)-1]
		out.StderrTail = last.StderrTail
		out.ProcIO = last.ProcIO
		out.GgufFdsOpen = last.GgufFdsOpen
	}
	return out, nil
}

const qualifyVMUsage = "usage: kgrun-vm qualify-vm [--config path] [--base-url url]  (config JSON on stdin when --config omitted; QualifyVMRequest JSON with launch_a/launch_b+prompts selects fragment mode, --base-url selects single-shot)\n"

func runQualifyVM(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	var configPath, baseURL string
	for i := 0; i < len(args); i++ {
		switch {
		case args[i] == "-h" || args[i] == "--help":
			fmt.Fprint(stdout, qualifyVMUsage)
			return 0
		case args[i] == "--config" && i+1 < len(args):
			configPath = args[i+1]
			i++
		case args[i] == "--base-url" && i+1 < len(args):
			baseURL = args[i+1]
			i++
		case strings.HasPrefix(args[i], "--config="):
			configPath = strings.TrimPrefix(args[i], "--config=")
		case strings.HasPrefix(args[i], "--base-url="):
			baseURL = strings.TrimPrefix(args[i], "--base-url=")
		default:
			fmt.Fprintf(stderr, "kgrun-vm qualify-vm: unknown arg %q\n", args[i])
			return 2
		}
	}
	var raw []byte
	var err error
	if configPath != "" {
		raw, err = os.ReadFile(configPath)
	} else {
		raw, err = io.ReadAll(stdin)
	}
	if err != nil {
		fmt.Fprintf(stderr, "kgrun-vm qualify-vm: read config: %v\n", err)
		return 2
	}
	var cfg qualifyConfig
	if err := json.Unmarshal(raw, &cfg); err != nil {
		fmt.Fprintf(stderr, "kgrun-vm qualify-vm: parse config: %v\n", err)
		return 2
	}
	if baseURL != "" {
		cfg.BaseURL = baseURL
	}
	if cfg.isFragmentMode() {
		frag, ferr := runQualifyFragment(context.Background(), cfg, defaultQualifyDeps())
		if ferr != nil {
			fmt.Fprintf(stderr, "kgrun-vm qualify-vm: %v\n", ferr)
			return 1
		}
		_ = json.NewEncoder(stdout).Encode(frag)
		return 0
	}
	out, err := runQualifyVMWith(context.Background(), cfg, defaultQualifyDeps())
	if err != nil {
		fmt.Fprintf(stderr, "kgrun-vm qualify-vm: %v\n", err)
		return 1
	}
	_ = json.NewEncoder(stdout).Encode(out)
	return 0
}
