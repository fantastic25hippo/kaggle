package main

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

const fakeFragBackendPy = `
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
print('T4X2_OBS_MOE {"phase":"pp","sync_counter":12,"graph_recapture_count":0,"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,"exposed_h2d_ms":1.5,"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,"pinned_mib":256.0,"meta_split1_syncs":0,"host_call_overhead_pct":1.0,"host_call_us_per_layer":3.0}', flush=True)
port = 0
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i+1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(ln)
        body = b'{"tokens":[1,2],"completion_probabilities":[{"id":1,"logprob":-0.1,"top_logprobs":[{"logprob":-0.1},{"logprob":-1.1}]},{"id":2,"logprob":-0.2,"probs":[{"logprob":-0.2},{"logprob":-2.2}]}],"timings":{"prompt_per_second":10,"predicted_per_second":20,"prompt_ms":1,"predicted_ms":2}}'
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers()
        self.wfile.write(body)
HTTPServer(("127.0.0.1", port), H).serve_forever()
`

func fragTestDeps(t *testing.T) qualifyDeps {
	t.Helper()
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 required for fake backend")
	}
	helper := filepath.Join(t.TempDir(), "fake_frag_backend.py")
	if err := os.WriteFile(helper, []byte(fakeFragBackendPy), 0o644); err != nil {
		t.Fatal(err)
	}
	deps := defaultQualifyDeps()
	deps.startBackend = func(_, _ string, argv, env []string, logPath string) (backendProc, error) {
		f, err := os.Create(logPath)
		if err != nil {
			return nil, err
		}
		cmd := exec.Command("python3", append([]string{helper}, argv...)...)
		cmd.Stdout = f
		cmd.Stderr = f
		cmd.Env = env
		if err := cmd.Start(); err != nil {
			return nil, err
		}
		return &osBackendProc{cmd: cmd}, nil
	}
	deps.gpuQueryFn = func() map[int]gpuRow {
		return map[int]gpuRow{0: {UsedMiB: 100, TotalMiB: 15360}, 1: {UsedMiB: 0, TotalMiB: 15360}}
	}
	// Fake GPU0 reads 100 MiB used throughout (peak + teardown).
	deps.psRun = func() (string, error) { return " 101 bash x\n", nil }
	cg := t.TempDir()
	os.WriteFile(filepath.Join(cg, "memory.events"), []byte("oom_kill 0\n"), 0o644)
	os.WriteFile(filepath.Join(cg, "memory.current"), []byte("1048576\n"), 0o644)
	deps.cgroupRoot = cg
	deps.procSelf = filepath.Join(t.TempDir(), "absent")
	return deps
}

func fragTestConfig() qualifyConfig {
	return qualifyConfig{
		qualifyFragmentConfig: qualifyFragmentConfig{
			Model: "nemochonk", Mode: "full", PhaseProfile: "phase3",
			BaselineKey: "baseline_cpu_spillover",
			Backend:     "fake-b", BackendA: "fake-a",
			Prompts: []map[string]any{{
				"id":                  "p0",
				"prompt_text":         "The capital of France is",
				"generated_token_ids": []any{float64(1), float64(2)},
				"chosen_logprobs":     []any{-0.1, -0.2},
				"prompt_token_count":  float64(5),
			}},
			PPLengths:   []int{256},
			TGTokens:    []int{2},
			Repeats:     3,
			T4X2TPCache: 1,
			LaunchA:     &vmLaunch{},
			LaunchB:     &vmLaunch{},
		},
		ObsDir:            "",
		StartupTimeoutSec: 10,
		TimeoutSec:        10,
	}
}

func TestQualifyFragmentMode(t *testing.T) {
	deps := fragTestDeps(t)
	cfg := fragTestConfig()
	cfg.ObsDir = t.TempDir()
	if !cfg.isFragmentMode() {
		t.Fatal("expected fragment mode detection")
	}
	frag, err := runQualifyFragment(context.Background(), cfg, deps)
	if err != nil {
		t.Fatalf("fragment: %v", err)
	}
	parity, _ := frag["parity"].(map[string]any)
	if parity["pass"] != true {
		t.Fatalf("parity pass != true: %+v", parity)
	}
	prompts, _ := parity["prompts"].([]any)
	if len(prompts) != 1 {
		t.Fatalf("prompts len=%d", len(prompts))
	}
	p0 := prompts[0].(map[string]any)
	if p0["exact_token_match"] != true || p0["logprob_ok"] != true || p0["ok"] != true {
		t.Fatalf("p0 wrong: %+v", p0)
	}
	bench, _ := frag["benchmark"].(map[string]any)
	if bench["pass"] != true {
		t.Fatalf("bench pass != true: %+v", bench["failures"])
	}
	if got := vmBenchMedian(bench, "tg_n2"); got != 20.0 {
		t.Fatalf("tg median=%v want 20", got)
	}
	if got := vmBenchMedian(bench, "pp_m256"); got != 10.0 {
		t.Fatalf("pp median=%v want 10", got)
	}
	if got := vmBenchMedian(bench, "pp_p0"); got != 10.0 {
		t.Fatalf("pp_p0 median=%v want 10", got)
	}
	moe, _ := frag["moe"].([]any)
	if len(moe) != 1 {
		t.Fatalf("moe lines=%d want 1 (fragment carries candidate B lines only)", len(moe))
	}
	mt, _ := frag["moe_telemetry"].(map[string]any)
	if mt["counters_wired"] != true || mt["lines"] != 1 {
		t.Fatalf("moe_telemetry wrong: %+v", mt)
	}
	if frag["gguf_fd_closed"] != true {
		t.Fatalf("gguf_fd_closed=%v", frag["gguf_fd_closed"])
	}
	if frag["rchar_delta"] == nil {
		t.Fatal("rchar_delta nil")
	}
	thr, _ := frag["throughput"].(map[string]any)
	if thr["decode_tok_s"] != 20.0 || thr["full_decode_tok_s"] != 20.0 || thr["pp256_tok_s"] != 10.0 {
		t.Fatalf("throughput wrong: %+v", thr)
	}
	cg, _ := frag["cgroup"].(map[string]any)
	if cg["oom_kill"] != int64(0) || cg["oom_kill_zero"] != true {
		t.Fatalf("cgroup wrong: %+v", cg)
	}
	peak, _ := frag["vram_peak_mib"].([]float64)
	if len(peak) != 2 || peak[0] != 100 {
		t.Fatalf("vram_peak=%v", peak)
	}
	td, _ := frag["teardown_vram_mib"].([]float64)
	if len(td) != 2 {
		t.Fatalf("teardown=%v", td)
	}
	ps, _ := frag["ps"].(psCheckResult)
	if !ps.Clean {
		t.Fatalf("ps not clean: %+v", ps)
	}
}

func TestQualifyFragmentMissingBinary(t *testing.T) {
	cfg := qualifyConfig{
		qualifyFragmentConfig: qualifyFragmentConfig{
			Model: "nemochonk", Mode: "full",
			Prompts: []map[string]any{{"prompt_text": "hi"}},
			LaunchA: &vmLaunch{},
			LaunchB: &vmLaunch{},
			Repeats: 3,
		},
	}
	_, err := runQualifyFragment(context.Background(), cfg, fragTestDeps(t))
	if err == nil || !strings.Contains(err.Error(), "backend binary required") {
		t.Fatalf("expected binary-required error, got %v", err)
	}
}

func TestFragmentDetectionVsSingleShot(t *testing.T) {
	// Single-shot config (slice-1 shape) is not fragment mode.
	ss := qualifyConfig{BaseURL: "http://127.0.0.1:9", Prompt: "p", NPredict: 1}
	if ss.isFragmentMode() {
		t.Fatal("single-shot misdetected as fragment")
	}
	// Fragment CLI with launches/prompts but no binary exits 1.
	req := `{"model":"nemochonk","mode":"full","prompts":[{"prompt_text":"hi"}],"launch_a":{},"launch_b":{},"repeats":3}`
	var out, errb strings.Builder
	code := runQualifyVM(nil, strings.NewReader(req), &out, &errb)
	// NOTE: runQualifyVM uses default deps; fragment mode must fail
	// closed on missing binary before spawning anything.
	if code != 1 {
		t.Fatalf("fragment CLI exit=%d want 1 stderr=%s out=%s", code, errb.String(), out.String())
	}
	if !strings.Contains(errb.String(), "backend binary required") {
		t.Fatalf("stderr=%s", errb.String())
	}
}

const fakeFragSIGTERMBackendPy = `
import signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
def on_term(signum, frame):
    print('T4X2_OBS_MOE {"phase":"tg","sync_counter":7,"graph_recapture_count":0,"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,"exposed_h2d_ms":2.25,"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,"pinned_mib":128.0,"meta_split1_syncs":0,"host_call_overhead_pct":0.5,"host_call_us_per_layer":2.0}', flush=True)
    sys.exit(0)
signal.signal(signal.SIGTERM, on_term)
port = 0
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i+1])
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers()
        self.wfile.write(b'{"status":"ok"}')
    def do_POST(self):
        ln = int(self.headers.get("Content-Length") or 0)
        self.rfile.read(ln)
        body = b'{"tokens":[1,2],"completion_probabilities":[{"id":1,"logprob":-0.1,"top_logprobs":[{"logprob":-0.1},{"logprob":-1.1}]},{"id":2,"logprob":-0.2,"probs":[{"logprob":-0.2},{"logprob":-2.2}]}],"timings":{"prompt_per_second":10,"predicted_per_second":20,"prompt_ms":1,"predicted_ms":2}}'
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers()
        self.wfile.write(body)
HTTPServer(("127.0.0.1", port), H).serve_forever()
`

func TestQualifyFragmentSIGTERMFlushAndUnreadableProc(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 required for fake backend")
	}
	helper := filepath.Join(t.TempDir(), "fake_sigterm_backend.py")
	if err := os.WriteFile(helper, []byte(fakeFragSIGTERMBackendPy), 0o644); err != nil {
		t.Fatal(err)
	}
	deps := fragTestDeps(t)
	deps.startBackend = func(_, _ string, argv, env []string, logPath string) (backendProc, error) {
		f, err := os.Create(logPath)
		if err != nil {
			return nil, err
		}
		cmd := exec.Command("python3", append([]string{helper}, argv...)...)
		cmd.Stdout = f
		cmd.Stderr = f
		cmd.Env = env
		if err := cmd.Start(); err != nil {
			_ = f.Close()
			return nil, err
		}
		_ = f.Close()
		return &osBackendProc{cmd: cmd}, nil
	}
	// Unreadable /proc root must force gguf_fd_closed=false even when backend logs gguf_fd_closed=true.
	deps.procRoot = filepath.Join(t.TempDir(), "nonexistent-proc")

	cfg := fragTestConfig()
	cfg.ObsDir = t.TempDir()
	frag, err := runQualifyFragment(context.Background(), cfg, deps)
	if err != nil {
		t.Fatalf("fragment: %v", err)
	}
	moe, _ := frag["moe"].([]any)
	if len(moe) != 1 {
		t.Fatalf("expected SIGTERM-flushed T4X2_OBS_MOE line to be captured after shutdown, got %d lines", len(moe))
	}
	mt, _ := frag["moe_telemetry"].(map[string]any)
	if mt["counters_wired"] != true || mt["exposed_h2d_ms"] != 2.25 {
		t.Fatalf("unexpected SIGTERM-flushed moe_telemetry: %+v", mt)
	}
	if frag["gguf_fd_closed"] != false {
		t.Fatalf("expected unreadable /proc to set gguf_fd_closed=false, got %v", frag["gguf_fd_closed"])
	}
}
