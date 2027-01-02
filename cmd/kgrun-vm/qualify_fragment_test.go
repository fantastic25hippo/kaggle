package main

import (
	"context"
	"fmt"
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
	if err := os.WriteFile(filepath.Join(cg, "memory.events"), []byte("oom_kill 0\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(cg, "memory.current"), []byte("1048576\n"), 0o644); err != nil {
		t.Fatal(err)
	}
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

type fakeVMCompleter struct {
	tokens   []int
	logprobs []float64
	err      string
	calls    [][2]any
	pp, tg   float64
}

func (f *fakeVMCompleter) complete(prompt string, nPredict int) (*completionResult, error) {
	f.calls = append(f.calls, [2]any{prompt, nPredict})
	if f.err != "" {
		return nil, fmt.Errorf("%s", f.err)
	}
	toks := f.tokens
	if toks == nil {
		toks = make([]int, nPredict)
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
	return &completionResult{
		Tokens: toks, CpIDs: toks, Logprobs: lps, Margins: make([]*float64, len(toks)),
		Timings: map[string]float64{"prompt_per_second": pp, "predicted_per_second": tg, "prompt_ms": 10, "predicted_ms": 50},
	}, nil
}

func vmParityPrompts(ids []any, lps []any) []map[string]any {
	if ids == nil {
		ids = []any{float64(1), float64(2), float64(3), float64(4)}
	}
	if lps == nil {
		lps = []any{-0.1, -0.2, -0.3, -0.4}
	}
	return []map[string]any{{
		"id": "p1", "prompt_text": "prompt",
		"generated_token_ids": ids, "chosen_logprobs": lps,
	}}
}

func TestVMRunParityExactAndErrors(t *testing.T) {
	// Exact pass
	d := &fakeVMCompleter{tokens: []int{1, 2, 3, 4}, logprobs: []float64{-0.1, -0.2, -0.3, -0.4}}
	res := vmRunParity("full", vmParityPrompts(nil, nil), d.complete)
	if res["pass"] != true || len(d.calls) != 1 || d.calls[0][0] != "prompt" || d.calls[0][1] != 4 {
		t.Fatalf("exact pass wrong: res=%v calls=%v", res, d.calls)
	}
	p := res["prompts"].([]any)[0].(map[string]any)
	if p["exact_token_match"] != true || p["logprob_ok"] != true || p["max_abs_chosen_logprob_diff"] != 0.0 || p["actual_token_count"] != 4 {
		t.Fatalf("exact prompt wrong: %v", p)
	}

	// Token mismatch reports first_diff=1
	dMis := &fakeVMCompleter{tokens: []int{1, 9, 3, 4}, logprobs: []float64{-0.1, -0.2, -0.3, -0.4}}
	resMis := vmRunParity("full", vmParityPrompts(nil, nil), dMis.complete)
	pm := resMis["prompts"].([]any)[0].(map[string]any)
	if resMis["pass"] != false || pm["exact_token_match"] != false || pm["matched_tokens"] != 3 {
		t.Fatalf("mismatch wrong: %v", pm)
	}
	if !strings.Contains(strings.Join(resMis["failures"].([]string), ";"), "first_diff=1") {
		t.Fatalf("missing first_diff=1 in %v", resMis["failures"])
	}

	// Length mismatch (shorter and longer) fails without slice masking
	for _, toks := range [][]int{{1, 2, 3}, {1, 2, 3, 4, 5}} {
		lps := make([]float64, len(toks))
		for i := range lps {
			lps[i] = -0.1
		}
		dLen := &fakeVMCompleter{tokens: toks, logprobs: lps}
		resLen := vmRunParity("full", vmParityPrompts(nil, nil), dLen.complete)
		pl := resLen["prompts"].([]any)[0].(map[string]any)
		if resLen["pass"] != false || pl["exact_token_match"] != false || pl["logprob_ok"] != false ||
			!strings.Contains(strings.Join(resLen["failures"].([]string), ";"), "length mismatch") {
			t.Fatalf("len mismatch toks=%v res=%v", toks, resLen)
		}
	}

	// Logprob bound: 0.03 fails full (<=0.02) and passes cap (<=0.10)
	dOff := &fakeVMCompleter{tokens: []int{1, 2, 3, 4}, logprobs: []float64{-0.1, -0.2, -0.33, -0.4}}
	full := vmRunParity("full", vmParityPrompts(nil, nil), dOff.complete)
	pf := full["prompts"].([]any)[0].(map[string]any)
	mx := pf["max_abs_chosen_logprob_diff"].(float64)
	if full["pass"] != false || pf["logprob_ok"] != false || mx < 0.029 || mx > 0.031 {
		t.Fatalf("full bound wrong: %v", pf)
	}
	capRes := vmRunParity("cap", vmParityPrompts(nil, nil), dOff.complete)
	if capRes["pass"] != true || capRes["prompts"].([]any)[0].(map[string]any)["logprob_ok"] != true {
		t.Fatalf("cap bound wrong: %v", capRes)
	}

	// Fail-closed when baseline carries no expected logprobs
	noLP := vmRunParity("full", vmParityPrompts(nil, []any{}), d.complete)
	if noLP["pass"] != false || !strings.Contains(strings.Join(noLP["failures"].([]string), ";"), "fail-closed") {
		t.Fatalf("missing logprobs must fail closed: %v", noLP)
	}
}

func TestVMRunBenchInterleavedAndError(t *testing.T) {
	cfg := qualifyConfig{qualifyFragmentConfig: qualifyFragmentConfig{
		Mode: "full", Repeats: 3, PPLengths: []int{64}, TGTokens: []int{8},
		Prompts: []map[string]any{{"id": "p1", "prompt_text": "The capital of France is", "prompt_token_count": float64(5)}},
	}}
	da := &fakeVMCompleter{pp: 100, tg: 40}
	db := &fakeVMCompleter{pp: 200, tg: 80}
	res := vmRunBench(cfg, map[string]vmCompleter{"A": da.complete, "B": db.complete})
	if res["pass"] != true || len(da.calls) != 18 || len(db.calls) != 9 {
		t.Fatalf("pass=%v calls A=%d B=%d", res["pass"], len(da.calls), len(db.calls))
	}
	cases := res["cases"].(map[string]any)
	if len(cases) != 3 {
		t.Fatalf("cases=%d want 3", len(cases))
	}
	for cid, recAny := range cases {
		rec := recAny.(map[string]any)
		var labels []string
		for _, r := range rec["runs"].([]any) {
			run := r.(map[string]any)
			labels = append(labels, run["label"].(string))
			if run["ok"] != true {
				t.Fatalf("%s run not ok: %v", cid, run)
			}
			if _, has := run["elapsed_s"]; has {
				t.Fatalf("%s run must not carry elapsed_s", cid)
			}
		}
		if strings.Join(labels, ",") != "A,B,A,A,B,A,A,B,A" {
			t.Fatalf("%s labels=%v", cid, labels)
		}
		sum := rec["summary"].(map[string]any)
		if sum["A"].(map[string]any)["n"] != 6 || sum["B"].(map[string]any)["n"] != 3 || sum["B_over_A"] != 2.0 {
			t.Fatalf("%s summary=%v", cid, sum)
		}
	}
	if vmBenchMedian(res, "pp_m64") != 200.0 || vmBenchMedian(res, "tg_n8") != 80.0 {
		t.Fatalf("medians pp=%v tg=%v", vmBenchMedian(res, "pp_m64"), vmBenchMedian(res, "tg_n8"))
	}

	// Completion error marks bench failed and omits B from summary
	da2 := &fakeVMCompleter{pp: 100, tg: 40}
	db2 := &fakeVMCompleter{err: "boom"}
	errRes := vmRunBench(cfg, map[string]vmCompleter{"A": da2.complete, "B": db2.complete})
	if errRes["pass"] != false || !strings.Contains(strings.Join(errRes["failures"].([]string), ";"), "boom") {
		t.Fatalf("expected boom failure: %v", errRes["failures"])
	}
	pp := errRes["pp"].(map[string]any)["pp_m64"].(map[string]any)
	if _, hasB := pp["B"]; hasB || pp["A"].(map[string]any)["n"] != 6 {
		t.Fatalf("pp summary wrong: %v", pp)
	}
}

func TestVMParseMoeAndDumpLines(t *testing.T) {
	c5 := `T4X2_OBS_MOE {"tg_hits":100,"tg_misses":20,"tg_miss_bytes":12800,"pp_hits":60,"pp_misses":20,"pp_miss_bytes":12800,"global_hits":160,"global_misses":40,"global_hit_pct_count":80.00,"global_hit_pct_bytes":75.00,"per_gpu_hit_pct":[82.50,77.50],"h2d_miss_bytes":25600,"cpu_experts":4,"exposed_h2d_ms":1.250}`
	text := strings.Join([]string{
		"prefix log line", c5,
		`T4X2_OBS_MOE_PP {"phase":"pp","global_hits":3}`,
		`T4X2_OBS_MOE_TG {"global_hits":9}`,
		`T4X2_LAYER_TAP {"layer":1,"values":[1.0]}`,
	}, "\n")
	moes := vmParseMoeLines(text)
	if len(moes) != 3 || moes[0]["global_hits"] != float64(160) || moes[0]["exposed_h2d_ms"] != 1.25 ||
		moes[1]["phase"] != "pp" || moes[2]["phase"] != "tg" {
		t.Fatalf("moes=%v", moes)
	}
	dumps := vmParseDumpLines(text)
	if len(dumps) != 1 || dumps[0]["layer"] != float64(1) {
		t.Fatalf("dumps=%v", dumps)
	}
}

func TestVMTeardownCheckBarAndTarget(t *testing.T) {
	mon := newGPUMonitor(func() map[int]gpuRow { return map[int]gpuRow{0: {UsedMiB: 1000}, 1: {UsedMiB: 900}} })
	mon.sampleOnce()
	res, peak, post := vmTeardownCheck(mon, map[int]gpuRow{0: {UsedMiB: 0}, 1: {UsedMiB: 0}})
	if res["pass"] != true || res["within_hard_bar"] != true || res["at_target_0_0"] != true || peak[0] != 1000 || post[0] != 0 {
		t.Fatalf("zero post=%v peak=%v post=%v", res, peak, post)
	}
	resBar, _, _ := vmTeardownCheck(mon, map[int]gpuRow{0: {UsedMiB: 256}, 1: {UsedMiB: 128}})
	if resBar["pass"] != true || resBar["within_hard_bar"] != true || resBar["at_target_0_0"] != false {
		t.Fatalf("bar post=%v", resBar)
	}
	resOver, _, _ := vmTeardownCheck(mon, map[int]gpuRow{0: {UsedMiB: 256.5}, 1: {UsedMiB: 0}})
	if resOver["pass"] != false || resOver["within_hard_bar"] != false {
		t.Fatalf("over post=%v", resOver)
	}
	monOff := &gpuMonitor{available: false, peakMiB: map[int]float64{}}
	resOff, _, _ := vmTeardownCheck(monOff, nil)
	if resOff["pass"] != false || resOff["error"] != "nvidia-smi unavailable" {
		t.Fatalf("off=%v", resOff)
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
