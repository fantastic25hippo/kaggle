package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func completionBody(tokens any, cp []any) map[string]any {
	body := map[string]any{
		"timings": map[string]any{
			"prompt_per_second": 100.0, "predicted_per_second": 50.0,
			"prompt_ms": 10.0, "predicted_ms": 20.0, "prompt_n": 3, "predicted_n": 2,
		},
		"completion_probabilities": cp,
	}
	if tokens != nil {
		body["tokens"] = tokens
	}
	return body
}

func TestParseCompletionShapes(t *testing.T) {
	// Shape 1: direct logprob + top_logprobs margins; tokens present.
	body := completionBody([]any{float64(11), float64(22)}, []any{
		map[string]any{"id": float64(11), "logprob": -0.1, "top_logprobs": []any{
			map[string]any{"logprob": -0.1}, map[string]any{"logprob": -1.1}}},
		map[string]any{"id": float64(22), "logprob": -0.2, "top_logprobs": []any{
			map[string]any{"logprob": -0.2}}},
	})
	res, err := parseCompletionResponse(body)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(res.Tokens) != "[11 22]" || fmt.Sprint(res.CpIDs) != "[11 22]" {
		t.Fatalf("tokens/cp mismatch: %+v", res)
	}
	if res.Logprobs[0] != -0.1 || res.Margins[0] == nil || *res.Margins[0] != 1.0 || res.Margins[1] != nil {
		t.Fatalf("logprob/margin wrong: %+v", res)
	}
	if res.Timings["predicted_per_second"] != 50 || res.Timings["predicted_n"] != 2 {
		t.Fatalf("timings wrong: %+v", res.Timings)
	}

	// Shape 2: top_logprobs[0] chosen + probs[1] margin; tokens absent -> cp_ids.
	body2 := completionBody(nil, []any{
		map[string]any{"id": float64(7), "top_logprobs": []any{
			map[string]any{"logprob": -0.5}}, "probs": []any{
			map[string]any{"logprob": -0.5}, map[string]any{"logprob": -2.5}}},
	})
	res2, err := parseCompletionResponse(body2)
	if err != nil {
		t.Fatal(err)
	}
	if fmt.Sprint(res2.Tokens) != "[7]" || res2.Margins[0] == nil || *res2.Margins[0] != 2.0 {
		t.Fatalf("shape2 wrong: %+v", res2)
	}

	// Shape 3: probs[0] chosen (older builds), no margin source.
	body3 := completionBody(nil, []any{
		map[string]any{"id": float64(9), "probs": []any{map[string]any{"logprob": -0.3}}},
	})
	res3, err := parseCompletionResponse(body3)
	if err != nil || res3.Logprobs[0] != -0.3 || res3.Margins[0] != nil {
		t.Fatalf("shape3 wrong: %+v err=%v", res3, err)
	}

	// Errors: missing logprob everywhere, missing timings. Empty
	// tokens list falls back to cp_ids (live 7635c1fd MEASURED).
	bad := completionBody(nil, []any{map[string]any{"id": float64(1)}})
	if _, err := parseCompletionResponse(bad); err == nil {
		t.Fatal("missing logprob must error")
	}
	bad2 := completionBody(nil, []any{map[string]any{"id": float64(1), "logprob": -0.1}})
	delete(bad2, "timings")
	if _, err := parseCompletionResponse(bad2); err == nil {
		t.Fatal("missing timings must error")
	}
	emptyToks := completionBody([]any{}, []any{map[string]any{"id": float64(1), "logprob": -0.1}})
	resE, err := parseCompletionResponse(emptyToks)
	if err != nil || fmt.Sprint(resE.Tokens) != "[1]" || fmt.Sprint(resE.CpIDs) != "[1]" {
		t.Fatalf("empty tokens must fall back to cp_ids: %+v err=%v", resE, err)
	}
}

func TestHTTPCompletionPayloadAndParse(t *testing.T) {
	var got map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/completion" {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Error(err)
		}
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"tokens":[5,6],"completion_probabilities":[{"id":5,"logprob":-0.1},{"id":6,"probs":[{"logprob":-0.4}]}],"timings":{"prompt_per_second":1,"predicted_per_second":2,"prompt_ms":3,"predicted_ms":4}}`)
	}))
	defer srv.Close()
	res, err := httpCompletion(context.Background(), srv.URL, "hello", 2, 42, 5*time.Second, &http.Client{})
	if err != nil {
		t.Fatal(err)
	}
	if got["prompt"] != "hello" || got["n_predict"] != float64(2) || got["temperature"] != float64(0) ||
		got["top_k"] != float64(1) || got["seed"] != float64(42) || got["n_probs"] != float64(2) || got["cache_prompt"] != false {
		t.Fatalf("payload mismatch: %+v", got)
	}
	if fmt.Sprint(res.Tokens) != "[5 6]" || res.Logprobs[1] != -0.4 {
		t.Fatalf("parsed wrong: %+v", res)
	}
	// HTTP error surfaces status.
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "nope", http.StatusInternalServerError)
	}))
	defer srv2.Close()
	if _, err := httpCompletion(context.Background(), srv2.URL, "x", 1, 42, 5*time.Second, nil); err == nil || !strings.Contains(err.Error(), "HTTP 500") {
		t.Fatalf("expected HTTP 500 error, got %v", err)
	}
}

func TestReadCgroupFixture(t *testing.T) {
	dir := t.TempDir()
	os.WriteFile(filepath.Join(dir, "memory.current"), []byte("1073741824\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "memory.peak"), []byte("2147483648\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "memory.max"), []byte("max\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "memory.stat"), []byte("anon 1024\nfile 2048\njunk\n"), 0o644)
	os.WriteFile(filepath.Join(dir, "memory.events"), []byte("oom_kill 0\nmax 3\n"), 0o644)
	res := readCgroup(dir, filepath.Join(dir, "absent-self-cgroup"))
	if !res.Available || res.MemoryCurrent == nil || *res.MemoryCurrent != 1073741824 || res.MemoryMax != nil {
		t.Fatalf("cgroup scalars wrong: %+v", res)
	}
	if res.Anon == nil || *res.Anon != 1024 || res.File == nil || *res.File != 2048 {
		t.Fatalf("cgroup stat wrong: %+v", res)
	}
	if res.OOMKill == nil || *res.OOMKill != 0 || res.Events["max"] != 3 {
		t.Fatalf("cgroup events wrong: %+v", res)
	}
	// Subdir resolution via /proc/self/cgroup walk-up.
	root := t.TempDir()
	sub := filepath.Join(root, "a", "b")
	os.MkdirAll(sub, 0o755)
	os.WriteFile(filepath.Join(root, "memory.current"), []byte("5\n"), 0o644)
	selfFile := filepath.Join(t.TempDir(), "self-cgroup")
	os.WriteFile(selfFile, []byte("0::/a/b/c\n"), 0o644)
	if got := resolveCgroupDir(root, selfFile); got != root {
		t.Fatalf("walk-up resolve = %q, want %q", got, root)
	}
}

func TestProcIOAndGGUFFDsFixture(t *testing.T) {
	root := t.TempDir()
	pidDir := filepath.Join(root, "4242")
	os.MkdirAll(filepath.Join(pidDir, "fd"), 0o755)
	os.WriteFile(filepath.Join(pidDir, "io"), []byte("rchar: 12345\nwchar: 100\nsyscr: 9\nread_bytes: 4096\n"), 0o644)
	os.Symlink("/kaggle/input/model.gguf", filepath.Join(pidDir, "fd", "3"))
	os.Symlink("/dev/null", filepath.Join(pidDir, "fd", "4"))
	os.Symlink("/other/x.gguf", filepath.Join(pidDir, "fd", "5"))
	io := readProcIO(root, 4242)
	if io.Rchar != 12345 || io.ReadBytes != 4096 || io.Syscr != 9 {
		t.Fatalf("proc io wrong: %+v", io)
	}
	if got := ggufFdsOpen(root, 4242); got != 2 {
		t.Fatalf("gguf fds = %d, want 2", got)
	}
	if got := ggufFdsOpen(root, 9999); got != 0 {
		t.Fatalf("missing pid gguf fds = %d, want 0", got)
	}
}

func TestGPUMonitorFakeQuery(t *testing.T) {
	calls := 0
	mon := newGPUMonitor(func() map[int]gpuRow {
		calls++
		return map[int]gpuRow{0: {UsedMiB: float64(calls * 10), TotalMiB: 15360}, 1: {UsedMiB: 5, TotalMiB: 15360}}
	})
	mon.start()
	time.Sleep(180 * time.Millisecond)
	mon.stop()
	snap := mon.snapshot()
	if !snap.Available || snap.Samples < 2 || snap.PeakMiB["0"] < 20 || snap.PeakMiB["1"] != 5 {
		t.Fatalf("monitor snapshot wrong: %+v", snap)
	}
	if got := mon.teardownVRAMMiB(); len(got) != 2 {
		t.Fatalf("teardown vram = %v", got)
	}
}

func TestPsCleanCheckFake(t *testing.T) {
	out := "  100 llama-server /bin/llama-server --port 8080\n  101 bash -c x\n  102 python3 srv.py\n  103 otherproc something\n"
	pid := os.Getpid()
	out += fmt.Sprintf("  %d llama-server self should be skipped\n", pid)
	res := psCleanCheck("/x/llama-server", pid, func() (string, error) { return out, nil })
	if res.Available != true || res.Clean || len(res.Offenders) != 1 || res.Offenders[0].Pid != 100 {
		t.Fatalf("ps check wrong: %+v", res)
	}
	clean := psCleanCheck("", pid, func() (string, error) { return " 101 bash x\n", nil })
	if !clean.Clean {
		t.Fatalf("expected clean: %+v", clean)
	}
}

const fakeBackendPy = `
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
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
        body = b'{"tokens":[1,2],"completion_probabilities":[{"id":1,"logprob":-0.1,"top_logprobs":[{"logprob":-0.1},{"logprob":-1.1}]},{"id":2,"probs":[{"logprob":-0.2}]}],"timings":{"prompt_per_second":10,"predicted_per_second":20,"prompt_ms":1,"predicted_ms":2}}'
        self.send_response(200); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(body))); self.end_headers()
        self.wfile.write(body)
HTTPServer(("127.0.0.1", port), H).serve_forever()
`

func TestQualifyLifecycleFakeBackends(t *testing.T) {
	if _, err := exec.LookPath("python3"); err != nil {
		t.Skip("python3 required for fake backend")
	}
	helper := filepath.Join(t.TempDir(), "fake_backend.py")
	if err := os.WriteFile(helper, []byte(fakeBackendPy), 0o644); err != nil {
		t.Fatal(err)
	}
	starter := func(_, _ string, argv, env []string, logPath string) (backendProc, error) {
		f, err := os.Create(logPath)
		if err != nil {
			return nil, err
		}
		full := append([]string{helper}, argv...)
		cmd := exec.Command("python3", full...)
		cmd.Stdout = f
		cmd.Stderr = f
		cmd.Env = env
		if err := cmd.Start(); err != nil {
			return nil, err
		}
		return &osBackendProc{cmd: cmd}, nil
	}
	deps := defaultQualifyDeps()
	deps.startBackend = starter
	deps.gpuQueryFn = func() map[int]gpuRow {
		return map[int]gpuRow{0: {UsedMiB: 0, TotalMiB: 15360}, 1: {UsedMiB: 0, TotalMiB: 15360}}
	}
	deps.psRun = func() (string, error) { return " 101 bash x\n", nil }
	deps.cgroupRoot = t.TempDir()
	deps.procSelf = filepath.Join(t.TempDir(), "absent")
	cfg := qualifyConfig{
		Prompt: "hi", NPredict: 2, ObsDir: t.TempDir(), StartupTimeoutSec: 10, TimeoutSec: 10,
		Backends: []qualifyBackend{
			{Name: "a", Binary: "fake-a"},
			{Name: "b", Binary: "fake-b"},
		},
	}
	out, err := runQualifyVMWith(context.Background(), cfg, deps)
	if err != nil {
		t.Fatalf("lifecycle: %v", err)
	}
	if out.Mode != "lifecycle" || len(out.Results) != 3 {
		t.Fatalf("expected A/B/A 3 results, got mode=%q n=%d", out.Mode, len(out.Results))
	}
	names := []string{out.Results[0].Name, out.Results[1].Name, out.Results[2].Name}
	if fmt.Sprint(names) != "[a b a]" {
		t.Fatalf("sequence = %v", names)
	}
	for _, r := range out.Results {
		if fmt.Sprint(r.Tokens) != "[1 2]" || r.Pid == 0 || r.GgufFdsOpen != 0 {
			t.Fatalf("result wrong: %+v", r)
		}
	}
	if fmt.Sprint(out.TeardownVramMiB) != "[0 0]" {
		t.Fatalf("teardown vram = %v", out.TeardownVramMiB)
	}
	if out.Ps == nil || !out.Ps.Clean {
		t.Fatalf("ps not clean: %+v", out.Ps)
	}
}

func TestQualifySingleShotCLIAndDaemonGuards(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"completion_probabilities":[{"id":3,"logprob":-0.7}],"timings":{"prompt_per_second":1,"predicted_per_second":2,"prompt_ms":3,"predicted_ms":4}}`)
	}))
	defer srv.Close()
	cfgJSON := fmt.Sprintf(`{"prompt":"p","n_predict":1,"pid":%d}`, os.Getpid())
	var out, errb strings.Builder
	code := runQualifyVM([]string{"--base-url", srv.URL}, strings.NewReader(cfgJSON), &out, &errb)
	// NOTE: srv.URL is the httptest base; handler above ignores path.
	if code != 0 {
		t.Fatalf("single-shot CLI exit=%d stderr=%s", code, errb.String())
	}
	var res qualifyOutput
	if err := json.Unmarshal([]byte(out.String()), &res); err != nil {
		t.Fatalf("stdout JSON: %v", err)
	}
	if res.Mode != "single-shot" || fmt.Sprint(res.Tokens) != "[3]" || res.CpIDs[0] != 3 {
		t.Fatalf("single-shot result wrong: %+v", res)
	}
	// Daemon refuses CLI prompt flags (verify_e2e parity).
	d := &backendDaemon{name: "x", binary: "bin", launchArgs: []string{"-p", "hi"}, host: "127.0.0.1", obsDir: t.TempDir()}
	if err := d.start(); err == nil || !strings.Contains(err.Error(), "refusing to pass CLI -p") {
		t.Fatalf("forbidden flag guard: %v", err)
	}
	// Bad config JSON -> exit 2.
	out.Reset()
	if code := runQualifyVM(nil, strings.NewReader("{nope"), &out, &errb); code != 2 {
		t.Fatalf("bad config exit=%d want 2", code)
	}
}

func TestParseSMILine(t *testing.T) {
	cases := []struct {
		line string
		idx  int
		row  gpuRow
		ok   bool
	}{
		{"0, 1024, 15360", 0, gpuRow{1024, 15360}, true},
		{"  1 , 2048.5 , 15360.0 ", 1, gpuRow{2048.5, 15360}, true},
		{"0, 0, 15360, extra", 0, gpuRow{0, 15360}, true},
		{"", 0, gpuRow{}, false},
		{"0, 1024", 0, gpuRow{}, false},
		{"bad, 1024, 15360", 0, gpuRow{}, false},
		{"0, N/A, 15360", 0, gpuRow{}, false},
		{"0, 1024, [Not Supported]", 0, gpuRow{}, false},
	}
	for _, tc := range cases {
		idx, row, ok := parseSMILine(tc.line)
		if ok != tc.ok || idx != tc.idx || row != tc.row {
			t.Errorf("parseSMILine(%q) = (%d, %+v, %v), want (%d, %+v, %v)", tc.line, idx, row, ok, tc.idx, tc.row, tc.ok)
		}
	}
}

func TestGPUMonitorStreamMultiGPUPeakAndSweeps(t *testing.T) {
	pr, pw := io.Pipe()
	var interrupted atomic.Int32
	mon := &gpuMonitor{
		available: true,
		peakMiB:   map[int]float64{},
		streamStart: func() (*gpuStream, error) {
			return &gpuStream{stdout: pr, interrupt: func() error { interrupted.Add(1); return pw.Close() }}, nil
		},
	}
	mon.start()
	for _, l := range []string{
		"0, 100, 15360\n", "1, 200, 15360\n", "malformed partial line\n",
		"0, 500, 15360\n", "1, 150, 15360\n", "0, 300\n",
		"0, 250, 15360\n", "1, 600, 15360\n",
	} {
		if _, err := io.WriteString(pw, l); err != nil {
			t.Fatal(err)
		}
	}
	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline); time.Sleep(5 * time.Millisecond) {
		if mon.snapshot().Samples == 3 && mon.snapshot().PeakMiB["1"] == 600 {
			break
		}
	}
	mon.stop()
	mon.stop() // idempotent no-op
	if interrupted.Load() != 1 {
		t.Fatalf("interrupt calls = %d, want 1", interrupted.Load())
	}
	snap := mon.snapshot()
	if !snap.Available || snap.Samples != 3 || snap.PeakMiB["0"] != 500 || snap.PeakMiB["1"] != 600 {
		t.Fatalf("stream snapshot wrong: %+v", snap)
	}
}

func TestGPUMonitorStreamUnexpectedEOFAndStartError(t *testing.T) {
	// Unexpected EOF after 2 sweeps preserves peaks and does not hang stop().
	mon := &gpuMonitor{
		available: true,
		peakMiB:   map[int]float64{},
		streamStart: func() (*gpuStream, error) {
			data := "0, 111, 15360\n1, 222, 15360\n0, 333, 15360\n1, 111, 15360\n"
			return &gpuStream{stdout: io.NopCloser(strings.NewReader(data))}, nil
		},
	}
	mon.start()
	select {
	case <-mon.doneCh:
	case <-time.After(2 * time.Second):
		t.Fatal("reader did not finish on unexpected EOF")
	}
	mon.stop()
	mon.stop()
	if snap := mon.snapshot(); snap.Samples != 2 || snap.PeakMiB["0"] != 333 || snap.PeakMiB["1"] != 222 {
		t.Fatalf("unexpected EOF snapshot wrong: %+v", snap)
	}
	// Start error and unavailable/unstarted stop must be safe no-ops.
	monErr := &gpuMonitor{
		available: true, peakMiB: map[int]float64{},
		streamStart: func() (*gpuStream, error) { return nil, errors.New("boom") },
	}
	monErr.start()
	monErr.stop()
	monErr.stop()
	if monErr.snapshot().Samples != 0 {
		t.Fatalf("failed start samples = %d, want 0", monErr.snapshot().Samples)
	}
	unavail := &gpuMonitor{available: false, peakMiB: map[int]float64{}}
	unavail.start()
	unavail.stop()
}

func TestGPUMonitorStreamInterruptThenKillAndSingleProcess(t *testing.T) {
	// Interrupt timeout falls back to kill.
	pr, pw := io.Pipe()
	var interrupted, killed atomic.Int32
	monKill := &gpuMonitor{
		available: true, peakMiB: map[int]float64{}, stopTimeout: 40 * time.Millisecond,
		streamStart: func() (*gpuStream, error) {
			return &gpuStream{
				stdout:    pr,
				interrupt: func() error { interrupted.Add(1); return nil },
				kill:      func() error { killed.Add(1); return pw.Close() },
			}, nil
		},
	}
	monKill.start()
	monKill.stop()
	if interrupted.Load() != 1 || killed.Load() != 1 {
		t.Fatalf("expected interrupt=1 kill=1, got interrupt=%d kill=%d", interrupted.Load(), killed.Load())
	}

	// Regression: multi-tick run invokes streamStart once instead of per 50ms tick.
	var starts atomic.Int32
	stopEmit := make(chan struct{})
	pr2, pw2 := io.Pipe()
	mon := &gpuMonitor{
		available: true, peakMiB: map[int]float64{},
		streamStart: func() (*gpuStream, error) {
			starts.Add(1)
			go func() {
				defer pw2.Close()
				tick := time.NewTicker(25 * time.Millisecond)
				defer tick.Stop()
				for i := 1; ; i++ {
					select {
					case <-stopEmit:
						return
					case <-tick.C:
						_, _ = fmt.Fprintf(pw2, "0, %d, 15360\n1, %d, 15360\n", i*10, i*20)
					}
				}
			}()
			return &gpuStream{stdout: pr2, interrupt: func() error { close(stopEmit); return nil }}, nil
		},
	}
	mon.start()
	time.Sleep(220 * time.Millisecond)
	mon.stop()
	if starts.Load() != 1 {
		t.Fatalf("streamStart invocations = %d, want 1", starts.Load())
	}
	if snap := mon.snapshot(); snap.Samples < 3 {
		t.Fatalf("expected >= 3 streamed sweeps, got %+v", snap)
	}
}
