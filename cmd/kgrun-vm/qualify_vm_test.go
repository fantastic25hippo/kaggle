package main

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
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
	// Empty timings object, missing/empty completion_probabilities, empty probs item,
	// non-numeric logprob, and invalid tokens array must all fail loudly.
	for name, b := range map[string]map[string]any{
		"empty timings": {
			"timings":                  map[string]any{},
			"completion_probabilities": []any{map[string]any{"id": 1, "probs": []any{map[string]any{"logprob": 0.0}}}},
		},
		"missing cp": {
			"timings": map[string]any{"prompt_per_second": 1, "predicted_per_second": 1, "prompt_ms": 1, "predicted_ms": 1},
		},
		"empty cp": {
			"timings":                  map[string]any{"prompt_per_second": 1, "predicted_per_second": 1, "prompt_ms": 1, "predicted_ms": 1},
			"completion_probabilities": []any{},
		},
		"empty probs map": completionBody([]any{1}, []any{map[string]any{"id": 1, "probs": []any{map[string]any{}}}}),
		"string logprob":  completionBody([]any{1}, []any{map[string]any{"id": 1, "logprob": "nan"}}),
		"invalid tokens":  completionBody([]any{"x", 6}, []any{map[string]any{"id": 5, "logprob": -0.1}}),
	} {
		if _, err := parseCompletionResponse(b); err == nil {
			t.Fatalf("%s must error", name)
		}
	}
	// Direct top-level logprob with no top_logprobs/probs lists.
	direct := completionBody([]any{11751}, []any{map[string]any{"id": 11751, "logprob": -0.5}})
	if resD, err := parseCompletionResponse(direct); err != nil || resD.Logprobs[0] != -0.5 {
		t.Fatalf("direct logprob wrong: %+v err=%v", resD, err)
	}
	// Non-finite or non-numeric logprob falls through to the next candidate shape.
	fallthroughBody := completionBody([]any{1, 2}, []any{
		map[string]any{
			"id":           1,
			"logprob":      math.NaN(),
			"top_logprobs": []any{map[string]any{"logprob": math.Inf(1)}},
			"probs":        []any{map[string]any{"logprob": -0.75}},
		},
		map[string]any{
			"id":           2,
			"logprob":      "bad",
			"top_logprobs": []any{map[string]any{"logprob": -0.25}},
		},
	})
	if resF, err := parseCompletionResponse(fallthroughBody); err != nil || resF.Logprobs[0] != -0.75 || resF.Logprobs[1] != -0.25 {
		t.Fatalf("fallthrough logprob wrong: %+v err=%v", resF, err)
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
	// Non-zero oom_kill and unavailable cgroup dir.
	oomDir := t.TempDir()
	os.WriteFile(filepath.Join(oomDir, "memory.events"), []byte("oom_kill 1\n"), 0o644)
	oomRes := readCgroup(oomDir, filepath.Join(oomDir, "absent"))
	if !oomRes.Available || oomRes.OOMKill == nil || *oomRes.OOMKill != 1 {
		t.Fatalf("oom_kill=1 wrong: %+v", oomRes)
	}
	emptyRes := readCgroup(t.TempDir(), filepath.Join(dir, "absent"))
	if emptyRes.Available || emptyRes.OOMKill != nil {
		t.Fatalf("empty cgroup must be unavailable: %+v", emptyRes)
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
	if r := vmReadRchar(root, 4242); r == nil || *r != 12345 {
		t.Fatalf("vmReadRchar=%v want 12345", r)
	}
	// Missing or non-numeric rchar returns nil from vmReadRchar and 0 from readProcIO.
	for pid, content := range map[int]string{5001: "wchar: 1\n", 5002: "rchar: nope\n"} {
		d := filepath.Join(root, fmt.Sprint(pid))
		os.MkdirAll(filepath.Join(d, "fd"), 0o755)
		os.WriteFile(filepath.Join(d, "io"), []byte(content), 0o644)
		if r := vmReadRchar(root, pid); r != nil {
			t.Fatalf("pid %d vmReadRchar=%v want nil", pid, *r)
		}
		if readProcIO(root, pid).Rchar != 0 {
			t.Fatalf("pid %d readProcIO.Rchar != 0", pid)
		}
	}
	if got, err := ggufFdsOpen(root, 4242); err != nil || got != 2 {
		t.Fatalf("gguf fds = (%d, %v), want (2, nil)", got, err)
	}
	if got, err := ggufFdsOpen(root, 5001); err != nil || got != 0 {
		t.Fatalf("empty fd dir gguf fds = (%d, %v), want (0, nil)", got, err)
	}
	if _, err := ggufFdsOpen(root, 9999); err == nil {
		t.Fatalf("missing pid ggufFdsOpen must return error")
	}
	if _, err := ggufFdsOpen(root, 0); err == nil {
		t.Fatalf("non-positive pid ggufFdsOpen must return error")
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

type slowExitProc struct {
	killCh chan struct{}
	exited atomic.Bool
}

func (p *slowExitProc) Pid() int         { return 12345 }
func (p *slowExitProc) Terminate() error { return p.Kill() }
func (p *slowExitProc) Kill() error {
	select {
	case p.killCh <- struct{}{}:
	default:
	}
	return nil
}
func (p *slowExitProc) Wait() (int, error) {
	<-p.killCh
	time.Sleep(60 * time.Millisecond)
	p.exited.Store(true)
	return 137, nil
}

func TestDaemonTeardownSetpgidFDCloseAndSyncWait(t *testing.T) {
	// 1. defaultBackendStarter sets Setpgid, closes parent log FD, and kills grandchild process group.
	dir := t.TempDir()
	logPath := filepath.Join(dir, "server.log")
	grandPidFile := filepath.Join(dir, "grand.pid")
	proc, err := defaultBackendStarter("test", "sh", []string{"-c", "sleep 30 & echo $! > " + grandPidFile + "; wait"}, os.Environ(), logPath)
	if err != nil {
		t.Fatalf("defaultBackendStarter: %v", err)
	}
	osProc := proc.(*osBackendProc)
	if osProc.cmd.SysProcAttr == nil || !osProc.cmd.SysProcAttr.Setpgid {
		t.Fatalf("expected Setpgid=true on defaultBackendStarter")
	}
	// Verify parent does not keep logPath open.
	if fds, rerr := os.ReadDir("/proc/self/fd"); rerr == nil {
		for _, fd := range fds {
			if target, lerr := os.Readlink(filepath.Join("/proc/self/fd", fd.Name())); lerr == nil && target == logPath {
				t.Fatalf("parent leaked log FD %s -> %s", fd.Name(), target)
			}
		}
	}
	// Wait briefly for grandchild PID to be written.
	var grandPid int
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		if raw, rerr := os.ReadFile(grandPidFile); rerr == nil {
			if n, perr := strconv.Atoi(strings.TrimSpace(string(raw))); perr == nil && n > 0 {
				grandPid = n
				break
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	if grandPid <= 0 {
		_ = proc.Kill()
		_, _ = proc.Wait()
		t.Fatalf("grandchild pid was not recorded")
	}
	if err := proc.Kill(); err != nil {
		t.Fatalf("proc.Kill: %v", err)
	}
	_, _ = proc.Wait()
	// Grandchild in the same process group must be terminated too.
	grandDead := false
	for i := 0; i < 50; i++ {
		if err := syscall.Kill(grandPid, 0); err == syscall.ESRCH {
			grandDead = true
			break
		}
		time.Sleep(20 * time.Millisecond)
	}
	if !grandDead {
		_ = syscall.Kill(grandPid, syscall.SIGKILL)
		t.Fatalf("grandchild pid %d survived process-group kill", grandPid)
	}

	// 2. terminateNow() waits synchronously on waitCh before returning.
	sp := &slowExitProc{killCh: make(chan struct{}, 1)}
	d := &backendDaemon{proc: sp, waitCh: make(chan int, 1)}
	go func() {
		code, _ := sp.Wait()
		d.waitCh <- code
	}()
	d.terminateNow()
	if !sp.exited.Load() {
		t.Fatalf("terminateNow returned before child process exited")
	}
	if !d.done {
		t.Fatalf("terminateNow did not mark daemon done")
	}
}
