package tests

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testJWE = "sent1.sent2.sent3.sent4.sent5"

func buildKgrun(t *testing.T) string {
	t.Helper()
	return sharedKgrunBin(t)
}

func baseEnvWithoutURL() []string {
	var env []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, secreturl.EnvVar+"=") ||
			strings.HasPrefix(kv, "KGRUN_URL_FILE=") ||
			strings.HasPrefix(kv, "XDG_RUNTIME_DIR=") ||
			strings.HasPrefix(kv, "DBUS_SESSION_BUS_ADDRESS=") ||
			strings.HasPrefix(kv, "KGRUN_NO_SYSTEMD=") ||
			strings.HasPrefix(kv, "XDG_STATE_HOME=") ||
			strings.HasPrefix(kv, "KGRUN_RUNS_DIR=") {
			continue
		}
		env = append(env, kv)
	}
	env = append(env, "KGRUN_NO_SYSTEMD=1")
	if stateHome := os.Getenv("XDG_STATE_HOME"); stateHome != "" {
		env = append(env, "XDG_STATE_HOME="+stateHome)
	}
	if runsDir := os.Getenv("KGRUN_RUNS_DIR"); runsDir != "" {
		env = append(env, "KGRUN_RUNS_DIR="+runsDir)
	}
	return env
}

func TestBaseEnvWithoutURLIsolatesURLEnv(t *testing.T) {
	t.Parallel()
	noSystemd := false
	for _, kv := range baseEnvWithoutURL() {
		for _, prefix := range []string{secreturl.EnvVar + "=", "KGRUN_URL_FILE=", "XDG_RUNTIME_DIR=", "DBUS_SESSION_BUS_ADDRESS="} {
			if strings.HasPrefix(kv, prefix) {
				t.Fatalf("baseEnvWithoutURL leaked %q", prefix)
			}
		}
		if kv == "KGRUN_NO_SYSTEMD=1" {
			noSystemd = true
		}
	}
	if !noSystemd {
		t.Fatalf("baseEnvWithoutURL must set KGRUN_NO_SYSTEMD=1")
	}
}

func runKgrun(t *testing.T, bin string, env []string, stdin string, args ...string) (string, string, int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Env = env
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	code := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			code = ee.ExitCode()
		} else {
			t.Fatalf("run kgrun %v failed: %v", args, err)
		}
	}
	return stdout.String(), stderr.String(), code
}

func assertNoSecretLeak(t *testing.T, rawURL, stdout, stderr string) {
	t.Helper()
	for _, leak := range []string{testJWE, rawURL} {
		if leak != "" && (strings.Contains(stdout, leak) || strings.Contains(stderr, leak)) {
			t.Fatalf("secret leaked in output (stdout=%q stderr=%q)", stdout, stderr)
		}
	}
}

var utcTimeRe = regexp.MustCompile(`(?:^| )time=\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z(?: |$)`)

func assertUTCTimestamp(t *testing.T, label, line string) {
	t.Helper()
	if !utcTimeRe.MatchString(line) {
		t.Fatalf("%s missing UTC RFC3339 timestamp: %q", label, line)
	}
}

func serveAddrFromStartupLine(t *testing.T, line string) string {
	t.Helper()
	assertUTCTimestamp(t, "serve startup", line)
	for _, want := range []string{"level=INFO", "event=serve_listen", "kgrun listening on 127.0.0.1:"} {
		if !strings.Contains(line, want) {
			t.Fatalf("startup line missing %q: %q", want, line)
		}
	}
	var addr string
	for _, f := range strings.Fields(line) {
		if v, ok := strings.CutPrefix(f, "listen="); ok {
			addr = v
		}
	}
	if addr == "" || !strings.Contains(line, "kgrun listening on "+addr) {
		t.Fatalf("startup line missing address/listen field: %q", line)
	}
	return addr
}

func findLogLine(t *testing.T, text, event string) string {
	t.Helper()
	for _, l := range strings.Split(text, "\n") {
		if strings.Contains(l, "event="+event) {
			return l
		}
	}
	t.Fatalf("missing log event %s in:\n%s", event, text)
	return ""
}

func isProcessAlive(pid int) bool {
	if syscall.Kill(pid, 0) != nil {
		return false
	}
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	return err != nil || !strings.Contains(string(b), "State:\tZ")
}

func newMockCLIServer(t *testing.T, handler http.HandlerFunc) (*httptest.Server, string) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return srv, srv.URL + "/k/123/" + testJWE + "/proxy"
}

func TestProbeRunHealthyAndUnreachable(t *testing.T) {
	t.Parallel()
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			http.Error(w, "missing UA", http.StatusForbidden)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/api/kernels") || strings.HasSuffix(r.URL.Path, "/proxy/8080/health") {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
			return
		}
		http.NotFound(w, r)
	})
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	rep := probe.Run(context.Background(), sec, nil)
	if !rep.OK || !rep.Kernels.OK || !rep.Health.OK {
		t.Fatalf("expected healthy report, got %+v", rep)
	}

	dead, deadURL := newMockCLIServer(t, func(http.ResponseWriter, *http.Request) {})
	dead.Close()
	deadSec, err := secreturl.Parse(deadURL)
	if err != nil {
		t.Fatalf("parse dead: %v", err)
	}
	bad := probe.Run(context.Background(), deadSec, nil)
	if bad.OK || bad.Class != probe.ClassTransport || bad.Kernels.Class != probe.ClassTransport || bad.Health.Class != probe.ClassTransport || bad.Kernels.SessionExpired || bad.Health.SessionExpired {
		t.Fatalf("expected transport error report on unreachable server, got %+v", bad)
	}
	if strings.Contains(bad.Kernels.Error, testJWE) || strings.Contains(bad.Health.Error, testJWE) ||
		strings.Contains(bad.Kernels.Error, deadURL) || strings.Contains(bad.Health.Error, deadURL) {
		t.Fatalf("secret leaked in probe errors: %+v", bad)
	}
}

func TestCLIProbeEnvAndStdin(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			http.Error(w, "missing UA", http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	})

	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
	stdout, stderr, code := runKgrun(t, bin, env, "", "probe")
	if code != 0 {
		t.Fatalf("probe via env exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var rep probe.Report
	if err := json.Unmarshal([]byte(stdout), &rep); err != nil {
		t.Fatalf("invalid json %q: %v", stdout, err)
	}
	if !rep.OK || !rep.Kernels.OK || !rep.Health.OK {
		t.Fatalf("unexpected report: %+v", rep)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)

	stdout, stderr, code = runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n", "probe")
	if code != 0 {
		t.Fatalf("probe via stdin exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	rep = probe.Report{}
	if err := json.Unmarshal([]byte(stdout), &rep); err != nil {
		t.Fatalf("invalid json %q: %v", stdout, err)
	}
	if !rep.OK {
		t.Fatalf("unexpected stdin report: %+v", rep)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
}

func TestCLIProbeExpiredCases(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	cases := []struct {
		name    string
		handler http.HandlerFunc
		close   bool
	}{
		{"404", func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusNotFound) }, false},
		{"302", func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, "https://example.invalid/k/9/"+testJWE+"/login", http.StatusFound)
		}, false},
		{"html", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("<html>login</html>"))
		}, false},
		{"unreachable", func(http.ResponseWriter, *http.Request) {}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv, rawURL := newMockCLIServer(t, tc.handler)
			if tc.close {
				srv.Close()
			}
			env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
			stdout, stderr, code := runKgrun(t, bin, env, "", "probe")
			if code != 1 {
				t.Fatalf("expected exit 1, got %d stdout=%q stderr=%q", code, stdout, stderr)
			}
			var rep probe.Report
			if err := json.Unmarshal([]byte(stdout), &rep); err != nil {
				t.Fatalf("invalid json %q: %v", stdout, err)
			}
			if tc.close {
				if rep.OK || rep.Class != probe.ClassTransport || rep.Kernels.SessionExpired || rep.Health.SessionExpired {
					t.Fatalf("expected class=transport session_expired=false, got %+v", rep)
				}
			} else if rep.OK || !rep.Kernels.SessionExpired || !rep.Health.SessionExpired {
				t.Fatalf("expected session_expired=true, got %+v", rep)
			}
			assertNoSecretLeak(t, rawURL, stdout, stderr)
		})
	}
}

func TestCLIArgAndListenValidation(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	rawURL := "http://127.0.0.1:1/k/123/" + testJWE + "/proxy"
	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)

	badArgs := [][]string{
		{},
		{"unknown"},
		{"probe", "extra"},
		{"serve", "extra"},
		{"save-url", "extra"},
		{"save-url", "--bad"},
		{"probe", rawURL},
		{"probe", "--url", rawURL},
		{"probe", testJWE},
		{"serve", "--listen", "0.0.0.0:18080"},
		{"serve", "--listen", ":18080"},
	}
	for _, args := range badArgs {
		stdout, stderr, code := runKgrun(t, bin, env, "", args...)
		if code == 0 {
			t.Fatalf("expected non-zero exit for args=%v, got 0 (stdout=%q stderr=%q)", args, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
	}
}

func TestCLIServeStartAndGracefulShutdown(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	for _, sig := range []os.Signal{syscall.SIGTERM, syscall.SIGINT} {
		t.Run(sig.String(), func(t *testing.T) {
			t.Parallel()
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			cmd := exec.CommandContext(ctx, bin, "serve", "--listen", "127.0.0.1:0")
			cmd.Env = append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
			var stdout bytes.Buffer
			cmd.Stdout = &stdout
			stderrPipe, err := cmd.StderrPipe()
			if err != nil {
				t.Fatalf("stderr pipe: %v", err)
			}
			if err := cmd.Start(); err != nil {
				t.Fatalf("start: %v", err)
			}
			lineCh := make(chan string, 1)
			var stderrBuf bytes.Buffer
			go func() {
				sc := bufio.NewScanner(stderrPipe)
				first := true
				for sc.Scan() {
					line := sc.Text()
					stderrBuf.WriteString(line + "\n")
					if first {
						first = false
						lineCh <- line
					}
				}
				if first {
					lineCh <- ""
				}
			}()
			select {
			case line := <-lineCh:
				_ = serveAddrFromStartupLine(t, line)
			case <-time.After(3 * time.Second):
				_ = cmd.Process.Kill()
				t.Fatal("timed out waiting for startup line")
			}
			if err := cmd.Process.Signal(sig); err != nil {
				t.Fatalf("signal %v: %v", sig, err)
			}
			if err := cmd.Wait(); err != nil {
				t.Fatalf("expected clean exit 0 on %v, got %v (stderr=%q)", sig, err, stderrBuf.String())
			}
			assertNoSecretLeak(t, rawURL, stdout.String(), stderrBuf.String())
		})
	}
}

func TestCLIServeEndToEndPathBSSE(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	var gotStream any
	var gotHasStreamOpts bool
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			http.Error(w, "missing UA", http.StatusForbidden)
			return
		}
		if r.Method != http.MethodPost || !strings.HasSuffix(r.URL.Path, "/proxy/8080/v1/chat/completions") {
			http.NotFound(w, r)
			return
		}
		var reqBody map[string]any
		if err := json.NewDecoder(r.Body).Decode(&reqBody); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		gotStream = reqBody["stream"]
		_, gotHasStreamOpts = reqBody["stream_options"]
		time.Sleep(60 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-e2e","created":1,"model":"m","system_fingerprint":"fp","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","reasoning_content":"think","content":"hi","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]}}],"usage":{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}`))
	})

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "serve", "--listen", "127.0.0.1:0", "--keepalive-comment-interval", "20ms")
	cmd.Env = append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
	var stdout bytes.Buffer
	cmd.Stdout = &stdout
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		t.Fatalf("stderr pipe: %v", err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start: %v", err)
	}
	lineCh := make(chan string, 1)
	var stderrBuf bytes.Buffer
	go func() {
		sc := bufio.NewScanner(stderrPipe)
		first := true
		for sc.Scan() {
			line := sc.Text()
			stderrBuf.WriteString(line + "\n")
			if first {
				first = false
				lineCh <- line
			}
		}
		if first {
			lineCh <- ""
		}
	}()
	var addr string
	select {
	case line := <-lineCh:
		addr = serveAddrFromStartupLine(t, line)
	case <-time.After(3 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("timed out waiting for startup line")
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+addr+"/v1/chat/completions",
		strings.NewReader(`{"model":"m","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"go"}]}`))
	if err != nil {
		_ = cmd.Process.Kill()
		t.Fatalf("new req: %v", err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		_ = cmd.Process.Kill()
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK || !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		_ = cmd.Process.Kill()
		t.Fatalf("unexpected response status=%d ct=%q", resp.StatusCode, resp.Header.Get("Content-Type"))
	}
	var rawSSE bytes.Buffer
	_, _ = rawSSE.ReadFrom(resp.Body)
	body := rawSSE.String()

	if err := cmd.Process.Signal(syscall.SIGTERM); err != nil {
		t.Fatalf("sigterm: %v", err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatalf("expected exit 0 on SIGTERM, got %v stderr=%q", err, stderrBuf.String())
	}

	if gotStream != false || gotHasStreamOpts {
		t.Fatalf("upstream request not rewritten: stream=%v has_stream_options=%v", gotStream, gotHasStreamOpts)
	}
	for _, want := range []string{": keep-alive", `"reasoning_content":"think"`, `"content":"hi"`, `"index":0`, `"finish_reason":"tool_calls"`, `"usage":`, "data: [DONE]"} {
		if !strings.Contains(body, want) {
			t.Fatalf("SSE output missing %q: %s", want, body)
		}
	}
	assertNoSecretLeak(t, rawURL, stdout.String()+body, stderrBuf.String())
}

func killPidfileOnCleanup(t *testing.T, pidfile string) {
	t.Helper()
	t.Cleanup(func() {
		b, err := os.ReadFile(pidfile)
		if err != nil {
			return
		}
		var pid int
		if err := json.Unmarshal(bytes.TrimSpace(b), &pid); err != nil || pid <= 0 {
			return
		}
		if p, err := os.FindProcess(pid); err == nil {
			_ = p.Signal(syscall.SIGTERM)
			deadline := time.Now().Add(150 * time.Millisecond)
			for time.Now().Before(deadline) && isProcessAlive(pid) {
				time.Sleep(5 * time.Millisecond)
			}
			if isProcessAlive(pid) {
				_ = p.Kill()
			}
		}
	})
}

var (
	loopbackAddrMu sync.Mutex
	loopbackAddrs  = map[string]bool{}
)

func freeLoopbackAddr(t *testing.T) string {
	t.Helper()
	loopbackAddrMu.Lock()
	defer loopbackAddrMu.Unlock()
	for i := 0; i < 64; i++ {
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("allocate loopback addr: %v", err)
		}
		addr := ln.Addr().String()
		_ = ln.Close()
		if !loopbackAddrs[addr] {
			loopbackAddrs[addr] = true
			return addr
		}
	}
	t.Fatalf("could not allocate unique loopback addr")
	return ""
}

func readPidfile(t *testing.T, pidfile string) int {
	t.Helper()
	b, err := os.ReadFile(pidfile)
	if err != nil {
		t.Fatalf("read pidfile: %v", err)
	}
	var pid int
	if err := json.Unmarshal(bytes.TrimSpace(b), &pid); err != nil || pid <= 0 {
		t.Fatalf("invalid pidfile %q: %v", string(b), err)
	}
	return pid
}

func assertNoFileLeak(t *testing.T, rawURL string, paths ...string) {
	t.Helper()
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			continue
		}
		assertNoSecretLeak(t, rawURL, string(b), "")
	}
}

func TestCLIServeSingleLineOpenPipe(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "serve", "--listen", "127.0.0.1:0")
	cmd.Env = baseEnvWithoutURL()
	stdinPipe, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer stdinPipe.Close()
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	lineCh := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(stderrPipe)
		if sc.Scan() {
			lineCh <- sc.Text()
			return
		}
		lineCh <- ""
	}()
	// Write single line and intentionally keep stdinPipe OPEN (no EOF).
	if _, err := stdinPipe.Write([]byte(rawURL + "\n")); err != nil {
		_ = cmd.Process.Kill()
		t.Fatal(err)
	}
	var addr string
	select {
	case line := <-lineCh:
		addr = serveAddrFromStartupLine(t, line)
	case <-time.After(2 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("kgrun serve blocked waiting for EOF on stdin")
	}
	resp, err := http.Get("http://" + addr + "/health")
	if err != nil {
		_ = cmd.Process.Kill()
		t.Fatalf("health GET failed: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_ = cmd.Process.Kill()
		t.Fatalf("expected 200 /health, got %d", resp.StatusCode)
	}
	_ = cmd.Process.Signal(syscall.SIGTERM)
	if err := cmd.Wait(); err != nil {
		t.Fatalf("clean shutdown failed: %v", err)
	}
}

func TestCLIUpStdinSkipAndFullBootstrap(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	cfgDir, _ := writePR3TestConfigs(t)
	b64Buf := map[string]string{}
	stagedFiles := map[string][]byte{}
	var smu sync.Mutex
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if out, ec, _, handled := handleFakeStageScript(script, b64Buf, stagedFiles, &smu); handled {
			return out + marker + strconv.Itoa(ec) + "\n", "", 0
		}
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return marker + "1\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			return `{"state":"READY","plan_sha256":"staged-alpha","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-alpha","stderr_sink":"file","pid":1234,"pgid":1234}` + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	rawURL := srv.secretURL

	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)

	// 1) Full bootstrap via stdin pipe using v1 RunPlan + embedded supervisor
	stdout, stderr, code := runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n",
		"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "15s")
	if code != 0 {
		t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var out struct {
		Ready        bool   `json:"ready"`
		Listen       string `json:"listen"`
		Bootstrapped bool   `json:"bootstrapped"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("invalid JSON %q: %v", stdout, err)
	}
	if !out.Ready || out.Listen != addr || !out.Bootstrapped {
		t.Fatalf("unexpected up JSON: %+v", out)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
	firstPID := readPidfile(t, pidfile)

	// Proxy serves /health and /v1/chat/completions
	resp, err := http.Get("http://" + addr + "/health")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("proxy /health failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// 2) Second kgrun up with --skip-bootstrap replaces old kgrun PID
	stdout, stderr, code = runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n",
		"up", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("second kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	out = struct {
		Ready        bool   `json:"ready"`
		Listen       string `json:"listen"`
		Bootstrapped bool   `json:"bootstrapped"`
	}{}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil || !out.Ready || out.Bootstrapped {
		t.Fatalf("unexpected second up JSON %q err=%v", stdout, err)
	}
	secondPID := readPidfile(t, pidfile)
	if secondPID == firstPID {
		t.Fatalf("expected new PID to replace old PID %d", firstPID)
	}
	// Old PID should be dead
	if isProcessAlive(firstPID) {
		t.Fatalf("expected old kgrun PID %d to be stopped", firstPID)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
}

func TestCLIUpReconfigureModelAndCtx(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	cfgDir, _ := writePR3TestConfigs(t)
	b64Buf := map[string]string{}
	stagedFiles := map[string][]byte{}
	var smu sync.Mutex
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if out, ec, _, handled := handleFakeStageScript(script, b64Buf, stagedFiles, &smu); handled {
			return out + marker + strconv.Itoa(ec) + "\n", "", 0
		}
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return marker + "1\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			return `{"state":"READY","plan_sha256":"staged-rec","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-alpha","stderr_sink":"file","pid":2222,"pgid":2222}` + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	rawURL := srv.secretURL

	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)

	stdout, stderr, code := runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n",
		"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--ctx", "65536", "--kv-type", "f16",
		"--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "15s")
	if code != 0 {
		t.Fatalf("kgrun up --model/--ctx/--kv-type failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var out struct {
		Ready        bool   `json:"ready"`
		Listen       string `json:"listen"`
		Bootstrapped bool   `json:"bootstrapped"`
		PlanSHA256   string `json:"plan_sha256"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("invalid JSON %q: %v", stdout, err)
	}
	if !out.Ready || out.Listen != addr || !out.Bootstrapped || out.PlanSHA256 == "" {
		t.Fatalf("unexpected up JSON: %+v", out)
	}
	smu.Lock()
	planJSON := string(stagedFiles["/tmp/kgrun/plan.json"])
	smu.Unlock()
	if !strings.Contains(planJSON, `"65536"`) && !strings.Contains(planJSON, `65536`) {
		t.Fatalf("expected ctx 65536 in staged plan.json, got %q", planJSON)
	}
	if strings.Contains(planJSON, testJWE) || strings.Contains(planJSON, rawURL) {
		t.Fatalf("secret leaked into staged plan.json")
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
}

func TestCLIUpRejectsBadReconfigureFlags(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	rawURL := "http://127.0.0.1:1/k/123/" + testJWE + "/proxy"
	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
	badArgs := [][]string{
		{"up", "--kv-type", "q8_0"},
		{"up", "--ctx", "100"},
		{"up", "--ctx", "-1"},
		{"up", "--model", "bad model"},
		{"up", "--model", "../evil"},
		{"up", "--skip-bootstrap", "--ctx", "65536"},
		{"up", "--skip-bootstrap", "--reconfigure"},
	}
	for _, args := range badArgs {
		stdout, stderr, code := runKgrun(t, bin, env, "", args...)
		if code != 2 {
			t.Fatalf("args=%v: expected exit 2, got %d (stdout=%q stderr=%q)", args, code, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
	}
}

func TestCLIUpClipboardClearedAndForeignPIDPreserved(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	tmp := t.TempDir()
	clipState := filepath.Join(tmp, "clip.txt")
	if err := os.WriteFile(clipState, []byte(rawURL), 0600); err != nil {
		t.Fatal(err)
	}
	mockBin := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(mockBin, 0755); err != nil {
		t.Fatal(err)
	}
	xclipScript := "#!/bin/sh\nif [ \"$1\" = \"-o\" ]; then\n  cat \"" + clipState + "\"\nelse\n  cat > \"" + clipState + "\"\nfi\n"
	if err := os.WriteFile(filepath.Join(mockBin, "xclip"), []byte(xclipScript), 0755); err != nil {
		t.Fatal(err)
	}

	// Start a foreign non-kgrun process (sleep) and put its PID in pidfile.
	sleeper := exec.Command("sleep", "30")
	if err := sleeper.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sleeper.Process.Kill(); _ = sleeper.Wait() }()

	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	if err := os.WriteFile(pidfile, []byte(strings.TrimSpace(string(mustJSON(sleeper.Process.Pid)))+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)

	var env []string
	for _, kv := range baseEnvWithoutURL() {
		if strings.HasPrefix(kv, "PATH=") {
			env = append(env, "PATH="+mockBin+":"+strings.TrimPrefix(kv, "PATH="))
		} else if !strings.HasPrefix(kv, "WAYLAND_DISPLAY=") {
			env = append(env, kv)
		}
	}
	stdout, stderr, code := runKgrun(t, bin, env, "",
		"up", "--from-clipboard", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("kgrun up --from-clipboard failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	// Clipboard MUST be cleared immediately.
	afterClip, err := os.ReadFile(clipState)
	if err != nil {
		t.Fatal(err)
	}
	if len(strings.TrimSpace(string(afterClip))) != 0 {
		t.Fatalf("expected clipboard cleared, got non-empty (%d bytes)", len(afterClip))
	}
	// Foreign sleep process MUST still be alive.
	if err := sleeper.Process.Signal(syscall.Signal(0)); err != nil {
		t.Fatalf("foreign non-kgrun PID %d was killed: %v", sleeper.Process.Pid, err)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
}

func writeSystemdMock(t *testing.T, dir, script string) string {
	t.Helper()
	binDir := filepath.Join(dir, "mockbin")
	if err := os.MkdirAll(binDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "systemd-run"), []byte(script), 0755); err != nil {
		t.Fatal(err)
	}
	return binDir
}

func envForMockSystemd(t *testing.T, mockBin string, extra ...string) []string {
	t.Helper()
	var env []string
	for _, kv := range baseEnvWithoutURL() {
		switch {
		case strings.HasPrefix(kv, "PATH="):
			env = append(env, "PATH="+mockBin+":"+strings.TrimPrefix(kv, "PATH="))
		case strings.HasPrefix(kv, "KGRUN_NO_SYSTEMD="),
			strings.HasPrefix(kv, "DBUS_SESSION_BUS_ADDRESS="),
			strings.HasPrefix(kv, "XDG_RUNTIME_DIR="):
		default:
			env = append(env, kv)
		}
	}
	return append(env, extra...)
}

func TestCLIUpSystemdScopeEscapeAndFallback(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})

	t.Run("systemd_run_scope_with_stdin_secret", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		argsFile := filepath.Join(tmp, "sd-args")
		envFile := filepath.Join(tmp, "sd-env")
		mockBin := writeSystemdMock(t, tmp, fmt.Sprintf(`#!/bin/sh
printf '%%s\n' "$@" > %q
env > %q
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done
[ "$1" = "--" ] || exit 97
shift
exec "$@"
`, argsFile, envFile))
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		env := envForMockSystemd(t, mockBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus")
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)

		argsRaw, err := os.ReadFile(argsFile)
		if err != nil {
			t.Fatalf("mock systemd-run was not invoked: %v", err)
		}
		assertNoSecretLeak(t, rawURL, string(argsRaw), "")
		args := strings.Split(strings.TrimRight(string(argsRaw), "\n"), "\n")
		if len(args) != 9 || args[0] != "--user" || args[1] != "--scope" ||
			!strings.HasPrefix(args[2], "--unit=kgrun-serve-") || args[3] != "--collect" || args[4] != "--" ||
			!strings.HasSuffix(args[5], "kgrun") || args[6] != "serve" || args[7] != "--listen" || args[8] != addr {
			t.Fatalf("unexpected systemd-run argv: %q", args)
		}
		if strings.TrimPrefix(args[2], "--unit=kgrun-serve-") == "" {
			t.Fatalf("missing unit pid suffix in %q", args[2])
		}

		envRaw, err := os.ReadFile(envFile)
		if err != nil {
			t.Fatalf("read mock env: %v", err)
		}
		assertNoSecretLeak(t, rawURL, string(envRaw), "")
		if strings.Contains(string(envRaw), secreturl.EnvVar+"=") {
			t.Fatalf("kgrun serve environment must not contain %s", secreturl.EnvVar)
		}

		pid := readPidfile(t, pidfile)
		p, err := os.FindProcess(pid)
		if err != nil {
			t.Fatal(err)
		}
		if err := p.Signal(syscall.Signal(0)); err != nil {
			t.Fatalf("pidfile process %d is not alive: %v", pid, err)
		}
		cmdline, _ := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
		if !strings.Contains(string(cmdline), "serve") || !strings.Contains(string(cmdline), addr) {
			t.Fatalf("pidfile process %d is not kgrun serve: %q", pid, string(cmdline))
		}
		assertNoSecretLeak(t, rawURL, string(cmdline), "")
		_ = p.Signal(syscall.SIGTERM)
	})

	t.Run("no_systemd_env_falls_back_to_setsid", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		argsFile := filepath.Join(tmp, "sd-args")
		mockBin := writeSystemdMock(t, tmp, fmt.Sprintf("#!/bin/sh\nprintf '%%s\\n' \"$@\" > %q\nexit 0\n", argsFile))
		env := envForMockSystemd(t, mockBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus", "KGRUN_NO_SYSTEMD=1")
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		if _, err := os.Stat(argsFile); !os.IsNotExist(err) {
			t.Fatalf("systemd-run must not be called when KGRUN_NO_SYSTEMD=1")
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)
		pid := readPidfile(t, pidfile)
		if p, err := os.FindProcess(pid); err == nil {
			if err := p.Signal(syscall.Signal(0)); err != nil {
				t.Fatalf("fallback pid %d not alive: %v", pid, err)
			}
			_ = p.Signal(syscall.SIGTERM)
		}
	})

	t.Run("failing_systemd_run_falls_back_to_setsid", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		argsFile := filepath.Join(tmp, "sd-args")
		mockBin := writeSystemdMock(t, tmp, fmt.Sprintf("#!/bin/sh\nprintf '%%s\\n' \"$@\" > %q\nexit 1\n", argsFile))
		env := envForMockSystemd(t, mockBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus")
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up fallback failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		if _, err := os.Stat(argsFile); err != nil {
			t.Fatalf("expected failing systemd-run attempt before fallback: %v", err)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)
		pid := readPidfile(t, pidfile)
		if p, err := os.FindProcess(pid); err == nil {
			if err := p.Signal(syscall.Signal(0)); err != nil {
				t.Fatalf("fallback pid %d not alive: %v", pid, err)
			}
			_ = p.Signal(syscall.SIGTERM)
		}
	})

	t.Run("missing_systemd_run_falls_back_to_setsid", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		emptyBin := filepath.Join(tmp, "emptybin")
		if err := os.MkdirAll(emptyBin, 0755); err != nil {
			t.Fatal(err)
		}
		env := envForMockSystemd(t, emptyBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus")
		for i, kv := range env {
			if strings.HasPrefix(kv, "PATH=") {
				env[i] = "PATH=" + emptyBin
			}
		}
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up fallback failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)
		pid := readPidfile(t, pidfile)
		if p, err := os.FindProcess(pid); err == nil {
			if err := p.Signal(syscall.Signal(0)); err != nil {
				t.Fatalf("fallback pid %d not alive: %v", pid, err)
			}
			_ = p.Signal(syscall.SIGTERM)
		}
	})
}

func TestCLIServeBindFailureStructuredUTC(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer ln.Close()
	busy := ln.Addr().String()
	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
	stdout, stderr, code := runKgrun(t, bin, env, "", "serve", "--listen", busy)
	if code != 1 {
		t.Fatalf("expected exit 1 on bind failure, got %d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	var bindLine string
	for _, l := range strings.Split(stderr, "\n") {
		if strings.Contains(l, "event=bind_failed") {
			bindLine = l
			break
		}
	}
	if bindLine == "" {
		t.Fatalf("missing structured bind_failed log line: %q", stderr)
	}
	assertUTCTimestamp(t, "bind_failed", bindLine)
	for _, want := range []string{"level=ERROR", "event=bind_failed", "listen=" + busy, "bind failed", "err="} {
		if !strings.Contains(bindLine, want) {
			t.Fatalf("bind_failed line missing %q: %q", want, bindLine)
		}
	}
	if !strings.Contains(bindLine, "address already in use") {
		t.Fatalf("bind_failed line missing OS bind error reason: %q", bindLine)
	}
}

func TestCLIUpStructuredUTCLogging(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)
	env := append(baseEnvWithoutURL(), "KGRUN_NO_SYSTEMD=1")
	stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
		"up", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var out map[string]any
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("stdout must be pure JSON: %q (%v)", stdout, err)
	}
	if out["ready"] != true || out["listen"] != addr {
		t.Fatalf("unexpected up JSON: %q", stdout)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
	raw, err := os.ReadFile(logfile)
	if err != nil {
		t.Fatalf("read log: %v", err)
	}
	logText := string(raw)
	startLine := findLogLine(t, logText, "up_start")
	readyLine := findLogLine(t, logText, "up_ready")
	assertUTCTimestamp(t, "up_start", startLine)
	assertUTCTimestamp(t, "up_ready", readyLine)
	for _, want := range []string{"level=INFO", "listen=" + addr, "model=", "ctx=", "kv_type=", "reconfigure=", "skip_bootstrap=true"} {
		if !strings.Contains(startLine, want) {
			t.Fatalf("up_start line missing %q: %q", want, startLine)
		}
	}
	for _, want := range []string{"level=INFO", "listen=" + addr, "model=", "ctx=", "kv_type=", "bootstrapped=false", "launcher=setsid", "duration_ms="} {
		if !strings.Contains(readyLine, want) {
			t.Fatalf("up_ready line missing %q: %q", want, readyLine)
		}
	}
	if !regexp.MustCompile(`duration_ms=\d+`).MatchString(readyLine) {
		t.Fatalf("up_ready line missing numeric duration_ms: %q", readyLine)
	}
}

func TestCLIUpBootstrapFailureLoggedAndScrubbed(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/html")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte("<html>login</html>"))
	})
	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	env := append(baseEnvWithoutURL(), "KGRUN_NO_SYSTEMD=1")
	stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
		"up", "--configs-dir", filepath.Join(repoRoot(t), "configs"), "--bootstrap-timeout", "2s", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 1 {
		t.Fatalf("expected exit 1 on bootstrap failure, got %d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, logfile)
	raw, err := os.ReadFile(logfile)
	if err != nil {
		t.Fatalf("read log: %v", err)
	}
	logText := string(raw)
	_ = findLogLine(t, logText, "up_start")
	failLine := findLogLine(t, logText, "up_bootstrap_failed")
	assertUTCTimestamp(t, "up_bootstrap_failed", failLine)
	for _, want := range []string{"level=ERROR", "listen=" + addr, "model=", "duration_ms=", "err="} {
		if !strings.Contains(failLine, want) {
			t.Fatalf("up_bootstrap_failed line missing %q: %q", want, failLine)
		}
	}
	if strings.Contains(failLine, `err=""`) {
		t.Fatalf("up_bootstrap_failed err must be populated: %q", failLine)
	}
}

func envWithOverrides(overrides map[string]string) []string {
	var env []string
	for _, kv := range baseEnvWithoutURL() {
		k, _, _ := strings.Cut(kv, "=")
		if _, skip := overrides[k]; !skip {
			env = append(env, kv)
		}
	}
	for k, v := range overrides {
		if v != "" {
			env = append(env, k+"="+v)
		}
	}
	return env
}

func TestCLISaveURLAndUpRuntimeFallback(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	_, freshURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	tmp := t.TempDir()
	urlFile := filepath.Join(tmp, "kgrun.url")
	clipState := filepath.Join(tmp, "clip.txt")
	mockBin := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(mockBin, 0755); err != nil {
		t.Fatal(err)
	}
	xclipScript := "#!/bin/sh\nif [ \"$1\" = \"-o\" ]; then\n  cat \"" + clipState + "\"\nelse\n  cat > \"" + clipState + "\"\nfi\n"
	if err := os.WriteFile(filepath.Join(mockBin, "xclip"), []byte(xclipScript), 0755); err != nil {
		t.Fatal(err)
	}
	basePath := os.Getenv("PATH")

	// 1) save-url fails cleanly when neither KGRUN_URL_FILE nor XDG_RUNTIME_DIR is set.
	noDirEnv := envWithOverrides(map[string]string{"KGRUN_URL_FILE": "", "XDG_RUNTIME_DIR": "", secreturl.EnvVar: rawURL})
	stdout, stderr, code := runKgrun(t, bin, noDirEnv, "", "save-url")
	if code == 0 || strings.Contains(stdout, `"saved":true`) {
		t.Fatalf("expected save-url failure without runtime dir, got code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)

	// 2) save-url from env writes 0600 file and echoes {"saved":true} only.
	envSave := envWithOverrides(map[string]string{"KGRUN_URL_FILE": urlFile, "XDG_RUNTIME_DIR": "", secreturl.EnvVar: rawURL})
	stdout, stderr, code = runKgrun(t, bin, envSave, "", "save-url")
	if code != 0 || strings.TrimSpace(stdout) != `{"saved":true}` {
		t.Fatalf("save-url env failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	fi, err := os.Lstat(urlFile)
	if err != nil || fi.Mode().Perm() != 0600 {
		t.Fatalf("expected 0600 url file, err=%v mode=%v", err, fi)
	}

	// 3) save-url from stdin overwrites 0600 file.
	plainEnv := envWithOverrides(map[string]string{"KGRUN_URL_FILE": urlFile, "XDG_RUNTIME_DIR": "", "WAYLAND_DISPLAY": "", "PATH": mockBin + ":" + basePath, "KGRUN_NO_SYSTEMD": "1"})
	stdout, stderr, code = runKgrun(t, bin, plainEnv, freshURL+"\n", "save-url")
	if code != 0 || strings.TrimSpace(stdout) != `{"saved":true}` {
		t.Fatalf("save-url stdin failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, freshURL, stdout, stderr)

	// 4) save-url from clipboard clears clipboard and saves 0600 file.
	if err := os.WriteFile(clipState, []byte(rawURL), 0600); err != nil {
		t.Fatal(err)
	}
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "save-url")
	if code != 0 || strings.TrimSpace(stdout) != `{"saved":true}` {
		t.Fatalf("save-url clipboard failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	if after, _ := os.ReadFile(clipState); strings.TrimSpace(string(after)) != "" {
		t.Fatalf("expected clipboard cleared after save-url, got %q", string(after))
	}

	// 5) up --from-clipboard with multi-line prompt text falls back to saved file and keeps clipboard intact.
	promptText := "Line 1: hello\nLine 2: do not clear me"
	if err := os.WriteFile(clipState, []byte(promptText), 0600); err != nil {
		t.Fatal(err)
	}
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "up", "--from-clipboard", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up --from-clipboard fallback failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if after, _ := os.ReadFile(clipState); string(after) != promptText {
		t.Fatalf("non-URL clipboard was modified: got %q want %q", string(after), promptText)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)

	// 6) up --from-clipboard with fresh URL overrides stale file and clears clipboard.
	if err := os.WriteFile(clipState, []byte(freshURL), 0600); err != nil {
		t.Fatal(err)
	}
	addr2 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "up", "--from-clipboard", "--skip-bootstrap", "--listen", addr2, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up --from-clipboard override failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if after, _ := os.ReadFile(clipState); strings.TrimSpace(string(after)) != "" {
		t.Fatalf("expected clipboard cleared on fresh URL override, got %q", string(after))
	}
	if saved, _ := os.ReadFile(urlFile); strings.TrimSpace(string(saved)) != freshURL {
		t.Fatalf("expected runtime URL file updated to fresh URL")
	}
	assertNoSecretLeak(t, freshURL, stdout, stderr)
	assertNoFileLeak(t, freshURL, pidfile, logfile)

	// 7) up without --from-clipboard falls back to saved runtime URL file when env/stdin empty.
	addr3 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "up", "--skip-bootstrap", "--listen", addr3, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up fallback without --from-clipboard failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, freshURL, stdout, stderr)

	// 8) up persists URL from stdin, and skips cleanly when KGRUN_URL_FILE and XDG_RUNTIME_DIR unset.
	addr4 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, rawURL+"\n", "up", "--skip-bootstrap", "--listen", addr4, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up stdin persist failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if saved, _ := os.ReadFile(urlFile); strings.TrimSpace(string(saved)) != rawURL {
		t.Fatalf("expected runtime URL file updated from stdin")
	}
	noDirUp := envWithOverrides(map[string]string{"KGRUN_URL_FILE": "", "XDG_RUNTIME_DIR": "", "KGRUN_NO_SYSTEMD": "1"})
	addr5 := freeLoopbackAddr(t)
	stdout, stderr, code = runKgrun(t, bin, noDirUp, rawURL+"\n", "up", "--skip-bootstrap", "--listen", addr5, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("up without runtime dir failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)

	// 9) Bad perms (0644) and symlink fail closed on up.
	_ = os.Chmod(urlFile, 0644)
	stdout, stderr, code = runKgrun(t, bin, plainEnv, "", "up", "--skip-bootstrap", "--listen", freeLoopbackAddr(t), "--pidfile", pidfile, "--log", logfile)
	if code == 0 {
		t.Fatalf("expected up to fail closed on 0644 runtime URL file")
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	sym := filepath.Join(tmp, "sym.url")
	_ = os.Symlink(urlFile, sym)
	symEnv := envWithOverrides(map[string]string{"KGRUN_URL_FILE": sym, "XDG_RUNTIME_DIR": "", "KGRUN_NO_SYSTEMD": "1"})
	stdout, stderr, code = runKgrun(t, bin, symEnv, rawURL+"\n", "up", "--skip-bootstrap", "--listen", freeLoopbackAddr(t), "--pidfile", pidfile, "--log", logfile)
	if code == 0 {
		t.Fatalf("expected up to fail closed on symlink runtime URL file")
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
}

func mustJSON(v any) []byte {
	b, _ := json.Marshal(v)
	return b
}
