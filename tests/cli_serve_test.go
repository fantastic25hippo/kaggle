package tests

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"os"
	"os/exec"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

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
			stderrDone := make(chan struct{})
			var stderrBuf bytes.Buffer
			go func() {
				defer close(stderrDone)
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
				<-stderrDone
				t.Fatal("timed out waiting for startup line")
			}
			if err := cmd.Process.Signal(sig); err != nil {
				t.Fatalf("signal %v: %v", sig, err)
			}
			<-stderrDone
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
	var reqMu sync.Mutex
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
		reqMu.Lock()
		gotStream = reqBody["stream"]
		_, gotHasStreamOpts = reqBody["stream_options"]
		reqMu.Unlock()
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
	stderrDone := make(chan struct{})
	var stderrBuf bytes.Buffer
	go func() {
		defer close(stderrDone)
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
		<-stderrDone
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
	defer func() { _ = resp.Body.Close() }()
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
	<-stderrDone
	if err := cmd.Wait(); err != nil {
		t.Fatalf("expected exit 0 on SIGTERM, got %v stderr=%q", err, stderrBuf.String())
	}

	reqMu.Lock()
	streamVal, hasStreamOpts := gotStream, gotHasStreamOpts
	reqMu.Unlock()
	if streamVal != false || hasStreamOpts {
		t.Fatalf("upstream request not rewritten: stream=%v has_stream_options=%v", streamVal, hasStreamOpts)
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
	cmd := exec.CommandContext(ctx, bin, "serve", "--read-stdin", "--listen", "127.0.0.1:0")
	cmd.Env = baseEnvWithoutURL()
	stdinPipe, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = stdinPipe.Close() }()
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
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_ = cmd.Process.Kill()
		t.Fatalf("expected 200 /health, got %d", resp.StatusCode)
	}
	_ = cmd.Process.Signal(syscall.SIGTERM)
	if err := cmd.Wait(); err != nil {
		t.Fatalf("clean shutdown failed: %v", err)
	}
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
	defer func() { _ = ln.Close() }()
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
