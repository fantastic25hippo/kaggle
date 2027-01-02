package tests

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestCLIServeKeepAliveExpiryLogAndAliasRewrite(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	var mu sync.Mutex
	var gotModels []string
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/api/kernels"):
			w.WriteHeader(http.StatusUnauthorized)
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/proxy/8080/v1/chat/completions"):
			var p map[string]any
			_ = json.NewDecoder(r.Body).Decode(&p)
			m, _ := p["model"].(string)
			mu.Lock()
			gotModels = append(gotModels, m)
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"c1","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
		default:
			w.WriteHeader(http.StatusOK)
		}
	})

	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "serve",
		"--listen", "127.0.0.1:0",
		"--keepalive-interval", "30ms",
		"--served-model", "served-demo",
		"--model-alias", "kaggle/demo-id=served-demo",
	)
	cmd.Env = append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	listenCh := make(chan string, 1)
	expiredCh := make(chan struct{}, 1)
	var stderrMu sync.Mutex
	var stderrBuf bytes.Buffer
	go func() {
		sc := bufio.NewScanner(stderrPipe)
		sentListen, sentExpired := false, false
		for sc.Scan() {
			line := sc.Text()
			stderrMu.Lock()
			stderrBuf.WriteString(line + "\n")
			stderrMu.Unlock()
			if !sentListen && strings.Contains(line, "event=serve_listen") {
				sentListen = true
				listenCh <- line
			}
			if !sentExpired && strings.Contains(line, "event=keepalive_session_expired") {
				sentExpired = true
				expiredCh <- struct{}{}
			}
		}
	}()

	var addr string
	select {
	case line := <-listenCh:
		addr = serveAddrFromStartupLine(t, line)
	case <-time.After(3 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("timed out waiting for serve_listen")
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, "http://"+addr+"/v1/chat/completions",
		strings.NewReader(`{"model":"kaggle/demo-id","stream":false,"messages":[]}`))
	if err != nil {
		_ = cmd.Process.Kill()
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		_ = cmd.Process.Kill()
		t.Fatal(err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		_ = cmd.Process.Kill()
		t.Fatalf("expected 200, got %d", resp.StatusCode)
	}

	select {
	case <-expiredCh:
	case <-time.After(2 * time.Second):
		_ = cmd.Process.Kill()
		stderrMu.Lock()
		logs := stderrBuf.String()
		stderrMu.Unlock()
		t.Fatalf("timed out waiting for keepalive_session_expired in logs: %q", logs)
	}

	_ = cmd.Process.Signal(syscall.SIGTERM)
	if err := cmd.Wait(); err != nil {
		t.Fatalf("clean shutdown failed: %v", err)
	}

	mu.Lock()
	modelsCopy := append([]string(nil), gotModels...)
	mu.Unlock()
	if len(modelsCopy) != 1 || modelsCopy[0] != "served-demo" {
		t.Fatalf("expected upstream model served-demo, got %v", modelsCopy)
	}

	stderrMu.Lock()
	logs := stderrBuf.String()
	stderrMu.Unlock()
	for _, want := range []string{"event=keepalive_session_expired", "kgrun save-url", "kgrun up --from-clipboard"} {
		if !strings.Contains(logs, want) {
			t.Fatalf("serve logs missing %q: %q", want, logs)
		}
	}
	assertNoSecretLeak(t, rawURL, "", logs)
}

func TestCLIUpWiresAliasesAndGatesOnV1ModelsReady(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	cfgDir, _ := writePR3TestConfigs(t)

	// 1. When /v1/models does NOT serve the expected model, kgrun up returns ready:false and exits non-zero.
	b64Buf := map[string]string{}
	stagedFiles := map[string][]byte{}
	var smu sync.Mutex
	srvFail := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if out, ec, _, handled := handleFakeStageScript(script, b64Buf, stagedFiles, &smu); handled {
			return out + marker + strconv.Itoa(ec) + "\n", "", 0
		}
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return marker + "1\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			return `{"state":"READY","plan_sha256":"staged-fail","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-alpha","stderr_sink":"file","pid":1234,"pgid":1234}` + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	srvFail.mu.Lock()
	srvFail.modelsBody = `{"data":[{"id":"wrong-model"}]}`
	srvFail.mu.Unlock()

	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)

	stdout, stderr, code := runKgrun(t, bin, baseEnvWithoutURL(), srvFail.secretURL+"\n",
		"up", "--read-stdin", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "15s")
	if code == 0 {
		t.Fatalf("expected non-zero exit when /v1/models lacks expected model, got 0 stdout=%q stderr=%q", stdout, stderr)
	}
	var out struct {
		Ready         bool `json:"ready"`
		LocalBound    bool `json:"local_bound"`
		UpstreamReady bool `json:"upstream_ready"`
		V1ModelsReady bool `json:"v1_models_ready"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("invalid up JSON %q: %v", stdout, err)
	}
	if out.Ready || out.V1ModelsReady || !out.LocalBound || !out.UpstreamReady {
		t.Fatalf("expected ready=false v1_models_ready=false local_bound=true upstream_ready=true, got %+v", out)
	}
	assertNoSecretLeak(t, srvFail.secretURL, stdout, stderr)
	if _, statErr := os.Stat(pidfile); !os.IsNotExist(statErr) {
		t.Fatalf("expected pidfile removed after ready=false rollback, stat err=%v", statErr)
	}

	// 2. When /v1/models serves the expected model, kgrun up succeeds and spawned kgrun serve has --served-model and --model-alias flags.
	srvFail.mu.Lock()
	srvFail.modelsBody = `{"data":[{"id":"model-alpha"}]}`
	srvFail.mu.Unlock()

	stdout, stderr, code = runKgrun(t, bin, baseEnvWithoutURL(), srvFail.secretURL+"\n",
		"up", "--read-stdin", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "15s")
	if code != 0 {
		t.Fatalf("expected exit 0 when /v1/models serves expected model, got %d stdout=%q stderr=%q", code, stdout, stderr)
	}
	pid := readPidfile(t, pidfile)
	cmdlineBytes, err := os.ReadFile("/proc/" + strconv.Itoa(pid) + "/cmdline")
	if err != nil {
		t.Fatalf("read /proc/%d/cmdline: %v", pid, err)
	}
	cmdline := strings.ReplaceAll(string(cmdlineBytes), "\x00", " ")
	for _, want := range []string{"--served-model model-alpha", "--model-alias kaggle/model-alpha=model-alpha"} {
		if !strings.Contains(cmdline, want) {
			t.Fatalf("spawned kgrun serve missing %q in cmdline: %q", want, cmdline)
		}
	}
	assertNoSecretLeak(t, srvFail.secretURL, cmdline, "")
}
