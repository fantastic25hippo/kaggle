package main

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestRemainingHealthTimeoutSec(t *testing.T) {
	ctx10m, cancel10m := context.WithTimeout(context.Background(), 10*time.Minute)
	defer cancel10m()
	if got := remainingHealthTimeoutSec(ctx10m, 10*time.Minute); got < 595 || got > 600 {
		t.Fatalf("10m remaining=%d, want [595,600]", got)
	}

	expiredCtx, cancelExpired := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
	defer cancelExpired()
	if got := remainingHealthTimeoutSec(expiredCtx, 3*time.Minute); got != 1 {
		t.Fatalf("expired remaining=%d, want 1", got)
	}

	if got := remainingHealthTimeoutSec(context.Background(), 45*time.Second); got != 45 {
		t.Fatalf("no-deadline fallback=%d, want 45", got)
	}
}

func startFakeKernelServer(t *testing.T, onExec func(conn io.ReadWriteCloser, brw io.Reader)) (*httptest.Server, string, *atomic.Bool) {
	t.Helper()
	const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..UP_TEST_IV.UP_TEST_CT.UP_TEST_TAG"
	const basePath = "/k/87654321/" + jwe + "/proxy"
	var interrupted atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/api/kernels"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"kern-up-1","name":"python3","execution_state":"idle"}]`))
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/api/kernels/kern-up-1/interrupt"):
			interrupted.Store(true)
			w.WriteHeader(http.StatusNoContent)
		case strings.HasSuffix(r.URL.Path, "/channels"):
			key := r.Header.Get("Sec-WebSocket-Key")
			sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
			hj, ok := w.(http.Hijacker)
			if !ok {
				http.Error(w, "no hijack", http.StatusInternalServerError)
				return
			}
			conn, brw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
			_ = brw.Flush()
			if onExec != nil {
				onExec(conn, brw)
			}
		default:
			http.NotFound(w, r)
		}
	}))
	t.Cleanup(srv.Close)
	return srv, srv.URL + basePath, &interrupted
}

func TestRunUpBootstrapTimeoutPropagatesHealthTimeoutSec(t *testing.T) {
	_, rawURL, _ := startFakeKernelServer(t, nil)
	configsDir := writeBuildTestConfigs(t, false)
	tmp := t.TempDir()
	t.Setenv(secreturl.EnvVar, rawURL)
	t.Setenv("KGRUN_URL_FILE", filepath.Join(tmp, "url"))

	var gotCfg supervisor.StageConfig
	origStage := stageAndStartFn
	origFetch := fetchEngineStderrFn
	stageAndStartFn = func(_ context.Context, _ *jws.Client, _ string, _ *plan.RunPlan, _ *config.Bundle, cfg supervisor.StageConfig) (*supervisor.BootState, error) {
		gotCfg = cfg
		if cfg.OnPhase != nil {
			cfg.OnPhase("supervisor_start")
		}
		return nil, errors.New("stop after capturing StageConfig")
	}
	fetchEngineStderrFn = func(_ context.Context, _ *jws.Client, _, _ string, _ int) (string, error) {
		return "", nil
	}
	t.Cleanup(func() {
		stageAndStartFn = origStage
		fetchEngineStderrFn = origFetch
	})

	code, _, rawStderr := captureRunUp(t, []string{
		"--configs-dir", configsDir,
		"--model", "model-a",
		"--bootstrap-timeout", "10m",
		"--log", filepath.Join(tmp, "kgrun.log"),
		"--pidfile", filepath.Join(tmp, "kgrun.pid"),
	})
	if code != 1 {
		t.Fatalf("code=%d, want 1 (stderr=%q)", code, rawStderr)
	}
	if gotCfg.HealthTimeoutSec <= supervisor.DefaultHealthTimeoutSec {
		t.Fatalf("HealthTimeoutSec=%d, want > %d for --bootstrap-timeout 10m", gotCfg.HealthTimeoutSec, supervisor.DefaultHealthTimeoutSec)
	}
	if gotCfg.StartTimeout() <= 180*time.Second {
		t.Fatalf("StartTimeout()=%v, want > 180s", gotCfg.StartTimeout())
	}
}

func TestRunUpTimeoutFetchesScrubbedStderrWhenBootStateNil(t *testing.T) {
	_, rawURL, _ := startFakeKernelServer(t, nil)
	configsDir := writeBuildTestConfigs(t, false)
	tmp := t.TempDir()
	logPath := filepath.Join(tmp, "kgrun.log")
	t.Setenv(secreturl.EnvVar, rawURL)
	t.Setenv("KGRUN_URL_FILE", filepath.Join(tmp, "url"))

	var (
		fetchCalled      bool
		fetchCtxErr      error
		fetchHasDeadline bool
		fetchDeadlineRem time.Duration
	)
	origStage := stageAndStartFn
	origFetch := fetchEngineStderrFn
	stageAndStartFn = func(ctx context.Context, _ *jws.Client, _ string, _ *plan.RunPlan, _ *config.Bundle, cfg supervisor.StageConfig) (*supervisor.BootState, error) {
		if cfg.OnPhase != nil {
			cfg.OnPhase("stage_files")
			cfg.OnPhase("supervisor_start")
		}
		<-ctx.Done()
		return nil, ctx.Err()
	}
	fetchEngineStderrFn = func(ctx context.Context, _ *jws.Client, _, _ string, _ int) (string, error) {
		fetchCalled = true
		fetchCtxErr = ctx.Err()
		if dl, ok := ctx.Deadline(); ok {
			fetchHasDeadline = true
			fetchDeadlineRem = time.Until(dl)
		}
		return "fatal: CUDA out of memory while loading from " + rawURL + "\n", nil
	}
	t.Cleanup(func() {
		stageAndStartFn = origStage
		fetchEngineStderrFn = origFetch
	})

	// Capture stdout to verify no diagnostics leak onto JSON stdout.
	origStdout := os.Stdout
	rOut, wOut, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = wOut
	t.Cleanup(func() {
		os.Stdout = origStdout
		_ = rOut.Close()
		_ = wOut.Close()
	})

	code, logOut, rawStderr := captureRunUp(t, []string{
		"--configs-dir", configsDir,
		"--model", "model-a",
		"--bootstrap-timeout", "50ms",
		"--log", logPath,
		"--pidfile", filepath.Join(tmp, "kgrun.pid"),
	})
	_ = wOut.Close()
	os.Stdout = origStdout
	stdoutBytes, _ := io.ReadAll(rOut)

	if code != 1 {
		t.Fatalf("code=%d, want 1 (log=%q stderr=%q)", code, logOut, rawStderr)
	}
	if len(stdoutBytes) != 0 {
		t.Fatalf("expected clean empty stdout on failure, got %q", string(stdoutBytes))
	}
	if !fetchCalled {
		t.Fatalf("expected FetchEngineStderrSnippet to be called when bs == nil on timeout")
	}
	if fetchCtxErr != nil {
		t.Fatalf("FetchEngineStderrSnippet received canceled context: %v", fetchCtxErr)
	}
	if !fetchHasDeadline || fetchDeadlineRem <= 0 || fetchDeadlineRem > engineStderrFetchTimeout+time.Second {
		t.Fatalf("expected bounded diagnostic deadline (~%v), got hasDeadline=%t rem=%v", engineStderrFetchTimeout, fetchHasDeadline, fetchDeadlineRem)
	}
	if strings.Contains(rawStderr, "phase=supervisor_start status=done") {
		t.Fatalf("timed-out supervisor_start must not log status=done:\n%s", rawStderr)
	}
	for _, want := range []string{
		"phase=supervisor_start status=failed",
		"event=engine_stderr_tail",
		"CUDA out of memory",
		secreturl.Redacted,
	} {
		if !strings.Contains(rawStderr, want) {
			t.Fatalf("stderr missing %q:\n%s", want, rawStderr)
		}
	}
	if strings.Contains(rawStderr, "UP_TEST_CT") || strings.Contains(rawStderr, rawURL) {
		t.Fatalf("secret leaked in stderr:\n%s", rawStderr)
	}

	flogBytes, err := os.ReadFile(logPath)
	if err != nil {
		t.Fatalf("read flog: %v", err)
	}
	flogStr := string(flogBytes)
	for _, want := range []string{"engine_stderr_tail", "CUDA out of memory", secreturl.Redacted} {
		if !strings.Contains(flogStr, want) {
			t.Fatalf("flog missing %q:\n%s", want, flogStr)
		}
	}
	if strings.Contains(flogStr, "UP_TEST_CT") || strings.Contains(flogStr, rawURL) {
		t.Fatalf("secret leaked in flog:\n%s", flogStr)
	}
}

func TestRunUpSIGINTInterruptsKernelAndFailsPromptly(t *testing.T) {
	execStarted := make(chan struct{})
	var startOnce sync.Once
	_, rawURL, interrupted := startFakeKernelServer(t, func(_ io.ReadWriteCloser, brw io.Reader) {
		// Read one masked WebSocket frame (the execute_request from StageAndStart)
		// and then block until the client closes the connection on SIGINT.
		hdr := make([]byte, 2)
		if _, err := io.ReadFull(brw, hdr); err != nil {
			return
		}
		ln := uint64(hdr[1] & 0x7f)
		if ln == 126 {
			var b [2]byte
			_, _ = io.ReadFull(brw, b[:])
			ln = uint64(binary.BigEndian.Uint16(b[:]))
		} else if ln == 127 {
			var b [8]byte
			_, _ = io.ReadFull(brw, b[:])
			ln = binary.BigEndian.Uint64(b[:])
		}
		var mask [4]byte
		if hdr[1]&0x80 != 0 {
			_, _ = io.ReadFull(brw, mask[:])
		}
		payload := make([]byte, ln)
		if _, err := io.ReadFull(brw, payload); err != nil {
			return
		}
		var req map[string]any
		if json.Unmarshal(payload, &req) == nil || len(payload) > 0 {
			startOnce.Do(func() { close(execStarted) })
		}
		// Hold the socket open until the client closes it.
		_, _ = io.Copy(io.Discard, brw)
	})

	configsDir := writeBuildTestConfigs(t, false)
	tmp := t.TempDir()
	t.Setenv(secreturl.EnvVar, rawURL)
	t.Setenv("KGRUN_URL_FILE", filepath.Join(tmp, "url"))
	t.Setenv("KGRUN_VM_BIN", "")

	var fetchCalled atomic.Bool
	origFetch := fetchEngineStderrFn
	fetchEngineStderrFn = func(_ context.Context, _ *jws.Client, _, _ string, _ int) (string, error) {
		fetchCalled.Store(true)
		return "", nil
	}
	t.Cleanup(func() { fetchEngineStderrFn = origFetch })

	go func() {
		select {
		case <-execStarted:
			_ = syscall.Kill(os.Getpid(), syscall.SIGINT)
		case <-time.After(5 * time.Second):
		}
	}()

	code, logOut, rawStderr := captureRunUp(t, []string{
		"--configs-dir", configsDir,
		"--model", "model-a",
		"--bootstrap-timeout", "30s",
		"--log", filepath.Join(tmp, "kgrun.log"),
		"--pidfile", filepath.Join(tmp, "kgrun.pid"),
	})
	if code != 1 {
		t.Fatalf("code=%d, want 1 (log=%q stderr=%q)", code, logOut, rawStderr)
	}
	if !interrupted.Load() {
		t.Fatalf("expected SIGINT to trigger jws.Client.InterruptKernel")
	}
	if fetchCalled.Load() {
		t.Fatalf("expected post-failure stderr fetch to be skipped on explicit SIGINT")
	}
	if !strings.Contains(rawStderr, "status=failed") {
		t.Fatalf("expected status=failed on stderr after SIGINT, got:\n%s", rawStderr)
	}
	if strings.Contains(rawStderr, "phase=supervisor_start status=done") {
		t.Fatalf("interrupted supervisor_start must not log status=done:\n%s", rawStderr)
	}
}
