package main

import (
	"bytes"
	"context"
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
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	statusTestJWE  = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..ST_IV_0001.ST_CT_0002.ST_TAG_0003"
	statusTestPath = "/k/24681357/" + statusTestJWE + "/proxy"
)

func TestRunStatusEmptyKernelsNoPost(t *testing.T) {
	var postCalls atomic.Int32
	var getCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == statusTestPath+"/api/kernels" {
			if r.Method == http.MethodPost {
				postCalls.Add(1)
				w.WriteHeader(http.StatusInternalServerError)
				return
			}
			if r.Method == http.MethodGet {
				getCalls.Add(1)
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`[]`))
				return
			}
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	rawURL := srv.URL + statusTestPath
	t.Setenv(secreturl.EnvVar, rawURL)
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", "")

	oldStdout := os.Stdout
	rPipe, wPipe, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = wPipe
	defer func() { os.Stdout = oldStdout }()

	pidFile := filepath.Join(t.TempDir(), "kgrun.pid")
	code := runStatus([]string{"kgrun", "status"}, []string{"--pidfile", pidFile, "--timeout", "2s"})
	_ = wPipe.Close()
	os.Stdout = oldStdout

	outBytes, err := io.ReadAll(rPipe)
	_ = rPipe.Close()
	if err != nil {
		t.Fatal(err)
	}
	out := string(outBytes)

	if code != 1 {
		t.Fatalf("runStatus exit=%d, want 1 (local proxy unhealthy; empty kernels are read-only) (out=%q)", code, out)
	}
	if postCalls.Load() != 0 {
		t.Fatalf("runStatus sent %d POST /api/kernels requests, want 0", postCalls.Load())
	}
	if getCalls.Load() != 1 {
		t.Fatalf("runStatus sent %d GET /api/kernels requests, want 1", getCalls.Load())
	}
	if strings.Contains(out, statusTestJWE) || strings.Contains(out, statusTestPath) {
		t.Fatalf("secret leaked in status output: %q", out)
	}
	var rep statusReport
	if err := json.Unmarshal(outBytes, &rep); err != nil {
		t.Fatalf("invalid status JSON: %v (%q)", err, out)
	}
	if rep.RemoteErr != "" || len(rep.RemoteBoot) != 0 || len(rep.RemoteGPU) != 0 {
		t.Fatalf("unexpected remote fields for empty kernel list: %+v", rep)
	}
}

func TestKeepaliveCallbackScrubsAndClassifies(t *testing.T) {
	rawURL := "https://example.invalid" + statusTestPath
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}

	var buf bytes.Buffer
	cb := newKeepAliveCallback(sec, newLogger(&buf))

	// Healthy tick logs nothing.
	cb(http.StatusOK, nil)
	if buf.Len() != 0 {
		t.Fatalf("expected no log on nil error, got %q", buf.String())
	}

	// Session expiry logs keepalive_session_expired.
	cb(http.StatusUnauthorized, keepalive.ErrSessionExpired)
	// Non-200 HTTP error logs keepalive_error.
	cb(http.StatusServiceUnavailable, errors.New("keepalive GET /api/kernels returned 503"))
	// Transport error containing secret URL must be scrubbed.
	cb(0, errors.New("Get \""+rawURL+"/api/kernels\": dial tcp: connection refused"))

	logged := buf.String()
	for _, secret := range []string{rawURL, statusTestJWE, statusTestPath} {
		if strings.Contains(logged, secret) {
			t.Fatalf("secret %q leaked in keepalive log:\n%s", secret, logged)
		}
	}
	for _, want := range []string{
		"event=keepalive_session_expired",
		"status=401",
		"event=keepalive_error",
		"status=503",
		"status=0",
		secreturl.Redacted,
	} {
		if !strings.Contains(logged, want) {
			t.Fatalf("keepalive log missing %q:\n%s", want, logged)
		}
	}
}

type syncBuffer struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuffer) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuffer) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func TestServeKeepaliveCallbackIntegration(t *testing.T) {
	var hits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := hits.Add(1)
		if n == 1 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer srv.Close()

	rawURL := srv.URL + statusTestPath
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}

	var logBuf syncBuffer
	keeper := keepalive.New(sec, nil, 15*time.Millisecond, newKeepAliveCallback(sec, newLogger(&logBuf)))
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		keeper.Run(ctx)
	}()

	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		s := logBuf.String()
		if strings.Contains(s, "status=503") && strings.Contains(s, "event=keepalive_session_expired") {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	cancel()
	<-done

	logged := logBuf.String()
	for _, secret := range []string{rawURL, statusTestJWE, statusTestPath} {
		if strings.Contains(logged, secret) {
			t.Fatalf("secret %q leaked in keepalive log:\n%s", secret, logged)
		}
	}
	for _, want := range []string{"event=keepalive_error", "status=503", "event=keepalive_session_expired", "status=401"} {
		if !strings.Contains(logged, want) {
			t.Fatalf("keepalive log missing %q:\n%s", want, logged)
		}
	}
}

func TestKeepaliveStateUpdaterAndStatusJSON(t *testing.T) {
	rawURL := "https://example.invalid" + statusTestPath
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}

	tmpDir := t.TempDir()
	pidPath := filepath.Join(tmpDir, "kgrun.pid")
	update := newKeepAliveStateUpdater(pidPath, keepalive.ModeWS, sec)

	// Initial state written immediately on serve startup.
	st, ok := readKeepaliveState(pidPath)
	if !ok || st.Mode != "ws" || st.SessionExpired {
		t.Fatalf("initial keepalive state = (%+v, %v), want mode=ws expired=false", st, ok)
	}

	// Healthy WS probe updates mode, last_success, and last_result.
	ts1 := time.Date(2027, 1, 2, 12, 30, 0, 0, time.UTC)
	update(keepalive.ProbeResult{Mode: keepalive.ModeWS, Status: http.StatusOK, Timestamp: ts1})
	st, ok = readKeepaliveState(pidPath)
	if !ok || st.Mode != "ws" || st.LastSuccess != "2027-01-02T12:30:00Z" || st.LastResult != "ok" || st.SessionExpired || st.Recovery != "" {
		t.Fatalf("after ok probe: %+v", st)
	}

	// Transient error containing secret URL is scrubbed and preserves last_success.
	update(keepalive.ProbeResult{
		Mode:      keepalive.ModeREST,
		Status:    0,
		Err:       errors.New("dial failed for " + rawURL + "/api/kernels"),
		Timestamp: ts1.Add(time.Minute),
	})
	st, ok = readKeepaliveState(pidPath)
	if !ok || st.Mode != "rest" || st.LastSuccess != "2027-01-02T12:30:00Z" || st.SessionExpired {
		t.Fatalf("after error probe: %+v", st)
	}
	if !strings.Contains(st.LastResult, secreturl.Redacted) {
		t.Fatalf("expected scrubbed error in last_result, got %q", st.LastResult)
	}
	if strings.Contains(st.LastResult, rawURL) || strings.Contains(st.LastResult, statusTestJWE) {
		t.Fatalf("secret leaked in keepalive state file: %q", st.LastResult)
	}

	// Session expiry sets keepalive_session_expired, recovery hint, and preserves last_success.
	update(keepalive.ProbeResult{
		Mode:      keepalive.ModeWS,
		Status:    0,
		Err:       keepalive.ErrSessionExpired,
		Timestamp: ts1.Add(2 * time.Minute),
	})

	// Verify kgrun status surfaces keepalive fields in local_proxy JSON without leaking secrets.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer srv.Close()
	t.Setenv(secreturl.EnvVar, srv.URL+statusTestPath)
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", "")

	_, rep := captureRunStatus(t, "--pidfile", pidPath, "--timeout", "2s", "--json")
	rawJSON, err := json.Marshal(rep)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(rawJSON), statusTestJWE) || strings.Contains(string(rawJSON), statusTestPath) {
		t.Fatalf("secret leaked in status JSON: %s", string(rawJSON))
	}
	lp := rep.LocalProxy
	if lp.KeepaliveMode != "ws" || lp.KeepaliveLastSuccess != "2027-01-02T12:30:00Z" || lp.KeepaliveLastResult != "expired" || !lp.KeepaliveSessionExpired || lp.KeepaliveRecovery != sessionExpiredRecoveryHint {
		t.Fatalf("unexpected local_proxy keepalive fields: %+v", lp)
	}
}
