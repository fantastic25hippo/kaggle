package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestResolveUpIdleTimeoutAndAppendServeArgs(t *testing.T) {
	// Default from defaults.json when CLI flag omitted.
	got, err := resolveUpIdleTimeout(0, false, "20m")
	if err != nil || got != 20*time.Minute {
		t.Fatalf("default 20m: got=%s err=%v", got, err)
	}
	// Explicit --idle-timeout 0 disables even when defaults.json sets 20m.
	got, err = resolveUpIdleTimeout(0, true, "20m")
	if err != nil || got != 0 {
		t.Fatalf("explicit 0: got=%s err=%v", got, err)
	}
	// Explicit --idle-timeout 5m overrides defaults.json.
	got, err = resolveUpIdleTimeout(5*time.Minute, true, "20m")
	if err != nil || got != 5*time.Minute {
		t.Fatalf("explicit 5m: got=%s err=%v", got, err)
	}
	// Negative CLI value rejected.
	if _, err := resolveUpIdleTimeout(-time.Second, true, ""); err == nil {
		t.Fatal("expected error for negative --idle-timeout")
	}
	// Invalid default string rejected.
	if _, err := resolveUpIdleTimeout(0, false, "not-a-duration"); err == nil {
		t.Fatal("expected error for invalid default idle_timeout")
	}

	base := buildServeArgs("127.0.0.1:18080", "served-1", nil)
	withIdle := appendIdleServeArgs(base, 20*time.Minute, "/tmp/kgrun.pid")
	want := []string{"serve", "--read-stdin", "--listen", "127.0.0.1:18080", "--served-model", "served-1", "--idle-timeout", "20m0s", "--pidfile", "/tmp/kgrun.pid"}
	if !reflect.DeepEqual(withIdle, want) {
		t.Fatalf("appendIdleServeArgs = %q, want %q", withIdle, want)
	}
	// --pidfile must still be passed when idleTimeout is 0 and pidPath is non-empty.
	withoutIdle := appendIdleServeArgs(base, 0, "/tmp/custom.pid")
	wantZero := []string{"serve", "--read-stdin", "--listen", "127.0.0.1:18080", "--served-model", "served-1", "--pidfile", "/tmp/custom.pid"}
	if !reflect.DeepEqual(withoutIdle, wantZero) {
		t.Fatalf("appendIdleServeArgs(0) = %q, want %q", withoutIdle, wantZero)
	}
}

func TestServeIdleAutostopCallsExecuteStopAndExitsCleanly(t *testing.T) {
	const basePath = "/k/123/a.b.c.d/proxy"
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch strings.TrimPrefix(r.URL.Path, basePath) {
		case "/proxy/8080/health":
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"status":"ok"}`)
		default:
			w.WriteHeader(http.StatusOK)
		}
	}))
	defer up.Close()

	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	listenAddr := ln.Addr().String()
	_ = ln.Close()

	tmpDir := t.TempDir()
	pidPath := filepath.Join(tmpDir, "kgrun.pid")
	livePID := startFakeKgrunProc(t)
	if err := os.WriteFile(pidPath, []byte(fmt.Sprintf("%d\n", livePID)), 0o600); err != nil {
		t.Fatal(err)
	}
	t.Setenv("KAGGLE_JUPYTER_URL", up.URL+basePath)

	var stopCalls atomic.Int32
	origExecStop := idleExecuteStop
	idleExecuteStop = func(_ context.Context, _ *secreturl.SecretURL, opts stopOptions) stopResult {
		stopCalls.Add(1)
		return stopResult{Stopped: true, HealthDown: true, VRAMUsedMiB: []int{0, 0}}
	}
	defer func() { idleExecuteStop = origExecStop }()

	exitCh := make(chan int, 1)
	go func() {
		exitCh <- run([]string{
			"kgrun", "serve",
			"--listen", listenAddr,
			"--idle-timeout", "90ms",
			"--pidfile", pidPath,
		})
	}()

	// Wait for proxy to bind, then send /health probes which must NOT prevent idle autostop.
	bound := false
	for dl := time.Now().Add(2 * time.Second); time.Now().Before(dl); time.Sleep(10 * time.Millisecond) {
		resp, err := http.Get("http://" + listenAddr + "/health")
		if err == nil {
			_ = resp.Body.Close()
			bound = true
			break
		}
	}
	if !bound {
		t.Fatal("kgrun serve never bound")
	}

	// Verify kgrun status --json exposes idle_timeout and last_activity without leaking upstream URL.
	code, rep := captureRunStatus(t, "--pidfile", pidPath, "--listen", listenAddr, "--json")
	_ = code
	rawStatus, _ := json.Marshal(rep)
	if strings.Contains(string(rawStatus), up.URL) {
		t.Fatalf("status leaked upstream URL: %s", string(rawStatus))
	}
	if rep.LocalProxy.IdleTimeout != "90ms" || rep.LocalProxy.LastActivity == "" {
		t.Fatalf("expected idle metadata in status, got idle_timeout=%q last_activity=%q", rep.LocalProxy.IdleTimeout, rep.LocalProxy.LastActivity)
	}

	select {
	case rc := <-exitCh:
		if rc != 0 {
			t.Fatalf("kgrun serve exit code = %d, want 0", rc)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for kgrun serve idle autostop")
	}
	if got := stopCalls.Load(); got != 1 {
		t.Fatalf("executeStop calls = %d, want 1", got)
	}
	if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
		t.Fatalf("expected pidfile %s to be removed on idle autostop, err=%v", pidPath, err)
	}
	if _, err := os.Stat(idleStatePath(pidPath)); !os.IsNotExist(err) {
		t.Fatalf("expected idle state %s to be removed on idle autostop/exit, err=%v", idleStatePath(pidPath), err)
	}
}

func TestIdleStateCleanupOnStopLocalProxyAndTriggerIdleStop(t *testing.T) {
	t.Run("stopLocalProxy_live_pid", func(t *testing.T) {
		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		pid := startFakeKgrunProc(t)
		if err := os.WriteFile(pidPath, []byte(fmt.Sprintf("%d\n", pid)), 0o600); err != nil {
			t.Fatal(err)
		}
		writeIdleState(pidPath, 15*time.Minute, time.Now())
		stopped, err := stopLocalProxy(pidPath)
		if err != nil || !stopped {
			t.Fatalf("stopLocalProxy stopped=%v err=%v", stopped, err)
		}
		if _, err := os.Stat(idleStatePath(pidPath)); !os.IsNotExist(err) {
			t.Fatalf("expected %s removed by stopLocalProxy, err=%v", idleStatePath(pidPath), err)
		}
	})

	t.Run("stopLocalProxy_stale_pid", func(t *testing.T) {
		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		if err := os.WriteFile(pidPath, []byte("999999\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		writeIdleState(pidPath, 15*time.Minute, time.Now())
		if _, err := stopLocalProxy(pidPath); err != nil {
			t.Fatalf("stopLocalProxy stale err=%v", err)
		}
		if _, err := os.Stat(idleStatePath(pidPath)); !os.IsNotExist(err) {
			t.Fatalf("expected %s removed for stale pid, err=%v", idleStatePath(pidPath), err)
		}
	})

	t.Run("triggerIdleStop_removes_idle_file", func(t *testing.T) {
		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		if err := os.WriteFile(pidPath, []byte("999999\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		writeIdleState(pidPath, 10*time.Minute, time.Now())
		sec, err := secreturl.Parse("https://example.invalid/k/123/a.b.c.d/proxy")
		if err != nil {
			t.Fatal(err)
		}
		origExecStop := idleExecuteStop
		idleExecuteStop = func(_ context.Context, _ *secreturl.SecretURL, _ stopOptions) stopResult {
			return stopResult{Stopped: true, HealthDown: true}
		}
		defer func() { idleExecuteStop = origExecStop }()

		canceled := false
		triggerIdleStop(sec, pidPath, 10*time.Minute, time.Now(), nil, func() { canceled = true })
		if !canceled {
			t.Fatal("expected cancelServe to be called")
		}
		if _, err := os.Stat(idleStatePath(pidPath)); !os.IsNotExist(err) {
			t.Fatalf("expected %s removed by triggerIdleStop, err=%v", idleStatePath(pidPath), err)
		}
	})
}
