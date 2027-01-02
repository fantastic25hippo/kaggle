package main

import (
	"context"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestStopLocalProxyAndTriggerIdleStopRemoveIdleFile(t *testing.T) {
	t.Run("stopLocalProxy_removes_idle_file_and_status_ignores_stale", func(t *testing.T) {
		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		idlePath := idleStatePath(pidPath)
		writeIdleState(pidPath, 20*time.Minute, time.Now().UTC())
		if _, err := os.Stat(idlePath); err != nil {
			t.Fatalf("expected idle file to exist: %v", err)
		}

		// Closed loopback port so proxy is neither alive nor reachable.
		ln, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		closedAddr := ln.Addr().String()
		_ = ln.Close()

		// Even before stopLocalProxy removes it, probeLocalProxy must not report stale idle state for a stopped proxy.
		st := probeLocalProxy(context.Background(), pidPath, closedAddr, time.Second)
		if st.Alive || st.Reachable {
			t.Fatalf("expected stopped proxy, got %+v", st)
		}
		if st.IdleTimeout != "" || st.LastActivity != "" {
			t.Fatalf("stopped proxy reported stale idle metadata: timeout=%q last=%q", st.IdleTimeout, st.LastActivity)
		}

		// stopLocalProxy removes pidfile and .idle.json even when pidfile is absent or stale.
		if _, err := stopLocalProxy(pidPath); err != nil {
			t.Fatalf("stopLocalProxy: %v", err)
		}
		if _, err := os.Stat(idlePath); !os.IsNotExist(err) {
			t.Fatalf("expected %s removed by stopLocalProxy, err=%v", idlePath, err)
		}
	})

	t.Run("triggerIdleStop_removes_idle_file", func(t *testing.T) {
		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		idlePath := idleStatePath(pidPath)
		if err := os.WriteFile(pidPath, []byte("999999\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		writeIdleState(pidPath, 5*time.Minute, time.Now().UTC())

		origExecStop := idleExecuteStop
		idleExecuteStop = func(_ context.Context, _ *secreturl.SecretURL, _ stopOptions) stopResult {
			return stopResult{Stopped: true, HealthDown: true}
		}
		defer func() { idleExecuteStop = origExecStop }()

		sec, _ := secreturl.Parse("http://127.0.0.1:1/k/123/a.b.c.d/proxy")
		canceled := false
		triggerIdleStop(sec, pidPath, 5*time.Minute, time.Now().UTC(), nil, func() { canceled = true })
		if !canceled {
			t.Fatal("expected cancelServe to be invoked")
		}
		if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
			t.Fatalf("expected pidPath removed, err=%v", err)
		}
		if _, err := os.Stat(idlePath); !os.IsNotExist(err) {
			t.Fatalf("expected idlePath removed by triggerIdleStop, err=%v", err)
		}
	})
}

func TestServeArgsMatch(t *testing.T) {
	aliases := map[string]string{
		"kaggle/model-alpha": "model-alpha",
		"Alpha":              "model-alpha",
	}
	base := append([]string{"/usr/local/bin/kgrun"}, appendIdleServeArgs(buildServeArgs("127.0.0.1:18080", "model-alpha", aliases), 20*time.Minute, "/tmp/kgrun.pid")...)
	if !serveArgsMatch(base, "127.0.0.1:18080", "model-alpha", aliases, 20*time.Minute, "/tmp/kgrun.pid") {
		t.Fatalf("expected exact serve args to match: %q", base)
	}
	if serveArgsMatch(base, "127.0.0.1:18081", "model-alpha", aliases, 20*time.Minute, "/tmp/kgrun.pid") {
		t.Fatal("listen drift should not match")
	}
	if serveArgsMatch(base, "127.0.0.1:18080", "model-beta", aliases, 20*time.Minute, "/tmp/kgrun.pid") {
		t.Fatal("served model drift should not match")
	}
	if serveArgsMatch(base, "127.0.0.1:18080", "model-alpha", map[string]string{"other": "model-alpha"}, 20*time.Minute, "/tmp/kgrun.pid") {
		t.Fatal("alias drift should not match")
	}
	if serveArgsMatch(base, "127.0.0.1:18080", "model-alpha", aliases, 5*time.Minute, "/tmp/kgrun.pid") {
		t.Fatal("idle timeout drift should not match")
	}
	if serveArgsMatch(base, "127.0.0.1:18080", "model-alpha", aliases, 0, "/tmp/kgrun.pid") {
		t.Fatal("idle timeout 0 vs 20m should not match")
	}
}
