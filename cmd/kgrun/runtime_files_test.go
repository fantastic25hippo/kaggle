package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestDefaultRuntimeFileFallbackAndXDG(t *testing.T) {
	xdgDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", xdgDir)
	if got := defaultRuntimeFile("kgrun.pid"); got != filepath.Join(xdgDir, "kgrun.pid") {
		t.Fatalf("with XDG_RUNTIME_DIR: got %q, want %q", got, filepath.Join(xdgDir, "kgrun.pid"))
	}

	tmpBase := t.TempDir()
	t.Setenv("TMPDIR", tmpBase)
	t.Setenv("XDG_RUNTIME_DIR", "")
	if err := os.Unsetenv("XDG_RUNTIME_DIR"); err != nil {
		t.Fatalf("unset XDG_RUNTIME_DIR: %v", err)
	}
	wantDir := filepath.Join(tmpBase, fmt.Sprintf("kgrun-%d", os.Getuid()))
	if got := defaultRuntimeFile("kgrun.pid"); got != filepath.Join(wantDir, "kgrun.pid") {
		t.Fatalf("fallback pidfile: got %q, want %q", got, filepath.Join(wantDir, "kgrun.pid"))
	}
	if got := defaultRuntimeFile("kgrun.log"); got != filepath.Join(wantDir, "kgrun.log") {
		t.Fatalf("fallback log: got %q, want %q", got, filepath.Join(wantDir, "kgrun.log"))
	}
}

func TestEnsureAndVerifySafeRuntimeDir(t *testing.T) {
	t.Run("creates_0700_dir", func(t *testing.T) {
		base := t.TempDir()
		dir := filepath.Join(base, fmt.Sprintf("kgrun-%d", os.Getuid()))
		if err := ensureSafeRuntimeDir(dir); err != nil {
			t.Fatalf("ensureSafeRuntimeDir failed: %v", err)
		}
		fi, err := os.Lstat(dir)
		if err != nil {
			t.Fatalf("lstat: %v", err)
		}
		if !fi.IsDir() || fi.Mode().Perm()&0o077 != 0 {
			t.Fatalf("dir mode = %04o, want 0700 with no group/world bits", fi.Mode().Perm())
		}
	})

	t.Run("rejects_symlink_dir", func(t *testing.T) {
		base := t.TempDir()
		target := filepath.Join(base, "real")
		if err := os.Mkdir(target, 0o700); err != nil {
			t.Fatal(err)
		}
		link := filepath.Join(base, "link")
		if err := os.Symlink(target, link); err != nil {
			t.Fatal(err)
		}
		if err := ensureSafeRuntimeDir(link); err == nil || !strings.Contains(err.Error(), "symlink") {
			t.Fatalf("expected symlink rejection, got %v", err)
		}
	})

	t.Run("rejects_non_directory", func(t *testing.T) {
		base := t.TempDir()
		filePath := filepath.Join(base, "notadir")
		if err := os.WriteFile(filePath, []byte("x"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := ensureSafeRuntimeDir(filePath); err == nil || !strings.Contains(err.Error(), "non-directory") {
			t.Fatalf("expected non-directory rejection, got %v", err)
		}
	})

	t.Run("rejects_overly_permissive_dir", func(t *testing.T) {
		base := t.TempDir()
		dir := filepath.Join(base, "world")
		if err := os.Mkdir(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := ensureSafeRuntimeDir(dir); err == nil || !strings.Contains(err.Error(), "permissive") {
			t.Fatalf("expected permissive mode rejection, got %v", err)
		}
	})

	t.Run("missing_dir_returns_not_exist_on_verify", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "does-not-exist")
		err := verifySafeRuntimeDir(missing)
		if !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("verifySafeRuntimeDir(missing) = %v, want os.ErrNotExist", err)
		}
	})
}

func TestReadFileNoFollowOwnedValidation(t *testing.T) {
	dir := t.TempDir()

	t.Run("regular_file_succeeds", func(t *testing.T) {
		p := filepath.Join(dir, "ok.pid")
		if err := os.WriteFile(p, []byte("12345\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		got, err := readFileNoFollowOwned(p, maxRuntimeReadBytes)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if string(got) != "12345\n" {
			t.Fatalf("got %q, want %q", string(got), "12345\n")
		}
	})

	t.Run("missing_file_returns_not_exist", func(t *testing.T) {
		_, err := readFileNoFollowOwned(filepath.Join(dir, "missing.pid"), maxRuntimeReadBytes)
		if !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("got %v, want os.ErrNotExist", err)
		}
	})

	t.Run("symlink_rejected_with_eloop", func(t *testing.T) {
		target := filepath.Join(dir, "target.pid")
		if err := os.WriteFile(target, []byte("999\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		sym := filepath.Join(dir, "sym.pid")
		if err := os.Symlink(target, sym); err != nil {
			t.Fatal(err)
		}
		_, err := readFileNoFollowOwned(sym, maxRuntimeReadBytes)
		if err == nil || !errors.Is(err, syscall.ELOOP) {
			t.Fatalf("got %v, want wrapped syscall.ELOOP", err)
		}
	})

	t.Run("directory_rejected", func(t *testing.T) {
		sub := filepath.Join(dir, "subdir.pid")
		if err := os.Mkdir(sub, 0o700); err != nil {
			t.Fatal(err)
		}
		_, err := readFileNoFollowOwned(sub, maxRuntimeReadBytes)
		if err == nil || !strings.Contains(err.Error(), "non-regular") {
			t.Fatalf("got %v, want non-regular error", err)
		}
	})

	t.Run("fifo_rejected_without_blocking", func(t *testing.T) {
		fifo := filepath.Join(dir, "fifo.pid")
		if err := syscall.Mkfifo(fifo, 0o600); err != nil {
			t.Fatalf("mkfifo: %v", err)
		}
		done := make(chan error, 1)
		go func() {
			_, err := readFileNoFollowOwned(fifo, maxRuntimeReadBytes)
			done <- err
		}()
		select {
		case err := <-done:
			if err == nil || !strings.Contains(err.Error(), "non-regular") {
				t.Fatalf("got %v, want non-regular error", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("readFileNoFollowOwned blocked on FIFO")
		}
	})

	t.Run("oversized_file_rejected", func(t *testing.T) {
		p := filepath.Join(dir, "big.pid")
		if err := os.WriteFile(p, []byte(strings.Repeat("9", 128)), 0o600); err != nil {
			t.Fatal(err)
		}
		_, err := readFileNoFollowOwned(p, 64)
		if err == nil || !strings.Contains(err.Error(), "oversized") {
			t.Fatalf("got %v, want oversized error", err)
		}
	})

	t.Run("unsafe_fallback_dir_rejected", func(t *testing.T) {
		tmpBase := t.TempDir()
		t.Setenv("TMPDIR", tmpBase)
		fbDir := defaultRuntimeFallbackDir()
		if err := os.Mkdir(fbDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.Chmod(fbDir, 0o755); err != nil {
			t.Fatal(err)
		}
		p := filepath.Join(fbDir, "kgrun.pid")
		if err := os.WriteFile(p, []byte("12345\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := readFileNoFollowOwned(p, maxRuntimeReadBytes); err == nil || !strings.Contains(err.Error(), "permissive") {
			t.Fatalf("expected permissive fallback dir error, got %v", err)
		}
	})
}

func TestStatusAndStopRejectSymlinkAndNonRegularPidfiles(t *testing.T) {
	t.Setenv("XDG_RUNTIME_DIR", "")
	if err := os.Unsetenv("XDG_RUNTIME_DIR"); err != nil {
		t.Fatalf("unset XDG_RUNTIME_DIR: %v", err)
	}
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("KGRUN_URL_FILE", "")

	// Closed loopback port so status health probe fails immediately.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	closedAddr := ln.Addr().String()
	_ = ln.Close()

	// Live health server to also verify status surfaces pidfile error and alive=false.
	liveSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer liveSrv.Close()
	liveAddr := strings.TrimPrefix(liveSrv.URL, "http://")

	dir := t.TempDir()
	victimPID := startFakeKgrunProcess(t)
	victimPidFile := filepath.Join(dir, "victim.pid")
	if err := os.WriteFile(victimPidFile, []byte(strconv.Itoa(victimPID)+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	symlinkPid := filepath.Join(dir, "planted.pid")
	if err := os.Symlink(victimPidFile, symlinkPid); err != nil {
		t.Fatal(err)
	}

	fifoPid := filepath.Join(dir, "fifo.pid")
	if err := syscall.Mkfifo(fifoPid, 0o600); err != nil {
		t.Fatalf("mkfifo: %v", err)
	}

	dirPid := filepath.Join(dir, "dir.pid")
	if err := os.Mkdir(dirPid, 0o700); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name    string
		pidPath string
	}{
		{name: "symlink", pidPath: symlinkPid},
		{name: "fifo", pidPath: fifoPid},
		{name: "directory", pidPath: dirPid},
	}

	for _, tc := range cases {
		t.Run("status_"+tc.name, func(t *testing.T) {
			code, rep := captureRunStatus(t, "--pidfile", tc.pidPath, "--listen", closedAddr, "--timeout", "1s", "--json")
			if code != 1 {
				t.Fatalf("expected exit 1, got %d", code)
			}
			if rep.LocalProxy.Alive || rep.LocalProxy.PID != 0 {
				t.Fatalf("expected alive=false pid=0 for %s pidfile, got %+v", tc.name, rep.LocalProxy)
			}
			st := probeLocalProxy(context.Background(), tc.pidPath, liveAddr, time.Second)
			if st.Alive || st.PID != 0 || st.Error == "" {
				t.Fatalf("probeLocalProxy(%s) = %+v, want alive=false pid=0 non-empty error", tc.name, st)
			}
		})

		t.Run("stop_"+tc.name, func(t *testing.T) {
			stopped, err := stopLocalProxy(tc.pidPath)
			if stopped || err == nil {
				t.Fatalf("stopLocalProxy(%s) = (%v, %v), want (false, non-nil error)", tc.name, stopped, err)
			}
			// Victim kgrun process must remain alive.
			if err := syscall.Kill(victimPID, 0); err != nil {
				t.Fatalf("victim pid %d was killed by stopLocalProxy(%s): %v", victimPID, tc.name, err)
			}
			// Planted pidfile must not be unlinked.
			if _, lerr := os.Lstat(tc.pidPath); lerr != nil {
				t.Fatalf("planted pidfile %s was removed or inaccessible: %v", tc.pidPath, lerr)
			}
		})
	}
}

func TestReadIdleStateRejectsSymlink(t *testing.T) {
	dir := t.TempDir()
	realIdle := filepath.Join(dir, "real.idle.json")
	if err := os.WriteFile(realIdle, []byte(`{"idle_timeout":"10m","last_activity":"2027-01-02T00:00:00Z"}`+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	pidPath := filepath.Join(dir, "kgrun.pid")
	if err := os.Symlink(realIdle, idleStatePath(pidPath)); err != nil {
		t.Fatal(err)
	}
	if st, ok := readIdleState(pidPath); ok {
		t.Fatalf("readIdleState followed symlink and returned %+v", st)
	}
}
