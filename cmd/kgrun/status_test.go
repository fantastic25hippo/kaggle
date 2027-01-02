package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net"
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

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func captureRunStatus(t *testing.T, args ...string) (int, statusReport) {
	t.Helper()
	origStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatalf("os.Pipe: %v", err)
	}
	os.Stdout = w
	outCh := make(chan []byte, 1)
	go func() {
		var buf bytes.Buffer
		_, _ = io.Copy(&buf, r)
		outCh <- buf.Bytes()
	}()

	fullArgs := append([]string{"kgrun", "status"}, args...)
	code := runStatus(fullArgs, args)

	_ = w.Close()
	os.Stdout = origStdout
	raw := <-outCh
	_ = r.Close()

	var rep statusReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("decode status JSON (%q): %v", string(raw), err)
	}
	return code, rep
}

func startFakeKgrunProcess(t *testing.T) int {
	t.Helper()
	cmd := exec.Command("bash", "-c", `printf "kgrun" > /proc/$$/comm; sleep 30; :`)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatalf("start fake kgrun process: %v", err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})
	deadline := time.Now().Add(2 * time.Second)
	for !isKgrunPID(pid) {
		if time.Now().After(deadline) {
			comm, _ := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
			t.Fatalf("process %d comm never became kgrun: %q", pid, strings.TrimSpace(string(comm)))
		}
		time.Sleep(10 * time.Millisecond)
	}
	return pid
}

func TestRunStatusDefaultPidfileUsesXDGRuntimeDir(t *testing.T) {
	runtimeDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", runtimeDir)
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("KGRUN_URL_FILE", "")

	pid := startFakeKgrunProcess(t)
	wantPath := filepath.Join(runtimeDir, "kgrun.pid")
	if err := os.WriteFile(wantPath, []byte(strconv.Itoa(pid)+"\n"), 0o600); err != nil {
		t.Fatalf("write pidfile: %v", err)
	}

	code, rep := captureRunStatus(t, "--json")
	if code != 1 {
		t.Fatalf("runStatus exit code = %d, want 1 (local proxy unhealthy or secret missing)", code)
	}
	if rep.LocalProxy.PIDFile != wantPath {
		t.Fatalf("local_proxy.pidfile = %q, want %q", rep.LocalProxy.PIDFile, wantPath)
	}
	if rep.LocalProxy.PID != pid {
		t.Fatalf("local_proxy.pid = %d, want %d", rep.LocalProxy.PID, pid)
	}
	if !rep.LocalProxy.Alive {
		t.Fatalf("local_proxy.alive = false, want true")
	}
}

func TestRunStatusDefaultPidfileFallsBackWhenXDGRuntimeDirUnset(t *testing.T) {
	t.Setenv("XDG_RUNTIME_DIR", "")
	if err := os.Unsetenv("XDG_RUNTIME_DIR"); err != nil {
		t.Fatalf("unset XDG_RUNTIME_DIR: %v", err)
	}
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("KGRUN_URL_FILE", "")

	code, rep := captureRunStatus(t, "--json")
	if code != 1 {
		t.Fatalf("runStatus exit code = %d, want 1 (local proxy unhealthy or secret missing)", code)
	}
	if rep.LocalProxy.PIDFile != "/tmp/kgrun.pid" {
		t.Fatalf("local_proxy.pidfile = %q, want %q", rep.LocalProxy.PIDFile, "/tmp/kgrun.pid")
	}
}

func TestRunStatusExplicitPidfileOverridesXDGRuntimeDir(t *testing.T) {
	runtimeDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", runtimeDir)
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("KGRUN_URL_FILE", "")

	if err := os.WriteFile(filepath.Join(runtimeDir, "kgrun.pid"), []byte("99999999\n"), 0o600); err != nil {
		t.Fatalf("write xdg pidfile: %v", err)
	}

	pid := startFakeKgrunProcess(t)
	explicitPath := filepath.Join(t.TempDir(), "custom.pid")
	if err := os.WriteFile(explicitPath, []byte(strconv.Itoa(pid)+"\n"), 0o600); err != nil {
		t.Fatalf("write explicit pidfile: %v", err)
	}

	code, rep := captureRunStatus(t, "--pidfile", explicitPath, "--json")
	if code != 1 {
		t.Fatalf("runStatus exit code = %d, want 1 (local proxy unhealthy or secret missing)", code)
	}
	if rep.LocalProxy.PIDFile != explicitPath {
		t.Fatalf("local_proxy.pidfile = %q, want %q", rep.LocalProxy.PIDFile, explicitPath)
	}
	if rep.LocalProxy.PID != pid {
		t.Fatalf("local_proxy.pid = %d, want %d", rep.LocalProxy.PID, pid)
	}
	if !rep.LocalProxy.Alive {
		t.Fatalf("local_proxy.alive = false, want true")
	}
}

func TestRunStatusNonKgrunPIDInXDGRuntimeDirReportsNotAlive(t *testing.T) {
	runtimeDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", runtimeDir)
	t.Setenv("KAGGLE_JUPYTER_URL", "")
	t.Setenv("KGRUN_URL_FILE", "")

	wantPath := filepath.Join(runtimeDir, "kgrun.pid")
	if err := os.WriteFile(wantPath, []byte(strconv.Itoa(os.Getpid())+"\n"), 0o600); err != nil {
		t.Fatalf("write pidfile: %v", err)
	}

	code, rep := captureRunStatus(t, "--json")
	if code != 1 {
		t.Fatalf("runStatus exit code = %d, want 1 (local proxy unhealthy or secret missing)", code)
	}
	if rep.LocalProxy.PIDFile != wantPath {
		t.Fatalf("local_proxy.pidfile = %q, want %q", rep.LocalProxy.PIDFile, wantPath)
	}
	if rep.LocalProxy.PID != 0 || rep.LocalProxy.Alive {
		t.Fatalf("non-kgrun pid reported pid=%d alive=%v, want pid=0 alive=false", rep.LocalProxy.PID, rep.LocalProxy.Alive)
	}
}

func startFakeKgrunProc(t *testing.T) int {
	t.Helper()
	cmd := exec.Command("bash", "-c", `printf "kgrun" > /proc/$$/comm; sleep 30; :`)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
	})
	deadline := time.Now().Add(2 * time.Second)
	for !isKgrunPID(pid) {
		if time.Now().After(deadline) {
			t.Fatalf("fake kgrun pid %d never matched isKgrunPID", pid)
		}
		time.Sleep(10 * time.Millisecond)
	}
	return pid
}

func captureStatusOutput(t *testing.T, args []string) (statusReport, int) {
	t.Helper()
	origStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	code := runStatus(append([]string{"kgrun", "status"}, args...), args)
	_ = w.Close()
	os.Stdout = origStdout
	raw, err := io.ReadAll(r)
	_ = r.Close()
	if err != nil {
		t.Fatal(err)
	}
	var rep statusReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("decode status JSON (%q): %v", string(raw), err)
	}
	return rep, code
}

func TestRunStatusUsesXDGRuntimeDirAndProbesHealthWithoutCreatingKernel(t *testing.T) {
	xdgDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", xdgDir)
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv(secreturl.EnvVar, "")

	pid := startFakeKgrunProc(t)
	pidPath := filepath.Join(xdgDir, "kgrun.pid")
	if err := os.WriteFile(pidPath, []byte(fmt.Sprintf("%d\n", pid)), 0o600); err != nil {
		t.Fatal(err)
	}

	var localHealthHits atomic.Int32
	localProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			localHealthHits.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer localProxy.Close()
	listenAddr := strings.TrimPrefix(localProxy.URL, "http://")

	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..STAT_IV_1.STAT_CT_2.STAT_TAG_3"
	secPath := "/k/88888888/" + jwe + "/proxy"
	var getKernels, postKernels atomic.Int32
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
			getKernels.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
		case r.Method == http.MethodPost && r.URL.Path == secPath+"/api/kernels":
			postKernels.Add(1)
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"id":"unexpected"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer remote.Close()

	sec, err := secreturl.Parse(remote.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := secreturl.SaveFile(filepath.Join(xdgDir, "kgrun.url"), sec); err != nil {
		t.Fatal(err)
	}

	rep, code := captureStatusOutput(t, []string{"--listen", listenAddr, "--timeout", "5s"})
	if code != 0 {
		t.Fatalf("expected exit 0, got %d (rep=%+v)", code, rep)
	}
	if rep.LocalProxy.PIDFile != pidPath || rep.LocalProxy.PID != pid || !rep.LocalProxy.Alive || !rep.LocalProxy.Reachable || rep.LocalProxy.HealthStatus != http.StatusOK {
		t.Fatalf("unexpected local_proxy: %+v", rep.LocalProxy)
	}
	if localHealthHits.Load() != 1 || getKernels.Load() != 1 || postKernels.Load() != 0 {
		t.Fatalf("counts health=%d get=%d post=%d, want 1/1/0", localHealthHits.Load(), getKernels.Load(), postKernels.Load())
	}
	if rep.RemoteKernelsCount != 0 || rep.RemoteErr != "" {
		t.Fatalf("unexpected remote fields: count=%d err=%q", rep.RemoteKernelsCount, rep.RemoteErr)
	}
}

func TestRunStatusFailureExitCodes(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..FAIL_IV_1.FAIL_CT_2.FAIL_TAG_3"
	secPath := "/k/77777777/" + jwe + "/proxy"

	// Closed loopback port to test connection refused reliably.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	closedAddr := ln.Addr().String()
	_ = ln.Close()

	liveProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer liveProxy.Close()
	liveAddr := strings.TrimPrefix(liveProxy.URL, "http://")

	t.Run("dead_pid", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte("999999\n"), 0o600)
		remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`[]`))
		}))
		defer remote.Close()
		sec, _ := secreturl.Parse(remote.URL + secPath)
		_ = secreturl.SaveFile(filepath.Join(xdg, "kgrun.url"), sec)

		rep, code := captureStatusOutput(t, []string{"--listen", liveAddr, "--timeout", "3s"})
		if code != 1 || rep.LocalProxy.Alive || !rep.LocalProxy.Reachable {
			t.Fatalf("expected code=1 alive=false reachable=true, got code=%d rep=%+v", code, rep)
		}
	})

	t.Run("listener_refused", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		pid := startFakeKgrunProc(t)
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte(fmt.Sprintf("%d\n", pid)), 0o600)
		remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`[]`))
		}))
		defer remote.Close()
		sec, _ := secreturl.Parse(remote.URL + secPath)
		_ = secreturl.SaveFile(filepath.Join(xdg, "kgrun.url"), sec)

		rep, code := captureStatusOutput(t, []string{"--listen", closedAddr, "--timeout", "3s"})
		if code != 1 || !rep.LocalProxy.Alive || rep.LocalProxy.Reachable {
			t.Fatalf("expected code=1 alive=true reachable=false, got code=%d rep=%+v", code, rep)
		}
	})

	t.Run("missing_secret", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		pid := startFakeKgrunProc(t)
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte(fmt.Sprintf("%d\n", pid)), 0o600)

		rep, code := captureStatusOutput(t, []string{"--listen", liveAddr, "--timeout", "3s"})
		if code != 1 || rep.RemoteErr == "" {
			t.Fatalf("expected code=1 with remote_error, got code=%d rep=%+v", code, rep)
		}
	})

	t.Run("kernel_list_error_scrubbed", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		pid := startFakeKgrunProc(t)
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte(fmt.Sprintf("%d\n", pid)), 0o600)
		remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
		}))
		defer remote.Close()
		sec, _ := secreturl.Parse(remote.URL + secPath)
		_ = secreturl.SaveFile(filepath.Join(xdg, "kgrun.url"), sec)

		rep, code := captureStatusOutput(t, []string{"--listen", liveAddr, "--timeout", "3s"})
		if code != 1 || rep.RemoteErr == "" {
			t.Fatalf("expected code=1 with remote_error, got code=%d rep=%+v", code, rep)
		}
		if strings.Contains(rep.RemoteErr, jwe) || strings.Contains(rep.RemoteErr, secPath) {
			t.Fatalf("secret leaked in remote_error: %q", rep.RemoteErr)
		}
	})

	t.Run("remote_status_exec_error_sets_remote_err_and_exits_1", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		pid := startFakeKgrunProc(t)
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte(fmt.Sprintf("%d\n", pid)), 0o600)
		remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels" {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`[{"id":"kid-err"}]`))
				return
			}
			// Fail WS upgrade for ExecShell in fetchRemoteStatus.
			w.WriteHeader(http.StatusBadGateway)
		}))
		defer remote.Close()
		sec, _ := secreturl.Parse(remote.URL + secPath)
		_ = secreturl.SaveFile(filepath.Join(xdg, "kgrun.url"), sec)

		rep, code := executeStatus(context.Background(), []string{"kgrun", "status"}, statusOptions{
			pidPath: filepath.Join(xdg, "kgrun.pid"),
			listen:  liveAddr,
			timeout: 3 * time.Second,
		})
		if code != 1 {
			t.Fatalf("expected exit code 1 on fetchRemoteStatus failure, got %d (rep=%+v)", code, rep)
		}
		if rep.RemoteKernelsCount != 1 {
			t.Fatalf("RemoteKernelsCount=%d, want 1", rep.RemoteKernelsCount)
		}
		if rep.RemoteErr == "" {
			t.Fatalf("expected non-empty rep.RemoteErr on fetchRemoteStatus failure, got rep=%+v", rep)
		}
		if strings.Contains(rep.RemoteErr, jwe) || strings.Contains(rep.RemoteErr, secPath) {
			t.Fatalf("secret leaked in remote_error: %q", rep.RemoteErr)
		}
	})
}

func TestProbeLocalProxyOmitsIdleMetadataWhenDead(t *testing.T) {
	dir := t.TempDir()
	pidPath := filepath.Join(dir, "kgrun.pid")
	if err := os.WriteFile(pidPath, []byte("999999\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	writeIdleState(pidPath, 20*time.Minute, time.Now())

	liveProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer liveProxy.Close()

	st := probeLocalProxy(context.Background(), pidPath, strings.TrimPrefix(liveProxy.URL, "http://"), 2*time.Second)
	if st.Alive {
		t.Fatalf("expected st.Alive=false for dead pid, got %+v", st)
	}
	if st.IdleTimeout != "" || st.LastActivity != "" {
		t.Fatalf("expected idle metadata omitted for dead proxy, got idle_timeout=%q last_activity=%q", st.IdleTimeout, st.LastActivity)
	}
}
