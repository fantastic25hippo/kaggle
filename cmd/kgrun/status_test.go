package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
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
	if code != 0 {
		t.Fatalf("runStatus exit code = %d, want 0", code)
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
	if code != 0 {
		t.Fatalf("runStatus exit code = %d, want 0", code)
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
	if code != 0 {
		t.Fatalf("runStatus exit code = %d, want 0", code)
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
	if code != 0 {
		t.Fatalf("runStatus exit code = %d, want 0", code)
	}
	if rep.LocalProxy.PIDFile != wantPath {
		t.Fatalf("local_proxy.pidfile = %q, want %q", rep.LocalProxy.PIDFile, wantPath)
	}
	if rep.LocalProxy.PID != 0 || rep.LocalProxy.Alive {
		t.Fatalf("non-kgrun pid reported pid=%d alive=%v, want pid=0 alive=false", rep.LocalProxy.PID, rep.LocalProxy.Alive)
	}
}
