package main

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

func testProcStarttime(t *testing.T, pid int) string {
	t.Helper()
	cmd := exec.Command("bash", "-c", fmt.Sprintf(`sed 's/.*) //' /proc/%d/stat | awk '{print $20}'`, pid))
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("read starttime for pid %d: %v", pid, err)
	}
	return strings.TrimSpace(string(out))
}

func waitProcessGone(t *testing.T, cmd *exec.Cmd, pid int) {
	t.Helper()
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Process.Kill()
		t.Fatalf("process %d was not terminated", pid)
	}
	if err := syscall.Kill(pid, 0); err == nil {
		t.Fatalf("process %d still alive after stop script", pid)
	}
}

func TestStopRemoteScriptStarttimeHandlesCommWithSpaces(t *testing.T) {
	script := stopRemoteScript(remoteBootFile{
		PID: 111, PGID: 111, PIDStartTime: "99", CmdlineMatch: "srv",
		DmonPID: 222, DmonStart: "100",
	})
	if !strings.Contains(script, `sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null | awk '{print $20}'`) {
		t.Fatalf("stop script must parse starttime via sed/awk field 20:\n%s", script)
	}
	if strings.Contains(script, `awk '{print $22}'`) {
		t.Fatalf("stop script must not use raw awk field 22:\n%s", script)
	}
	if !strings.Contains(script, `rm -f /tmp/kgrun/state/dmon.pid`) {
		t.Fatalf("stop script must remove /tmp/kgrun/state/dmon.pid:\n%s", script)
	}

	cmd := exec.Command("bash", "-c", `printf "a b c" > /proc/$$/comm; sleep 30; :`)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Process.Kill()
	})
	deadline := time.Now().Add(2 * time.Second)
	for {
		comm, _ := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
		if strings.Contains(string(comm), "a b c") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("process comm did not contain spaces: %q", string(comm))
		}
		time.Sleep(10 * time.Millisecond)
	}
	st := testProcStarttime(t, pid)
	tmpPid := filepath.Join(t.TempDir(), "dmon.pid")
	if err := os.WriteFile(tmpPid, []byte("1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	stop := strings.ReplaceAll(stopRemoteScript(remoteBootFile{
		PID: pid, PGID: 0, PIDStartTime: st, CmdlineMatch: "",
	}), "/tmp/kgrun/state/dmon.pid", tmpPid)
	out, err := exec.Command("bash", "-c", stop).CombinedOutput()
	if err != nil {
		t.Fatalf("stop script failed: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "STOP_EC:0:2") {
		t.Fatalf("expected STOP_EC:0:2, got:\n%s", out)
	}
	if _, err := os.Stat(tmpPid); !os.IsNotExist(err) {
		t.Fatalf("dmon.pid was not removed on stop: %v", err)
	}
	waitProcessGone(t, cmd, pid)
}

func TestStopRemoteScriptKillsDmonAndReportsKilledDmon(t *testing.T) {
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() { _ = cmd.Process.Kill() })
	st := testProcStarttime(t, pid)
	stop := stopRemoteScript(remoteBootFile{DmonPID: pid, DmonStart: st})
	if !strings.Contains(stop, fmt.Sprintf("check_and_kill %d 0 '%s' '' 0; ec_d=$?", pid, st)) {
		t.Fatalf("stop script missing dmon starttime check:\n%s", stop)
	}
	stop = strings.ReplaceAll(stop, "/tmp/kgrun/state/dmon.pid", filepath.Join(t.TempDir(), "dmon.pid"))
	out, err := exec.Command("bash", "-c", stop).CombinedOutput()
	if err != nil {
		t.Fatalf("stop script failed: %v\n%s", err, out)
	}
	if !strings.Contains(string(out), "STOP_EC:2:0") {
		t.Fatalf("expected STOP_EC:2:0, got:\n%s", out)
	}
	waitProcessGone(t, cmd, pid)
}

func TestTightPollingIntervalsAndDeadlineClamp(t *testing.T) {
	if tightPollInterval != 10*time.Millisecond {
		t.Fatalf("tightPollInterval = %v, want 10ms", tightPollInterval)
	}
	if stopVRAMPollInterval != 50*time.Millisecond {
		t.Fatalf("stopVRAMPollInterval = %v, want 50ms", stopVRAMPollInterval)
	}
	start := time.Now()
	if sleepForPoll(start.Add(-time.Millisecond), stopVRAMPollInterval) {
		t.Fatalf("sleepForPoll must return false for expired deadline")
	}
	if elapsed := time.Since(start); elapsed > 100*time.Millisecond {
		t.Fatalf("expired deadline slept %v", elapsed)
	}
	start = time.Now()
	if !sleepForPoll(start.Add(20*time.Millisecond), 5*time.Second) {
		t.Fatalf("sleepForPoll must return true for future deadline")
	}
	if elapsed := time.Since(start); elapsed < 15*time.Millisecond || elapsed > 500*time.Millisecond {
		t.Fatalf("sleepForPoll did not clamp to remaining deadline: elapsed=%v", elapsed)
	}
}

func TestCmdKgrunFileLineBudget(t *testing.T) {
	for _, name := range []string{"commands.go", "up.go", "runlog.go", "main.go", "stop_verify.go"} {
		raw, err := os.ReadFile(name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		lines := strings.Count(strings.TrimRight(string(raw), "\n"), "\n") + 1
		if lines > 500 {
			t.Fatalf("%s has %d lines (max 500)", name, lines)
		}
	}
}
