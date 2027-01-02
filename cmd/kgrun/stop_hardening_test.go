package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func waitForZombie(t *testing.T, pid int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		stat, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
		if err == nil {
			if idx := bytes.LastIndex(stat, []byte(") ")); idx >= 0 && idx+2 < len(stat) && stat[idx+2] == 'Z' {
				return
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("pid %d never entered zombie (Z) state", pid)
}

func TestStopAtomicScriptTreatsZombieAsAbsent(t *testing.T) {
	cmd := exec.Command("bash", "-c", "exit 0")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() { _ = cmd.Wait() })
	waitForZombie(t, pid)

	// Confirm the zombie has empty cmdline (the exact condition that previously triggered RefusedMismatch).
	if cl, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid)); err == nil && len(cl) != 0 {
		t.Fatalf("expected empty cmdline for zombie %d, got %q", pid, string(cl))
	}

	opts := stopOptions{vramTimeout: 100 * time.Millisecond, baselineMiB: 256, allowEmptyVRAM: true}
	out, nonce := runStopAtomicRealBash(t, stopTestBoot{
		PID:              pid,
		PGID:             pid,
		PIDStartTime:     "12345",
		CmdlineMatch:     "llama-server",
		DmonPID:          pid,
		DmonStart:        "12345",
		DmonCmdlineMatch: "nvidia-smi",
	}, filepath.Join(t.TempDir(), "dmon.pid"))
	ke, kd, refused, pidAbsent, _, _ := parseStopAtomicOutput(out, nonce, opts)
	if ke || kd || refused || !pidAbsent {
		t.Fatalf("zombie should be treated as absent (STOP_EC:2:2), got ke=%v kd=%v refused=%v pidAbsent=%v\n%s", ke, kd, refused, pidAbsent, out)
	}
}

func TestStopAtomicScriptVRAMWallClockDeadline(t *testing.T) {
	fakeBin := t.TempDir()
	countFile := filepath.Join(fakeBin, "calls.txt")
	fakeSMI := filepath.Join(fakeBin, "nvidia-smi")
	scriptBody := fmt.Sprintf("#!/usr/bin/env bash\necho 1 >> %q\nsleep 0.12\necho 4096\necho 4096\n", countFile)
	if err := os.WriteFile(fakeSMI, []byte(scriptBody), 0o700); err != nil {
		t.Fatal(err)
	}

	// Keep a live process with mismatched starttime so check_and_kill returns 3 immediately
	// (pid_absent=0, no 1s kill sleep), isolating the remote VRAM polling loop timing.
	sleeper := exec.Command("sleep", "30")
	if err := sleeper.Start(); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = sleeper.Process.Kill()
		_ = sleeper.Wait()
	})

	bootJSON, _ := json.Marshal(stopTestBoot{
		PID:          sleeper.Process.Pid,
		PGID:         sleeper.Process.Pid,
		PIDStartTime: "999999999",
		CmdlineMatch: "sleep",
	})
	dir := t.TempDir()
	bootPath := filepath.Join(dir, "boot.json")
	if err := os.WriteFile(bootPath, bootJSON, 0o600); err != nil {
		t.Fatal(err)
	}

	opts := stopOptions{vramTimeout: 300 * time.Millisecond, baselineMiB: 256}
	nonce := "deadbeef03"
	script := strings.ReplaceAll(stopAtomicScript(opts, nonce), "/tmp/kgrun/state/boot.json", bootPath)
	script = strings.ReplaceAll(script, "/tmp/kgrun/state/dmon.pid", filepath.Join(dir, "dmon.pid"))

	cmd := exec.Command("bash", "-c", script)
	cmd.Env = append(os.Environ(), "PATH="+fakeBin+":"+os.Getenv("PATH"))
	start := time.Now()
	out, err := cmd.CombinedOutput()
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("stopAtomicScript failed: %v\n%s", err, out)
	}

	rawCalls, err := os.ReadFile(countFile)
	if err != nil {
		t.Fatalf("read fake nvidia-smi calls: %v", err)
	}
	calls := len(strings.Split(strings.TrimSpace(string(rawCalls)), "\n"))
	if calls < 1 || calls > 3 {
		t.Fatalf("expected 1..3 nvidia-smi calls within 300ms wall-clock budget, got %d (elapsed=%v)", calls, elapsed)
	}
	if elapsed > 800*time.Millisecond {
		t.Fatalf("VRAM polling exceeded wall-clock deadline: elapsed=%v calls=%d", elapsed, calls)
	}
	_, _, _, _, vram, vramOK := parseStopAtomicOutput(string(out), nonce, opts)
	if vramOK || len(vram) != 2 || vram[0] != 4096 {
		t.Fatalf("expected vramOK=false vram=[4096 4096], got vramOK=%v vram=%v", vramOK, vram)
	}
}

func TestExecuteStopBreaksHealthLoopWhenVRAMNotOK(t *testing.T) {
	sec, _, _, dials, _, healths := mockStopServer(t, mockStopCfg{
		bootJSON:   `{"pid":777,"dmon_pid":888}`,
		stopEC:     "STOP_EC:0:0\n",
		vramOut:    "8192\n8192\n",
		healthCode: http.StatusBadGateway,
	})
	start := time.Now()
	res := executeStop(context.Background(), sec, stopOptions{
		keepKernel:  true,
		timeout:     5 * time.Second,
		vramTimeout: 3 * time.Second,
		baselineMiB: 256,
		pidPath:     filepath.Join(t.TempDir(), "kgrun.pid"),
	})
	if elapsed := time.Since(start); elapsed > 1*time.Second {
		t.Fatalf("executeStop spun on health loop when vramOK=false: elapsed=%v healths=%d", elapsed, healths.Load())
	}
	if dials.Load() != 1 || healths.Load() != 1 {
		t.Fatalf("expected dials=1 healths=1, got dials=%d healths=%d", dials.Load(), healths.Load())
	}
	if !res.HealthDown || res.Stopped || res.Error == "" {
		t.Fatalf("expected HealthDown=true Stopped=false with error, got %+v", res)
	}
}

func TestExecuteStopPropagatesStopLocalProxyError(t *testing.T) {
	sec, _, _, delCalls, shutCalls := mockTeardownServer(t, mockTeardownCfg{kernels: []string{"k-1"}})
	// Point pidPath at a directory so os.ReadFile returns an error.
	badPidPath := t.TempDir()
	res := executeStop(context.Background(), sec, stopOptions{
		timeout:     5 * time.Second,
		vramTimeout: 5 * time.Second,
		baselineMiB: 256,
		pidPath:     badPidPath,
	})
	if delCalls.Load() != 1 || shutCalls.Load() != 1 {
		t.Fatalf("expected remote teardown to still complete, got del=%d shut=%d", delCalls.Load(), shutCalls.Load())
	}
	if res.Stopped || res.StoppedProxy || res.Error == "" {
		t.Fatalf("expected Stopped=false StoppedProxy=false with recorded proxy error, got %+v", res)
	}
}

func TestStopLocalProxyGraceWindowCleanupAndSignalErrors(t *testing.T) {
	if localProxyTermGrace <= 5*time.Second {
		t.Fatalf("localProxyTermGrace = %v, must exceed 5s HTTP shutdown window", localProxyTermGrace)
	}

	t.Run("waits_beyond_5s_and_removes_idle_file", func(t *testing.T) {
		cmd := exec.Command("bash", "-c", `printf "kgrun" > /proc/$$/comm; trap 'sleep 5.2; exit 0' TERM; while true; do sleep 0.1; done`)
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		pid := cmd.Process.Pid
		waitCh := make(chan error, 1)
		go func() { waitCh <- cmd.Wait() }()
		t.Cleanup(func() {
			_ = cmd.Process.Kill()
		})
		deadline := time.Now().Add(2 * time.Second)
		for !isKgrunPID(pid) {
			if time.Now().After(deadline) {
				t.Fatalf("fake kgrun pid %d never matched isKgrunPID", pid)
			}
			time.Sleep(10 * time.Millisecond)
		}

		pidPath := filepath.Join(t.TempDir(), "kgrun.pid")
		if err := os.WriteFile(pidPath, []byte(strconv.Itoa(pid)+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		writeIdleState(pidPath, 20*time.Minute, time.Now())

		start := time.Now()
		stopped, err := stopLocalProxy(pidPath)
		elapsed := time.Since(start)
		if err != nil || !stopped {
			t.Fatalf("stopLocalProxy = (%v, %v), want (true, nil)", stopped, err)
		}
		if elapsed < 5*time.Second {
			t.Fatalf("stopLocalProxy returned too early (%v), expected graceful wait > 5s", elapsed)
		}
		select {
		case werr := <-waitCh:
			if werr != nil {
				t.Fatalf("expected graceful exit 0 after SIGTERM (not SIGKILL), got %v", werr)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for fake kgrun process exit")
		}
		if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
			t.Fatalf("expected pidfile removed, err=%v", err)
		}
		if _, err := os.Stat(idleStatePath(pidPath)); !os.IsNotExist(err) {
			t.Fatalf("expected idle state file removed, err=%v", err)
		}
	})

	t.Run("returns_signal_error_cleanly", func(t *testing.T) {
		pid := startFakeKgrunProcess(t)
		pidPath := filepath.Join(t.TempDir(), "kgrun.pid")
		if err := os.WriteFile(pidPath, []byte(strconv.Itoa(pid)+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		origSignal := signalProcess
		signalProcess = func(gotPID int, sig syscall.Signal) error {
			if gotPID == pid && sig == syscall.SIGTERM {
				return syscall.EPERM
			}
			return origSignal(gotPID, sig)
		}
		defer func() { signalProcess = origSignal }()

		stopped, err := stopLocalProxy(pidPath)
		if stopped || !errors.Is(err, syscall.EPERM) {
			t.Fatalf("stopLocalProxy = (%v, %v), want (false, EPERM)", stopped, err)
		}
		if _, statErr := os.Stat(pidPath); statErr != nil {
			t.Fatalf("pidfile should remain on signal failure, err=%v", statErr)
		}
	})
}

func TestTriggerIdleStopCancelsOnParentContextAndRemovesIdleFile(t *testing.T) {
	pidPath := filepath.Join(t.TempDir(), "kgrun.pid")
	if err := os.WriteFile(pidPath, []byte("99999\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	writeIdleState(pidPath, 5*time.Minute, time.Now())

	var sawCanceled atomic.Bool
	origExecStop := idleExecuteStop
	idleExecuteStop = func(ctx context.Context, _ *secreturl.SecretURL, _ stopOptions) stopResult {
		<-ctx.Done()
		sawCanceled.Store(true)
		return stopResult{Error: ctx.Err().Error()}
	}
	defer func() { idleExecuteStop = origExecStop }()

	parentCtx, cancelParent := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		triggerIdleStop(parentCtx, nil, pidPath, 5*time.Minute, time.Now(), nil, nil)
	}()

	time.Sleep(30 * time.Millisecond)
	cancelParent()

	select {
	case <-done:
	case <-time.After(1 * time.Second):
		t.Fatal("triggerIdleStop did not cancel promptly when parent context canceled")
	}
	if !sawCanceled.Load() {
		t.Fatal("expected idleExecuteStop context to be canceled")
	}
	if _, err := os.Stat(pidPath); !os.IsNotExist(err) {
		t.Fatalf("expected pidfile removed, err=%v", err)
	}
	if _, err := os.Stat(idleStatePath(pidPath)); !os.IsNotExist(err) {
		t.Fatalf("expected idle state file removed, err=%v", err)
	}
}

func TestIdleStateAtomicWriteConcurrencyAndProbeLocalProxy(t *testing.T) {
	t.Run("concurrent_write_and_read_never_sees_partial_json", func(t *testing.T) {
		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		base := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
		writeIdleState(pidPath, 20*time.Minute, base)

		done := make(chan struct{})
		var badReads atomic.Int64
		var totalReads atomic.Int64
		var wg sync.WaitGroup
		for range 4 {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					select {
					case <-done:
						return
					default:
						st, ok := readIdleState(pidPath)
						totalReads.Add(1)
						if !ok || st.IdleTimeout != "20m0s" || st.LastActivity == "" {
							badReads.Add(1)
						}
					}
				}
			}()
		}

		for i := range 200 {
			writeIdleState(pidPath, 20*time.Minute, base.Add(time.Duration(i)*time.Second))
		}
		close(done)
		wg.Wait()

		if badReads.Load() != 0 {
			t.Fatalf("observed %d partial/failed reads out of %d concurrent reads", badReads.Load(), totalReads.Load())
		}
		fi, err := os.Lstat(idleStatePath(pidPath))
		if err != nil {
			t.Fatal(err)
		}
		if fi.Mode().Perm() != 0o600 {
			t.Fatalf("idle file mode = %o, want 0600", fi.Mode().Perm())
		}
		entries, err := os.ReadDir(dir)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range entries {
			if strings.Contains(e.Name(), ".tmp-") {
				t.Fatalf("leaked temp file: %s", e.Name())
			}
		}
	})

	t.Run("refuses_symlink", func(t *testing.T) {
		dir := t.TempDir()
		target := filepath.Join(dir, "target.txt")
		if err := os.WriteFile(target, []byte("keep"), 0o600); err != nil {
			t.Fatal(err)
		}
		pidPath := filepath.Join(dir, "kgrun.pid")
		if err := os.Symlink(target, idleStatePath(pidPath)); err != nil {
			t.Fatal(err)
		}
		if err := writeFileAtomicNoFollow(idleStatePath(pidPath), []byte("{}\n"), 0o600); err == nil {
			t.Fatal("expected symlink refusal error")
		}
		if _, ok := readIdleState(pidPath); ok {
			t.Fatal("expected readIdleState to refuse symlink")
		}
	})

	t.Run("probeLocalProxy_omits_idle_fields_when_stopped", func(t *testing.T) {
		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		if err := os.WriteFile(pidPath, []byte("99999999\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		writeIdleState(pidPath, 20*time.Minute, time.Now())

		st := probeLocalProxy(context.Background(), pidPath, "127.0.0.1:1", 100*time.Millisecond)
		if st.Alive {
			t.Fatalf("expected Alive=false for dead pid, got %+v", st)
		}
		if st.IdleTimeout != "" || st.LastActivity != "" {
			t.Fatalf("expected idle metadata omitted when proxy is dead, got idle_timeout=%q last_activity=%q", st.IdleTimeout, st.LastActivity)
		}

		pid := startFakeKgrunProcess(t)
		if err := os.WriteFile(pidPath, []byte(strconv.Itoa(pid)+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		stAlive := probeLocalProxy(context.Background(), pidPath, "127.0.0.1:1", 100*time.Millisecond)
		if !stAlive.Alive || stAlive.IdleTimeout != "20m0s" || stAlive.LastActivity == "" {
			t.Fatalf("expected Alive=true with idle metadata for live proxy, got %+v", stAlive)
		}
	})
}
