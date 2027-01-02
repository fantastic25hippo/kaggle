package jws_test

import (
	"context"
	"errors"
	"fmt"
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

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

func TestRunDetachedCancelVerifiedPGIDKill(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	f := &fakeDetachedExec{}
	killCalls := 0
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "KGRUN_PID:4242\nKGRUN_START:555\n", nil
		case strings.Contains(script, "KGRUN_SIZE"):
			cancel()
			return "KGRUN_SIZE:0\n", nil
		case strings.Contains(script, "verify_proc"):
			f.mu.Lock()
			killCalls++
			f.mu.Unlock()
			return "KGRUN_KILL:KILLED\n", nil
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	c := detTestClient(t)
	res, err := c.RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "killjob", PollInterval: time.Hour,
		TermGrace: 120 * time.Millisecond, CleanupTimeout: 5 * time.Second, Exec: f.exec,
	})
	if err == nil || !strings.Contains(err.Error(), "context canceled") {
		t.Fatalf("err=%v res=%+v", err, res)
	}
	if strings.Contains(err.Error(), "cleanup:") {
		t.Fatalf("unexpected cleanup error: %v", err)
	}
	if killCalls != 1 {
		t.Fatalf("killCalls=%d, want 1", killCalls)
	}
	joined := f.joined()
	termIdx := strings.Index(joined, `kill -TERM -"$pid"`)
	killIdx := strings.Index(joined, `kill -KILL -"$pid"`)
	if termIdx < 0 || killIdx < 0 || killIdx < termIdx || !strings.Contains(joined, "pid=4242\nwant_st=555\n") {
		t.Fatalf("expected single verified TERM then KILL script for pid 4242 / start 555:\n%s", joined)
	}
	for i, s := range f.scripts {
		if strings.Contains(s, "verify_proc") && f.ctxErrs[i] != nil {
			t.Fatalf("kill call %d ran with cancelled ctx: %v", i, f.ctxErrs[i])
		}
	}
}

func TestRunDetachedCancelUnverifiedNoKill(t *testing.T) {
	t.Run("missing_starttime_no_remote_kill", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		f := &fakeDetachedExec{}
		f.handler = func(script string) (string, error) {
			switch {
			case strings.Contains(script, "setsid"):
				return "KGRUN_PID:4242\n", nil // no KGRUN_START
			case strings.Contains(script, "KGRUN_SIZE"):
				cancel()
				return "KGRUN_SIZE:0\n", nil
			}
			return "", fmt.Errorf("unexpected script: %s", script)
		}
		_, err := detTestClient(t).RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
			RemoteTimeout: time.Minute, JobID: "killjob", PollInterval: time.Hour,
			TermGrace: 120 * time.Millisecond, CleanupTimeout: 5 * time.Second, Exec: f.exec,
		})
		if err == nil {
			t.Fatal("expected unverified-kill refusal error")
		}
		if strings.Contains(f.joined(), "kill -") {
			t.Fatalf("kill sent despite missing starttime:\n%s", f.joined())
		}
		if !strings.Contains(err.Error(), "unverified") && !strings.Contains(err.Error(), "cleanup") {
			t.Fatalf("err should explain refusal: %v", err)
		}
	})

	t.Run("mismatched_starttime_pid_reuse_no_kill", func(t *testing.T) {
		// Spawn a real setsid process and write its PID into job.pid, but report a mismatched starttime (999999999).
		dir := t.TempDir()
		cmd := exec.Command("sleep", "30")
		cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		if err := cmd.Start(); err != nil {
			t.Fatal(err)
		}
		pid := cmd.Process.Pid
		t.Cleanup(func() {
			_ = syscall.Kill(-pid, syscall.SIGKILL)
			_ = cmd.Wait()
		})
		if err := os.WriteFile(filepath.Join(dir, "job.pid"), []byte(strconv.Itoa(pid)+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithCancel(context.Background())
		var killOut string
		f := &fakeDetachedExec{}
		f.handler = func(script string) (string, error) {
			switch {
			case strings.Contains(script, "setsid"):
				return fmt.Sprintf("KGRUN_PID:%d\nKGRUN_START:999999999\n", pid), nil
			case strings.Contains(script, "KGRUN_SIZE"):
				cancel()
				return "KGRUN_SIZE:0\n", nil
			case strings.Contains(script, "verify_proc"):
				out, err := exec.Command("bash", "-c", script).CombinedOutput()
				killOut = string(out)
				return string(out), err
			}
			return "", fmt.Errorf("unexpected script: %s", script)
		}
		_, err := detTestClient(t).RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
			RemoteTimeout: time.Minute, RemoteDir: dir, JobID: "reusejob", PollInterval: time.Hour,
			TermGrace: 120 * time.Millisecond, CleanupTimeout: 5 * time.Second, Exec: f.exec,
		})
		if err == nil || (!strings.Contains(err.Error(), "unverified") && !strings.Contains(err.Error(), "cleanup")) {
			t.Fatalf("expected unverified-kill refusal error, got %v (out=%q)", err, killOut)
		}
		if !strings.Contains(killOut, "KGRUN_KILL:UNVERIFIED") {
			t.Fatalf("expected KGRUN_KILL:UNVERIFIED, got %q", killOut)
		}
		if err := syscall.Kill(pid, 0); err != nil {
			t.Fatalf("unrelated process %d was killed despite starttime mismatch: %v", pid, err)
		}
	})
}

func TestRunDetachedCancelProbeErrorNoKill(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	f := &fakeDetachedExec{}
	killCalls := 0
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "KGRUN_PID:4242\nKGRUN_START:555\n", nil
		case strings.Contains(script, "KGRUN_SIZE"):
			cancel()
			return "KGRUN_SIZE:0\n", nil
		case strings.Contains(script, "verify_proc"):
			f.mu.Lock()
			killCalls++
			f.mu.Unlock()
			return "", errors.New("transport boom")
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	c := detTestClient(t)
	_, err := c.RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "killjob", PollInterval: time.Hour,
		TermGrace: 120 * time.Millisecond, CleanupTimeout: 5 * time.Second, Exec: f.exec,
	})
	if err == nil {
		t.Fatal("expected teardown transport failure to surface")
	}
	if !strings.Contains(err.Error(), "refusing blind KILL") || !strings.Contains(err.Error(), "transport boom") {
		t.Fatalf("cleanup error not surfaced in returned error: %v", err)
	}
	if killCalls != 1 {
		t.Fatalf("expected single teardown attempt without blind retry, got %d", killCalls)
	}
}

func TestRunDetachedCancelLatencyTermToKill(t *testing.T) {
	dir := t.TempDir()
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var totalExecs, teardownExecs atomic.Int32
	var launchedPID atomic.Int64
	var teardownOut string
	var mu sync.Mutex

	latencyExec := func(callCtx context.Context, _ string, script string, _ time.Duration) (*jws.ExecResult, error) {
		totalExecs.Add(1)
		time.Sleep(450 * time.Millisecond)
		if callCtx.Err() != nil {
			return nil, callCtx.Err()
		}
		cmd := exec.CommandContext(callCtx, "bash", "-c", script)
		out, err := cmd.CombinedOutput()
		if err != nil {
			return nil, fmt.Errorf("bash failed: %w: %s", err, string(out))
		}
		s := string(out)
		if strings.Contains(script, "setsid") {
			for _, line := range strings.Split(s, "\n") {
				if p, perr := strconv.Atoi(strings.TrimPrefix(strings.TrimSpace(line), "KGRUN_PID:")); strings.HasPrefix(strings.TrimSpace(line), "KGRUN_PID:") && perr == nil {
					launchedPID.Store(int64(p))
				}
			}
			// Wait until the detached job has installed its SIGTERM trap.
			deadline := time.Now().Add(time.Second)
			for time.Now().Before(deadline) {
				if b, rerr := os.ReadFile(filepath.Join(dir, "job.log")); rerr == nil && strings.Contains(string(b), "ready") {
					break
				}
				time.Sleep(10 * time.Millisecond)
			}
			cancel()
		} else if strings.Contains(script, "verify_proc") {
			teardownExecs.Add(1)
			mu.Lock()
			teardownOut = s
			mu.Unlock()
		}
		return &jws.ExecResult{Stdout: s}, nil
	}

	t.Cleanup(func() {
		if p := int(launchedPID.Load()); p > 0 {
			_ = syscall.Kill(-p, syscall.SIGKILL)
		}
	})

	start := time.Now()
	_, err := detTestClient(t).RunDetached(ctx, "k", "trap '' TERM; echo ready; while true; do sleep 1; done", jws.DetachedOptions{
		RemoteTimeout:  time.Minute,
		RemoteDir:      dir,
		JobID:          "latkill",
		PollInterval:   50 * time.Millisecond,
		TermGrace:      500 * time.Millisecond,
		CleanupTimeout: 5 * time.Second,
		Exec:           latencyExec,
	})
	elapsed := time.Since(start)

	if !errors.Is(err, context.Canceled) {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
	if strings.Contains(err.Error(), "cleanup:") {
		t.Fatalf("teardown returned error: %v", err)
	}
	if elapsed >= 5*time.Second {
		t.Fatalf("teardown exceeded 5s budget: %v", elapsed)
	}
	if got := totalExecs.Load(); got > 2 {
		t.Fatalf("total exec calls=%d, want <= 2", got)
	}
	if got := teardownExecs.Load(); got != 1 {
		t.Fatalf("teardown exec calls=%d, want 1", got)
	}
	mu.Lock()
	gotOut := teardownOut
	mu.Unlock()
	if !strings.Contains(gotOut, "KGRUN_KILL:KILLED") {
		t.Fatalf("expected TERM-to-KILL escalation (KGRUN_KILL:KILLED), got %q", gotOut)
	}
	pid := int(launchedPID.Load())
	if pid <= 0 {
		t.Fatalf("launched pid not captured")
	}
	deadline := time.Now().Add(time.Second)
	for time.Now().Before(deadline) {
		if syscall.Kill(pid, 0) != nil {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("SIGTERM-ignoring process %d still alive after teardown", pid)
}
