package jws_test

import (
	"bytes"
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

func TestRunDetachedCancelRealBashKillScript(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	dir := t.TempDir()
	var mu sync.Mutex
	var launchDials, killDials int
	var launchedPID int

	localExec := func(callCtx context.Context, _ string, script string, _ time.Duration) (*jws.ExecResult, error) {
		cmd := exec.CommandContext(callCtx, "bash", "-c", script)
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		err := cmd.Run()
		out := stdout.String()
		mu.Lock()
		switch {
		case strings.Contains(script, "setsid"):
			launchDials++
			for _, line := range strings.Split(out, "\n") {
				if strings.HasPrefix(line, "KGRUN_PID:") {
					launchedPID, _ = strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_PID:")))
				}
			}
		case strings.Contains(script, "KGRUN_SIZE"):
			cancel()
		case strings.Contains(script, "verify_proc"):
			killDials++
		}
		mu.Unlock()
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				return &jws.ExecResult{Stdout: out, Stderr: stderr.String(), ExitCode: ee.ExitCode()}, nil
			}
			return nil, err
		}
		return &jws.ExecResult{Stdout: out, Stderr: stderr.String()}, nil
	}

	c := detTestClient(t)
	_, err := c.RunDetached(ctx, "k", "sleep 30", jws.DetachedOptions{
		RemoteTimeout: 30 * time.Second, RemoteDir: dir, JobID: "realkill",
		PollInterval: time.Hour, TermGrace: 200 * time.Millisecond, CleanupTimeout: 5 * time.Second,
		Exec: localExec,
	})
	if err == nil || !strings.Contains(err.Error(), "context canceled") {
		t.Fatalf("expected context canceled without cleanup error, got: %v", err)
	}
	if launchDials != 1 || killDials != 1 {
		t.Fatalf("expected launchDials=1 killDials=1, got %d/%d", launchDials, killDials)
	}
	if launchedPID <= 0 {
		t.Fatalf("expected valid launched pid, got %d", launchedPID)
	}
	// Verify the setsid process group is actually gone.
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if err := syscall.Kill(-launchedPID, 0); err != nil {
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	_ = syscall.Kill(-launchedPID, syscall.SIGKILL)
	t.Fatalf("setsid process group %d still alive after single-dial killDetachedJob", launchedPID)
}

func TestRunDetachedNonContextAbortsInvokeTeardown(t *testing.T) {
	cases := []struct {
		name      string
		wantErr   string
		maxOutput int64
		handler   func(script string, pollCount *int) (string, error)
	}{
		{
			name:      "max_output_bytes_overflow",
			wantErr:   "detached output exceeds 4 bytes",
			maxOutput: 4,
			handler: func(script string, pollCount *int) (string, error) {
				switch {
				case strings.Contains(script, "KGRUN_SIZE"):
					return "KGRUN_SIZE:8\n", nil
				case strings.Contains(script, "tail -c +"):
					return "MTIzNDU2Nzg=\n", nil // "12345678"
				}
				return "", fmt.Errorf("unexpected script: %s", script)
			},
		},
		{
			name:    "log_shrink",
			wantErr: "shrank below offset",
			handler: func(script string, pollCount *int) (string, error) {
				switch {
				case strings.Contains(script, "KGRUN_SIZE"):
					*pollCount++
					if *pollCount == 1 {
						return "KGRUN_SIZE:4\n", nil
					}
					return "KGRUN_SIZE:2\n", nil
				case strings.Contains(script, "tail -c +"):
					return "MTIzNA==\n", nil // "1234"
				}
				return "", fmt.Errorf("unexpected script: %s", script)
			},
		},
		{
			name:    "empty_chunk",
			wantErr: "empty detached log chunk",
			handler: func(script string, pollCount *int) (string, error) {
				switch {
				case strings.Contains(script, "KGRUN_SIZE"):
					return "KGRUN_SIZE:4\n", nil
				case strings.Contains(script, "tail -c +"):
					return "\n", nil
				}
				return "", fmt.Errorf("unexpected script: %s", script)
			},
		},
		{
			name:    "chunk_decode_error",
			wantErr: "decode detached log chunk",
			handler: func(script string, pollCount *int) (string, error) {
				switch {
				case strings.Contains(script, "KGRUN_SIZE"):
					return "KGRUN_SIZE:4\n", nil
				case strings.Contains(script, "tail -c +"):
					return "!!!not-base64!!!\n", nil
				}
				return "", fmt.Errorf("unexpected script: %s", script)
			},
		},
		{
			name:    "bad_poll_marker",
			wantErr: "missing KGRUN_SIZE marker",
			handler: func(script string, pollCount *int) (string, error) {
				if strings.Contains(script, "KGRUN_SIZE") {
					return "GARBAGE_OUTPUT\n", nil
				}
				return "", fmt.Errorf("unexpected script: %s", script)
			},
		},
		{
			name:    "poll_failure",
			wantErr: "poll transport failure",
			handler: func(script string, pollCount *int) (string, error) {
				if strings.Contains(script, "KGRUN_SIZE") {
					return "", errors.New("poll transport failure")
				}
				return "", fmt.Errorf("unexpected script: %s", script)
			},
		},
	}

	for _, tc := range cases {
		for _, cleanupFails := range []bool{false, true} {
			suffix := "cleanup_ok"
			if cleanupFails {
				suffix = "cleanup_err"
			}
			t.Run(tc.name+"_"+suffix, func(t *testing.T) {
				var mu sync.Mutex
				var pollCount, killCalls int
				var killCtxErr error
				var killHasDeadline bool
				var killTimeout time.Duration

				execFn := func(callCtx context.Context, _ string, script string, timeout time.Duration) (*jws.ExecResult, error) {
					if strings.Contains(script, "setsid") {
						return &jws.ExecResult{Stdout: "KGRUN_PID:4242\nKGRUN_START:777\n"}, nil
					}
					if strings.Contains(script, "verify_proc") {
						mu.Lock()
						killCalls++
						killCtxErr = callCtx.Err()
						_, killHasDeadline = callCtx.Deadline()
						killTimeout = timeout
						mu.Unlock()
						if cleanupFails {
							return nil, errors.New("kill transport error")
						}
						return &jws.ExecResult{Stdout: "KGRUN_KILL:TERMED\n"}, nil
					}
					mu.Lock()
					out, err := tc.handler(script, &pollCount)
					mu.Unlock()
					if err != nil {
						return nil, err
					}
					return &jws.ExecResult{Stdout: out}, nil
				}

				opts := jws.DetachedOptions{
					RemoteTimeout:  time.Minute,
					JobID:          "abortjob",
					PollInterval:   time.Millisecond,
					ChunkBytes:     16,
					CleanupTimeout: 3 * time.Second,
					MaxOutputBytes: tc.maxOutput,
					Exec:           execFn,
				}
				_, err := detTestClient(t).RunDetached(context.Background(), "k", "echo hi", opts)
				if err == nil {
					t.Fatalf("expected error containing %q, got nil", tc.wantErr)
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("err=%q, want substring %q", err.Error(), tc.wantErr)
				}
				if killCalls != 1 {
					t.Fatalf("killCalls=%d, want 1", killCalls)
				}
				if killCtxErr != nil || !killHasDeadline || killTimeout != 3*time.Second {
					t.Fatalf("kill ctx check failed: err=%v hasDeadline=%v timeout=%v", killCtxErr, killHasDeadline, killTimeout)
				}
				if cleanupFails {
					if !strings.Contains(err.Error(), "cleanup:") || !strings.Contains(err.Error(), "kill transport error") {
						t.Fatalf("expected cleanup error appended, got %q", err.Error())
					}
				} else if strings.Contains(err.Error(), "cleanup:") {
					t.Fatalf("unexpected cleanup error: %q", err.Error())
				}
			})
		}
	}
}
