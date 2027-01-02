package jws_test

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

type fakeDetachedExec struct {
	mu        sync.Mutex
	scripts   []string
	ctxErrs   []error
	handler   func(script string) (string, error)
	polls     int
	chunkOffs []int64
	sawPad    bool
}

func (f *fakeDetachedExec) exec(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
	f.mu.Lock()
	f.scripts = append(f.scripts, script)
	f.ctxErrs = append(f.ctxErrs, ctx.Err())
	f.mu.Unlock()
	out, err := f.handler(script)
	if err != nil {
		return nil, err
	}
	return &jws.ExecResult{Stdout: out}, nil
}

func (f *fakeDetachedExec) joined() string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return strings.Join(f.scripts, "\n---\n")
}

func detTestClient(t *testing.T) *jws.Client {
	t.Helper()
	sec, err := secreturl.Parse("https://example.invalid" + testPath)
	if err != nil {
		t.Fatal(err)
	}
	return jws.New(sec, nil)
}

// statLine builds a /proc/<pid>/stat line whose comm contains a space, with
// pgrp == pid and the given starttime (field 22).
func detStatLine(pid int, start uint64) string {
	fields := []string{"S", "1", strconv.Itoa(pid), strconv.Itoa(pid), "0", "-1",
		"0", "0", "0", "0", "0", "0", "0", "0", "0", "20", "0", "1", "0",
		strconv.FormatUint(start, 10), "0", "0"}
	return fmt.Sprintf("%d (time out) %s\n", pid, strings.Join(fields, " "))
}

func parseTailHead(script string) (offPlus1, n int64) {
	// tail -c +<off+1> ... | head -c <n> ...
	i := strings.Index(script, "tail -c +")
	if i < 0 {
		return 0, 0
	}
	rest := script[i+len("tail -c +"):]
	if j := strings.IndexByte(rest, ' '); j >= 0 {
		offPlus1, _ = strconv.ParseInt(rest[:j], 10, 64)
	}
	k := strings.Index(script, "head -c ")
	if k >= 0 {
		rest2 := script[k+len("head -c "):]
		if j := strings.IndexByte(rest2, ' '); j >= 0 {
			rest2 = rest2[:j]
		}
		n, _ = strconv.ParseInt(strings.TrimSpace(rest2), 10, 64)
	}
	return offPlus1, n
}

func detChunkHandler(f *fakeDetachedExec, content []byte, rc int, statStart uint64) func(string) (string, error) {
	return func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "4242\n", nil
		case strings.Contains(script, "cat /proc/4242/stat"):
			return detStatLine(4242, statStart), nil
		case strings.Contains(script, "KGRUN_SIZE"):
			f.mu.Lock()
			f.polls++
			p := f.polls
			f.mu.Unlock()
			if p == 1 {
				return fmt.Sprintf("KGRUN_SIZE:%d\n", len(content)), nil
			}
			return fmt.Sprintf("KGRUN_RC:%d\nKGRUN_SIZE:%d\n", rc, len(content)), nil
		case strings.Contains(script, "tail -c +"):
			offPlus1, n := parseTailHead(script)
			off := offPlus1 - 1
			f.mu.Lock()
			f.chunkOffs = append(f.chunkOffs, off)
			f.mu.Unlock()
			if off >= int64(len(content)) {
				return "", nil
			}
			end := off + n
			if end > int64(len(content)) {
				end = int64(len(content))
			}
			enc := base64.URLEncoding.EncodeToString(content[off:end]) // padded
			if strings.HasSuffix(enc, "=") {
				f.mu.Lock()
				f.sawPad = true
				f.mu.Unlock()
			}
			return enc + "\n", nil
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
}

func TestRunDetachedChunkedDrainFinalDrain(t *testing.T) {
	content := []byte("hello detached world!")
	f := &fakeDetachedExec{}
	f.handler = detChunkHandler(f, content, 7, 111)
	c := detTestClient(t)
	res, err := c.RunDetached(context.Background(), "kernel-1", "echo hi", jws.DetachedOptions{
		RemoteTimeout: 90 * time.Second, JobID: "testjob", ChunkBytes: 4,
		PollInterval: time.Millisecond, Exec: f.exec,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.ExitCode != 7 || res.Output != string(content) || res.Bytes != int64(len(content)) {
		t.Fatalf("res=%+v", res)
	}
	joined := f.joined()
	if !strings.Contains(joined, "setsid") || !strings.Contains(joined, "timeout --foreground --kill-after=10s 90s") {
		t.Fatalf("launch missing setsid/timeout:\n%s", joined)
	}
	if !strings.Contains(joined, "job.rc.tmp") || !strings.Contains(joined, "mv ") {
		t.Fatalf("launch missing atomic rc mv:\n%s", joined)
	}
	if !f.sawPad {
		t.Fatal("expected at least one padded base64.URLEncoding chunk")
	}
	if len(f.chunkOffs) < 3 || f.chunkOffs[0] != 0 {
		t.Fatalf("chunk offsets=%v", f.chunkOffs)
	}
	for i := 1; i < len(f.chunkOffs); i++ {
		if f.chunkOffs[i] <= f.chunkOffs[i-1] {
			t.Fatalf("chunk offsets not increasing: %v", f.chunkOffs)
		}
	}
}

func TestRunDetachedRemoteTimeoutRequired(t *testing.T) {
	f := &fakeDetachedExec{handler: func(string) (string, error) { return "", nil }}
	c := detTestClient(t)
	for _, d := range []time.Duration{0, -time.Second} {
		_, err := c.RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{RemoteTimeout: d, Exec: f.exec})
		if err == nil || !strings.Contains(err.Error(), "RemoteTimeout") {
			t.Fatalf("dur=%v err=%v", d, err)
		}
	}
	if len(f.scripts) != 0 {
		t.Fatalf("exec called despite invalid timeout: %v", f.scripts)
	}
}

func TestRunDetachedScrubsSecretURL(t *testing.T) {
	content := []byte("see https://example.invalid" + testPath + " and /k/999/SECRETJWE/proxy end")
	f := &fakeDetachedExec{}
	f.handler = detChunkHandler(f, content, 0, 111)
	c := detTestClient(t)
	res, err := c.RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "scrubjob", ChunkBytes: 4096,
		PollInterval: time.Millisecond, Exec: f.exec,
	})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(res.Output, testJWE) || strings.Contains(res.Output, "SECRETJWE") {
		t.Fatalf("secret leaked in output: %q", res.Output)
	}
	if !strings.Contains(res.Output, "[REDACTED]") {
		t.Fatalf("expected redaction marker: %q", res.Output)
	}
}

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

func TestRunDetachedRejectsInvalidRemoteDir(t *testing.T) {
	f := &fakeDetachedExec{handler: func(string) (string, error) { return "", nil }}
	c := detTestClient(t)
	badDirs := []struct {
		name string
		dir  string
	}{
		{name: "nul", dir: "/tmp/job\x00dir"},
		{name: "newline", dir: "/tmp/job\ndir"},
		{name: "cr", dir: "/tmp/job\rdir"},
		{name: "tab", dir: "/tmp/job\tdir"},
		{name: "esc", dir: "/tmp/job\x1bdir"},
		{name: "del", dir: "/tmp/job\x7fdir"},
		{name: "whitespace", dir: "   "},
		{name: "relative", dir: "relative/jobdir"},
		{name: "flag-like", dir: "-rf"},
		{name: "dotdot-mid", dir: "/tmp/../etc/jobdir"},
		{name: "dotdot-end", dir: "/tmp/jobdir/.."},
	}
	for _, tc := range badDirs {
		t.Run(tc.name, func(t *testing.T) {
			_, err := c.RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
				RemoteTimeout: 30 * time.Second,
				RemoteDir:     tc.dir,
				Exec:          f.exec,
			})
			if err == nil {
				t.Fatalf("expected error for RemoteDir %q, got nil", tc.dir)
			}
		})
	}
	if len(f.scripts) != 0 {
		t.Fatalf("exec called despite invalid RemoteDir: %v", f.scripts)
	}
}

func TestRunDetachedLaunchScriptQuoting(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not available")
	}
	if _, err := exec.LookPath("setsid"); err != nil {
		t.Skip("setsid not available")
	}
	if _, err := exec.LookPath("timeout"); err != nil {
		t.Skip("timeout not available")
	}

	c := detTestClient(t)
	workDir := t.TempDir()

	cases := []struct {
		name      string
		dirSuffix func(canary string) string
	}{
		{
			name: "semicolon-canary",
			dirSuffix: func(canary string) string {
				return "jobdir;touch " + canary + ";#"
			},
		},
		{
			name: "spaces-singlequote-cmdsubst",
			dirSuffix: func(canary string) string {
				return "job dir's $(touch " + canary + ")"
			},
		},
		{
			name: "backtick-and-ampersand",
			dirSuffix: func(canary string) string {
				return "dir with 'quotes' & `touch " + canary + "`"
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			canary := filepath.Join(workDir, "canary-"+tc.name)
			injectedDir := filepath.Join(workDir, tc.dirSuffix(canary))

			localExec := func(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
				cmdCtx, cancel := context.WithTimeout(ctx, timeout)
				defer cancel()
				out, err := exec.CommandContext(cmdCtx, "bash", "-c", script).CombinedOutput()
				if err != nil {
					return nil, fmt.Errorf("bash failed: %w (out=%q)", err, string(out))
				}
				return &jws.ExecResult{Stdout: string(out)}, nil
			}

			res, err := c.RunDetached(context.Background(), "kernel-verify", "echo ok", jws.DetachedOptions{
				RemoteTimeout: 30 * time.Second,
				RemoteDir:     injectedDir,
				PollInterval:  20 * time.Millisecond,
				Exec:          localExec,
			})
			if err != nil {
				t.Fatalf("RunDetached(%q) failed: %v", injectedDir, err)
			}
			if res.ExitCode != 0 || res.Output != "ok\n" {
				t.Fatalf("unexpected result: %+v", res)
			}
			if _, err := os.Stat(canary); !errors.Is(err, os.ErrNotExist) {
				t.Fatalf("command injection occurred: canary %q exists (stat err=%v)", canary, err)
			}
		})
	}
}
