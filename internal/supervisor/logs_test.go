package supervisor

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

type syncBuf struct {
	mu  sync.Mutex
	buf bytes.Buffer
}

func (b *syncBuf) Write(p []byte) (int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.Write(p)
}

func (b *syncBuf) String() string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.buf.String()
}

func encodeURLB64(s string) string {
	return base64.URLEncoding.EncodeToString([]byte(s))
}

func TestFetchEngineLogsOneShotTailStreamAndScrub(t *testing.T) {
	t.Parallel()
	stderrBody := "err-1\nerr-2 /k/12345/jwe-secret-token/proxy\nerr-3 ok\n"
	stdoutBody := "out-1\nout-2 ok\n"

	execFn := func(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
		if !strings.Contains(script, "[ -L ") {
			t.Fatalf("expected symlink guard in script: %s", script)
		}
		if strings.Contains(script, "engine.stderr.log") {
			return &jws.ExecResult{
				Stdout: fmt.Sprintf("KGRUN_SIZE:%d\nKGRUN_DATA:%s\n", len(stderrBody), encodeURLB64(stderrBody)),
			}, nil
		}
		if strings.Contains(script, "engine.stdout.log") {
			return &jws.ExecResult{
				Stdout: fmt.Sprintf("KGRUN_SIZE:%d\nKGRUN_DATA:%s\n", len(stdoutBody), encodeURLB64(stdoutBody)),
			}, nil
		}
		return &jws.ExecResult{Stdout: "KGRUN_ERR:missing\n"}, nil
	}

	var out bytes.Buffer
	err := FetchEngineLogs(context.Background(), nil, "k-1", LogOptions{
		Stream:    "stderr",
		TailLines: 2,
		TailSet:   true,
		MaxBytes:  4096,
		Exec:      execFn,
		Scrub:     func(s string) string { return strings.ReplaceAll(s, "jwe-secret-token", "[REDACTED]") },
	}, &out)
	if err != nil {
		t.Fatalf("FetchEngineLogs stderr failed: %v", err)
	}
	got := out.String()
	if strings.Contains(got, "err-1") || strings.Contains(got, "jwe-secret-token") {
		t.Fatalf("unexpected stderr tail output: %q", got)
	}
	if !strings.Contains(got, "err-2") || !strings.Contains(got, "[REDACTED]") || !strings.Contains(got, "err-3 ok") {
		t.Fatalf("missing expected lines in stderr output: %q", got)
	}

	// Test --stream both includes labels for both stderr and stdout.
	out.Reset()
	err = FetchEngineLogs(context.Background(), nil, "k-1", LogOptions{
		Stream:    "both",
		TailLines: 10,
		TailSet:   true,
		Exec:      execFn,
	}, &out)
	if err != nil {
		t.Fatalf("FetchEngineLogs both failed: %v", err)
	}
	if !strings.Contains(out.String(), "[stderr] err-3 ok") || !strings.Contains(out.String(), "[stdout] out-2 ok") {
		t.Fatalf("expected both stream labels, got %q", out.String())
	}
}

func TestFetchEngineLogsRefusesRemoteSymlinkAndMissing(t *testing.T) {
	t.Parallel()
	var out bytes.Buffer
	err := FetchEngineLogs(context.Background(), nil, "k-1", LogOptions{
		Exec: func(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
			return &jws.ExecResult{Stdout: "KGRUN_ERR:symlink\n"}, nil
		},
	}, &out)
	if err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected remote symlink error, got %v", err)
	}

	err = FetchEngineLogs(context.Background(), nil, "k-1", LogOptions{
		Exec: func(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
			return &jws.ExecResult{Stdout: "KGRUN_ERR:missing\n"}, nil
		},
	}, &out)
	if err == nil || !strings.Contains(err.Error(), "not found") {
		t.Fatalf("expected missing log error, got %v", err)
	}
}

func TestFetchEngineLogsFollowByteOffsetPollingAndCancel(t *testing.T) {
	t.Parallel()
	var mu sync.Mutex
	remoteContent := "boot-0\n"
	pollCount := 0

	execFn := func(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
		mu.Lock()
		defer mu.Unlock()
		if strings.Contains(script, "KGRUN_STREAM:") {
			pollCount++
			if pollCount == 1 {
				remoteContent += "follow-1 secret_tok\nfollow-2 ok\n"
			}
			var off, chunk int
			if i := strings.Index(script, "off="); i >= 0 {
				_, _ = fmt.Sscanf(script[i:], "off=%d;", &off)
			}
			if i := strings.Index(script, "head -c "); i >= 0 {
				_, _ = fmt.Sscanf(script[i:], "head -c %d", &chunk)
			}
			if len(remoteContent) < off {
				off = 0
			}
			var out strings.Builder
			fmt.Fprintf(&out, "KGRUN_STREAM:stderr\nKGRUN_SIZE:%d\n", len(remoteContent))
			if off < len(remoteContent) {
				end := min(len(remoteContent), off+chunk)
				fmt.Fprintf(&out, "KGRUN_DATA:%s\n", encodeURLB64(remoteContent[off:end]))
			}
			return &jws.ExecResult{Stdout: out.String()}, nil
		}
		if strings.Contains(script, "KGRUN_DATA:") {
			return &jws.ExecResult{
				Stdout: fmt.Sprintf("KGRUN_SIZE:%d\nKGRUN_DATA:%s\n", len(remoteContent), encodeURLB64(remoteContent)),
			}, nil
		}
		return &jws.ExecResult{Stdout: fmt.Sprintf("KGRUN_SIZE:%d\n", len(remoteContent))}, nil
	}

	ctx, cancel := context.WithCancel(context.Background())
	var out syncBuf
	done := make(chan error, 1)
	go func() {
		done <- FetchEngineLogs(ctx, nil, "k-1", LogOptions{
			TailLines:    10,
			TailSet:      true,
			MaxBytes:     16, // force multi-chunk bounded drain
			Follow:       true,
			PollInterval: 10 * time.Millisecond,
			Exec:         execFn,
			Scrub:        func(s string) string { return strings.ReplaceAll(s, "secret_tok", "[REDACTED]") },
		}, &out)
	}()

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && !strings.Contains(out.String(), "follow-2 ok") {
		time.Sleep(10 * time.Millisecond)
	}
	cancel()

	select {
	case err := <-done:
		if err != nil {
			t.Fatalf("expected clean exit on follow cancel, got %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for FetchEngineLogs follow cancel")
	}

	got := out.String()
	if !strings.Contains(got, "boot-0") || !strings.Contains(got, "follow-1 [REDACTED]") || !strings.Contains(got, "follow-2 ok") || strings.Contains(got, "secret_tok") {
		t.Fatalf("unexpected follow output: %q", got)
	}
}

func TestFetchEngineLogsSingleDialPerActivePollTick(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not available")
	}

	runBashExec := func(ctx context.Context, _ string, script string, _ time.Duration) (*jws.ExecResult, error) {
		cmd := exec.CommandContext(ctx, "bash", "-c", script)
		out, err := cmd.CombinedOutput()
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				return &jws.ExecResult{Stdout: string(out), ExitCode: ee.ExitCode()}, nil
			}
			return nil, err
		}
		return &jws.ExecResult{Stdout: string(out)}, nil
	}

	for _, stream := range []string{"stderr", "stdout", "both"} {
		t.Run(stream, func(t *testing.T) {
			baseDir := t.TempDir()
			stateDir := filepath.Join(baseDir, "state")
			if err := os.MkdirAll(stateDir, 0o755); err != nil {
				t.Fatal(err)
			}
			stderrPath := filepath.Join(stateDir, "engine.stderr.log")
			stdoutPath := filepath.Join(stateDir, "engine.stdout.log")
			if err := os.WriteFile(stderrPath, []byte("init-err\n"), 0o600); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(stdoutPath, []byte("init-out\n"), 0o600); err != nil {
				t.Fatal(err)
			}

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			var mu sync.Mutex
			pollExecs := 0
			appended := false

			execFn := func(callCtx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
				if strings.Contains(script, "KGRUN_STREAM:") {
					mu.Lock()
					pollExecs++
					if !appended {
						appended = true
						fErr, err := os.OpenFile(stderrPath, os.O_APPEND|os.O_WRONLY, 0o600)
						if err == nil {
							_, _ = fErr.WriteString("live-err secret_tok\n")
							_ = fErr.Close()
						}
						fOut, err := os.OpenFile(stdoutPath, os.O_APPEND|os.O_WRONLY, 0o600)
						if err == nil {
							_, _ = fOut.WriteString("live-out secret_tok\n")
							_ = fOut.Close()
						}
					}
					mu.Unlock()
				}
				res, err := runBashExec(callCtx, kernelID, script, timeout)
				if err == nil && strings.Contains(script, "KGRUN_STREAM:") {
					// Cancel immediately after the single active poll tick returns
					// so we verify exact 1-dial delivery for this tick.
					cancel()
				}
				return res, err
			}

			var out syncBuf
			err := FetchEngineLogs(ctx, nil, "k-1", LogOptions{
				RemoteDir:    baseDir,
				Stream:       stream,
				TailLines:    10,
				TailSet:      true,
				Follow:       true,
				PollInterval: 5 * time.Millisecond,
				Exec:         execFn,
				Scrub:        func(s string) string { return strings.ReplaceAll(s, "secret_tok", "[REDACTED]") },
			}, &out)
			if err != nil {
				t.Fatalf("FetchEngineLogs(%s) failed: %v", stream, err)
			}

			mu.Lock()
			gotPollExecs := pollExecs
			mu.Unlock()
			if gotPollExecs != 1 {
				t.Fatalf("stream=%s pollExecs=%d, want 1", stream, gotPollExecs)
			}

			got := out.String()
			if strings.Contains(got, "secret_tok") {
				t.Fatalf("secret leaked in stream=%s output: %q", stream, got)
			}
			switch stream {
			case "stderr":
				if !strings.Contains(got, "live-err [REDACTED]") {
					t.Fatalf("missing stderr line: %q", got)
				}
			case "stdout":
				if !strings.Contains(got, "live-out [REDACTED]") {
					t.Fatalf("missing stdout line: %q", got)
				}
			case "both":
				if !strings.Contains(got, "[stderr] live-err [REDACTED]") || !strings.Contains(got, "[stdout] live-out [REDACTED]") {
					t.Fatalf("missing prefixed lines for both: %q", got)
				}
			}
		})
	}

	t.Run("truncation_and_guards_in_combined_poll", func(t *testing.T) {
		baseDir := t.TempDir()
		stateDir := filepath.Join(baseDir, "state")
		if err := os.MkdirAll(stateDir, 0o755); err != nil {
			t.Fatal(err)
		}
		stderrPath := filepath.Join(stateDir, "engine.stderr.log")
		stdoutPath := filepath.Join(stateDir, "engine.stdout.log")
		if err := os.WriteFile(stderrPath, []byte("long-initial-line-before-truncate\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		// Leave stdout missing during follow to verify missing target does not break stderr.
		targets := []*remoteLogTarget{
			{label: "stderr", remotePath: stderrPath, offset: 34, pending: "stale-partial"},
			{label: "stdout", remotePath: stdoutPath, offset: 0},
		}
		// Truncate stderr to shorter content.
		if err := os.WriteFile(stderrPath, []byte("after-trunc\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		var out bytes.Buffer
		if err := pollRemoteTargets(context.Background(), runBashExec, "k-1", targets, 4096, time.Second, true, func(s string) string { return s }, &out); err != nil {
			t.Fatalf("pollRemoteTargets after truncation failed: %v", err)
		}
		if got := out.String(); got != "[stderr] after-trunc\n" {
			t.Fatalf("got %q, want %q", got, "[stderr] after-trunc\n")
		}
		if targets[0].offset != int64(len("after-trunc\n")) {
			t.Fatalf("offset=%d, want %d", targets[0].offset, len("after-trunc\n"))
		}

		// Symlink refusal during poll.
		_ = os.Remove(stderrPath)
		if err := os.Symlink("/etc/hosts", stderrPath); err != nil {
			t.Fatal(err)
		}
		if err := pollRemoteTargets(context.Background(), runBashExec, "k-1", targets, 4096, time.Second, true, func(s string) string { return s }, &out); err == nil || !strings.Contains(err.Error(), "symlink") {
			t.Fatalf("expected symlink error, got %v", err)
		}

		// Non-regular file refusal during poll.
		_ = os.Remove(stderrPath)
		if err := os.Mkdir(stderrPath, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := pollRemoteTargets(context.Background(), runBashExec, "k-1", targets, 4096, time.Second, true, func(s string) string { return s }, &out); err == nil || !strings.Contains(err.Error(), "non-regular") {
			t.Fatalf("expected non-regular error, got %v", err)
		}
	})
}
