package supervisor

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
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
		if strings.Contains(script, "tail -c +") {
			// Extract offset from `tail -c +<N>` and cap by head -c <chunk>.
			var startOneBased int
			var chunk int
			_, _ = fmt.Sscanf(script[strings.Index(script, "tail -c +"):], "tail -c +%d \"$f\" | head -c %d", &startOneBased, &chunk)
			off := max(0, startOneBased-1)
			if off >= len(remoteContent) {
				return &jws.ExecResult{Stdout: "KGRUN_DATA:\n"}, nil
			}
			end := min(len(remoteContent), off+chunk)
			return &jws.ExecResult{
				Stdout: fmt.Sprintf("KGRUN_DATA:%s\n", encodeURLB64(remoteContent[off:end])),
			}, nil
		}
		if strings.Contains(script, "KGRUN_DATA:") {
			return &jws.ExecResult{
				Stdout: fmt.Sprintf("KGRUN_SIZE:%d\nKGRUN_DATA:%s\n", len(remoteContent), encodeURLB64(remoteContent)),
			}, nil
		}
		pollCount++
		if pollCount == 1 {
			remoteContent += "follow-1 secret_tok\nfollow-2 ok\n"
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
