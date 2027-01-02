package jws_test

import (
	"context"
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

func TestRunDetachedSingleDialPerActivePollTick(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not available")
	}

	t.Run("within_chunk_bytes_uses_one_exec_per_tick", func(t *testing.T) {
		dir := t.TempDir()
		logPath := filepath.Join(dir, "job.log")
		rcPath := filepath.Join(dir, "job.rc")

		var mu sync.Mutex
		var pollCalls, chunkOnlyCalls int

		execFn := func(ctx context.Context, _ string, script string, _ time.Duration) (*jws.ExecResult, error) {
			if strings.Contains(script, "setsid") {
				if err := os.WriteFile(logPath, []byte("tick1-line "+testPath+"\n"), 0o600); err != nil {
					return nil, err
				}
				return &jws.ExecResult{Stdout: "KGRUN_PID:4242\nKGRUN_START:111\n"}, nil
			}
			mu.Lock()
			if strings.Contains(script, "KGRUN_SIZE") {
				pollCalls++
				p := pollCalls
				mu.Unlock()
				if p == 2 {
					f, err := os.OpenFile(logPath, os.O_APPEND|os.O_WRONLY, 0o600)
					if err != nil {
						return nil, err
					}
					_, _ = f.WriteString("tick2-line done\n")
					_ = f.Close()
					if err := os.WriteFile(rcPath, []byte("0\n"), 0o600); err != nil {
						return nil, err
					}
				}
			} else {
				chunkOnlyCalls++
				mu.Unlock()
			}
			out, err := exec.CommandContext(ctx, "bash", "-c", script).CombinedOutput()
			if err != nil {
				return nil, fmt.Errorf("bash failed: %w (out=%q)", err, string(out))
			}
			return &jws.ExecResult{Stdout: string(out)}, nil
		}

		var streamed []string
		res, err := detTestClient(t).RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
			RemoteTimeout: time.Minute,
			RemoteDir:     dir,
			JobID:         "singledial",
			ChunkBytes:    4096,
			PollInterval:  time.Millisecond,
			Exec:          execFn,
			OnChunk:       func(chunk string) { streamed = append(streamed, chunk) },
		})
		if err != nil {
			t.Fatal(err)
		}
		if pollCalls != 2 {
			t.Fatalf("pollCalls=%d, want 2", pollCalls)
		}
		if chunkOnlyCalls != 0 {
			t.Fatalf("expected 0 separate chunk Exec calls when output fits in ChunkBytes, got %d", chunkOnlyCalls)
		}
		if strings.Contains(res.Output, testJWE) || !strings.Contains(res.Output, "[REDACTED]") {
			t.Fatalf("expected scrubbed output, got %q", res.Output)
		}
		if !strings.Contains(res.Output, "tick1-line") || !strings.Contains(res.Output, "tick2-line done") {
			t.Fatalf("missing expected lines in output: %q", res.Output)
		}
		if strings.Join(streamed, "") != res.Output {
			t.Fatalf("streamed=%q want %q", strings.Join(streamed, ""), res.Output)
		}
	})

	t.Run("burst_exceeding_chunk_bytes_drains_inline_then_chunks", func(t *testing.T) {
		dir := t.TempDir()
		payload := "0123456789abcdef" + "fedcba9876543210" + "tail-end\n" // 41 bytes

		var pollCalls, chunkOnlyCalls int
		execFn := func(ctx context.Context, _ string, script string, _ time.Duration) (*jws.ExecResult, error) {
			if strings.Contains(script, "setsid") {
				if err := os.WriteFile(filepath.Join(dir, "job.log"), []byte(payload), 0o600); err != nil {
					return nil, err
				}
				if err := os.WriteFile(filepath.Join(dir, "job.rc"), []byte("0\n"), 0o600); err != nil {
					return nil, err
				}
				return &jws.ExecResult{Stdout: "KGRUN_PID:4242\nKGRUN_START:111\n"}, nil
			}
			if strings.Contains(script, "KGRUN_SIZE") {
				pollCalls++
			} else {
				chunkOnlyCalls++
			}
			out, err := exec.CommandContext(ctx, "bash", "-c", script).CombinedOutput()
			if err != nil {
				return nil, fmt.Errorf("bash failed: %w (out=%q)", err, string(out))
			}
			return &jws.ExecResult{Stdout: string(out)}, nil
		}

		res, err := detTestClient(t).RunDetached(context.Background(), "k", "echo burst", jws.DetachedOptions{
			RemoteTimeout: time.Minute,
			RemoteDir:     dir,
			JobID:         "burstjob",
			ChunkBytes:    16,
			PollInterval:  time.Millisecond,
			Exec:          execFn,
		})
		if err != nil {
			t.Fatal(err)
		}
		if res.Output != payload {
			t.Fatalf("output=%q want %q", res.Output, payload)
		}
		// 41 bytes with 16-byte chunks: 16 bytes inline in poll + 16 + 9 in 2 follow-up chunk calls.
		if pollCalls != 1 || chunkOnlyCalls != 2 {
			t.Fatalf("pollCalls=%d chunkOnlyCalls=%d, want 1 and 2", pollCalls, chunkOnlyCalls)
		}
	})

	t.Run("inline_chunk_enforces_max_output_bytes", func(t *testing.T) {
		dir := t.TempDir()
		execFn := func(ctx context.Context, _ string, script string, _ time.Duration) (*jws.ExecResult, error) {
			if strings.Contains(script, "setsid") {
				if err := os.WriteFile(filepath.Join(dir, "job.log"), []byte("0123456789abcdef"), 0o600); err != nil {
					return nil, err
				}
				return &jws.ExecResult{Stdout: "KGRUN_PID:4242\nKGRUN_START:111\n"}, nil
			}
			out, err := exec.CommandContext(ctx, "bash", "-c", script).CombinedOutput()
			if err != nil {
				return nil, fmt.Errorf("bash failed: %w (out=%q)", err, string(out))
			}
			return &jws.ExecResult{Stdout: string(out)}, nil
		}
		_, err := detTestClient(t).RunDetached(context.Background(), "k", "echo big", jws.DetachedOptions{
			RemoteTimeout:  time.Minute,
			RemoteDir:      dir,
			JobID:          "maxoutjob",
			ChunkBytes:     64,
			MaxOutputBytes: 8,
			PollInterval:   time.Millisecond,
			Exec:           execFn,
		})
		if err == nil || !strings.Contains(err.Error(), "exceeds") {
			t.Fatalf("expected MaxOutputBytes error, got %v", err)
		}
	})
}
