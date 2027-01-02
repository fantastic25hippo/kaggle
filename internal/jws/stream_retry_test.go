package jws_test

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

func TestRunDetachedPollAndChunkRetriesRecover(t *testing.T) {
	content := []byte("hello retry world!")
	f := &fakeDetachedExec{}
	pollFailures := 0
	chunkFailures := 0
	pollsSucceeded := 0
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "KGRUN_PID:4242\nKGRUN_START:555\n", nil
		case strings.Contains(script, "KGRUN_SIZE"):
			f.mu.Lock()
			if pollFailures < 2 {
				pollFailures++
				f.mu.Unlock()
				return "", errors.New("transient ws dial blip")
			}
			pollsSucceeded++
			p := pollsSucceeded
			f.mu.Unlock()
			if p == 1 {
				return fmt.Sprintf("KGRUN_SIZE:%d\n", len(content)), nil
			}
			return fmt.Sprintf("KGRUN_RC:0\nKGRUN_SIZE:%d\n", len(content)), nil
		case strings.Contains(script, "tail -c +"):
			f.mu.Lock()
			if chunkFailures < 2 {
				chunkFailures++
				f.mu.Unlock()
				return "", errors.New("transient chunk ws reset")
			}
			f.mu.Unlock()
			offPlus1, n := parseTailHead(script)
			off := offPlus1 - 1
			end := min(off+n, int64(len(content)))
			return base64.URLEncoding.EncodeToString(content[off:end]) + "\n", nil
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	res, err := detTestClient(t).RunDetached(context.Background(), "k-retry", "echo hi", jws.DetachedOptions{
		RemoteTimeout:  time.Minute,
		JobID:          "retryjob",
		ChunkBytes:     6,
		PollInterval:   time.Millisecond,
		MaxPollRetries: 2,
		RetryBackoff:   time.Millisecond,
		Exec:           f.exec,
	})
	if err != nil {
		t.Fatalf("expected recovery within retry limit, got err=%v", err)
	}
	if res.ExitCode != 0 || res.Output != string(content) || res.Bytes != int64(len(content)) {
		t.Fatalf("unexpected res=%+v", res)
	}
	if pollFailures != 2 || chunkFailures != 2 {
		t.Fatalf("expected 2 poll failures and 2 chunk failures, got %d and %d", pollFailures, chunkFailures)
	}
}

func TestRunDetachedPollRetriesExhaustPreservesJobHandles(t *testing.T) {
	f := &fakeDetachedExec{}
	pollAttempts := 0
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "KGRUN_PID:4242\nKGRUN_START:555\n", nil
		case strings.Contains(script, "KGRUN_SIZE"):
			f.mu.Lock()
			pollAttempts++
			f.mu.Unlock()
			return "", errors.New("ws broken https://example.invalid" + testPath)
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	res, err := detTestClient(t).RunDetached(context.Background(), "k-exhaust", "echo hi", jws.DetachedOptions{
		RemoteTimeout:  time.Minute,
		JobID:          "exhaustjob",
		RemoteDir:      "/tmp/kgrun/jobs/exhaustjob",
		PollInterval:   time.Millisecond,
		MaxPollRetries: 2,
		RetryBackoff:   time.Millisecond,
		Exec:           f.exec,
	})
	if err == nil {
		t.Fatal("expected error once retries exhaust")
	}
	if pollAttempts != 3 {
		t.Fatalf("pollAttempts=%d, want 3 (1 initial + 2 retries)", pollAttempts)
	}
	if res == nil || res.JobID != "exhaustjob" || res.RemoteDir != "/tmp/kgrun/jobs/exhaustjob" {
		t.Fatalf("expected preserved JobID and RemoteDir, got res=%+v", res)
	}
	if strings.Contains(err.Error(), testJWE) {
		t.Fatalf("secret leaked in error: %v", err)
	}
}

func TestRunDetachedPermanentErrorsFailFast(t *testing.T) {
	t.Run("size_shrinkage_no_retry", func(t *testing.T) {
		f := &fakeDetachedExec{}
		pollCalls := 0
		f.handler = func(script string) (string, error) {
			switch {
			case strings.Contains(script, "setsid"):
				return "KGRUN_PID:4242\nKGRUN_START:555\n", nil
			case strings.Contains(script, "KGRUN_SIZE"):
				f.mu.Lock()
				pollCalls++
				p := pollCalls
				f.mu.Unlock()
				if p == 1 {
					return "KGRUN_SIZE:5\n", nil
				}
				return "KGRUN_SIZE:2\n", nil
			case strings.Contains(script, "tail -c +"):
				return base64.URLEncoding.EncodeToString([]byte("hello")) + "\n", nil
			}
			return "", fmt.Errorf("unexpected script: %s", script)
		}
		_, err := detTestClient(t).RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
			RemoteTimeout:  time.Minute,
			JobID:          "shrinkjob",
			PollInterval:   time.Millisecond,
			MaxPollRetries: 5,
			RetryBackoff:   time.Millisecond,
			Exec:           f.exec,
		})
		if err == nil || !strings.Contains(err.Error(), "shrank") {
			t.Fatalf("expected size shrinkage error, got %v", err)
		}
		if pollCalls != 2 {
			t.Fatalf("pollCalls=%d, want 2 (no retries on shrinkage)", pollCalls)
		}
	})

	t.Run("max_output_bytes_no_retry", func(t *testing.T) {
		f := &fakeDetachedExec{}
		chunkCalls := 0
		f.handler = func(script string) (string, error) {
			switch {
			case strings.Contains(script, "setsid"):
				return "KGRUN_PID:4242\nKGRUN_START:555\n", nil
			case strings.Contains(script, "KGRUN_SIZE"):
				return "KGRUN_SIZE:10\n", nil
			case strings.Contains(script, "tail -c +"):
				f.mu.Lock()
				chunkCalls++
				f.mu.Unlock()
				return base64.URLEncoding.EncodeToString([]byte("0123456789")) + "\n", nil
			}
			return "", fmt.Errorf("unexpected script: %s", script)
		}
		_, err := detTestClient(t).RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
			RemoteTimeout:  time.Minute,
			JobID:          "maxoutjob",
			MaxOutputBytes: 4,
			PollInterval:   time.Millisecond,
			MaxPollRetries: 5,
			RetryBackoff:   time.Millisecond,
			Exec:           f.exec,
		})
		if err == nil || !strings.Contains(err.Error(), "exceeds") {
			t.Fatalf("expected MaxOutputBytes error, got %v", err)
		}
		if chunkCalls != 1 {
			t.Fatalf("chunkCalls=%d, want 1 (no retries on MaxOutputBytes)", chunkCalls)
		}
	})

	t.Run("cancel_during_backoff_triggers_immediate_cleanup", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		f := &fakeDetachedExec{}
		killCalls := 0
		f.handler = func(script string) (string, error) {
			switch {
			case strings.Contains(script, "setsid"):
				return "KGRUN_PID:4242\nKGRUN_START:555\n", nil
			case strings.Contains(script, "KGRUN_SIZE"):
				go func() {
					time.Sleep(15 * time.Millisecond)
					cancel()
				}()
				return "", errors.New("transient blip")
			case strings.Contains(script, "verify_proc"):
				f.mu.Lock()
				killCalls++
				f.mu.Unlock()
				return "KGRUN_KILL:KILLED\n", nil
			}
			return "", fmt.Errorf("unexpected script: %s", script)
		}
		start := time.Now()
		_, err := detTestClient(t).RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
			RemoteTimeout:  time.Minute,
			JobID:          "cancelbackoff",
			PollInterval:   time.Hour,
			MaxPollRetries: 5,
			RetryBackoff:   10 * time.Second,
			CleanupTimeout: 5 * time.Second,
			Exec:           f.exec,
		})
		elapsed := time.Since(start)
		if err == nil || !strings.Contains(err.Error(), "context canceled") {
			t.Fatalf("expected context canceled error, got %v", err)
		}
		if elapsed > 2*time.Second {
			t.Fatalf("cancel during backoff took %s, expected immediate wakeup", elapsed)
		}
		if killCalls != 1 {
			t.Fatalf("killCalls=%d, want 1", killCalls)
		}
	})
}
