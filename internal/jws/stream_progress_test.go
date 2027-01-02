package jws_test

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

// Progress callbacks (#55): OnChunk scrubbed streaming and OnHeartbeat
// during silent polls, over the #61 detached launch/poll/chunk scripts.

func TestRunDetachedOnChunkScrubbedStreaming(t *testing.T) {
	content := []byte("line1 https://example.invalid" + testPath + "\nline2 /k/999/SECRETJWE/proxy\n")
	f := &fakeDetachedExec{}
	f.handler = detChunkHandler(f, content, 0, 111)
	c := detTestClient(t)

	var streamed []string
	res, err := c.RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "chunkcb", ChunkBytes: 128,
		PollInterval: time.Millisecond, Exec: f.exec,
		OnChunk: func(chunk string) { streamed = append(streamed, chunk) },
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(streamed) == 0 {
		t.Fatal("expected OnChunk to be called")
	}
	joined := strings.Join(streamed, "")
	if strings.Contains(joined, testJWE) || strings.Contains(joined, "SECRETJWE") {
		t.Fatalf("secret leaked in streamed chunk: %q", joined)
	}
	if !strings.Contains(joined, "[REDACTED]") {
		t.Fatalf("expected redaction marker in streamed chunk: %q", joined)
	}
	if joined != res.Output {
		t.Fatalf("streamed=%q want res.Output=%q", joined, res.Output)
	}
}

// Regression (a2#2): a secret straddling a ChunkBytes boundary must never
// reach OnChunk. With ChunkBytes=16 the first chunk ends inside
// "/k/12345678/..." and the next begins inside the JWE; per-chunk scrubbing
// would leak both halves. Line buffering scrubs the whole line instead.
func TestRunDetachedOnChunkSecretStraddlingChunkBoundary(t *testing.T) {
	content := []byte("0123456789 " + testPath + "\ntail-no-newline " + strings.Repeat("x", 40))
	f := &fakeDetachedExec{}
	f.handler = detChunkHandler(f, content, 0, 111)
	c := detTestClient(t)

	var streamed []string
	res, err := c.RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "straddle", ChunkBytes: 16,
		PollInterval: time.Millisecond, Exec: f.exec,
		OnChunk: func(chunk string) { streamed = append(streamed, chunk) },
	})
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(streamed, "")
	if strings.Contains(joined, testJWE) || strings.Contains(joined, "/k/12345678") {
		t.Fatalf("secret straddling chunk boundary leaked to OnChunk: %q", joined)
	}
	if !strings.Contains(joined, "[REDACTED]") {
		t.Fatalf("expected redaction marker in streamed chunk: %q", joined)
	}
	if joined != res.Output {
		t.Fatalf("streamed=%q want res.Output=%q", joined, res.Output)
	}
}

// Regression (R3, a2-delusional): a whitespace-free mega-line (>32KiB, no
// newline until EOF) containing the secret past the holdback boundary must
// not be hard-cut mid-token. The scrubber keeps buffering until EOF Flush,
// so the whole token is scrubbed at once and nothing leaks.
func TestRunDetachedOnChunkWhitespaceFreeMegaLineStraddle(t *testing.T) {
	// Secret starts 10 bytes before the 32768 holdback boundary that the
	// old hard-cut emitted at, so the old code split "/k/12345678/<JWE>"
	// across two emitted blocks and leaked the JWE tail.
	content := []byte(strings.Repeat("a", 32758) + testPath + strings.Repeat("b", 50000))
	f := &fakeDetachedExec{}
	f.handler = detChunkHandler(f, content, 0, 111)
	c := detTestClient(t)

	var streamed []string
	res, err := c.RunDetached(context.Background(), "k", "echo hi", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "megastraddle", ChunkBytes: 8192,
		PollInterval: time.Millisecond, Exec: f.exec,
		OnChunk: func(chunk string) { streamed = append(streamed, chunk) },
	})
	if err != nil {
		t.Fatal(err)
	}
	joined := strings.Join(streamed, "")
	if strings.Contains(joined, testJWE) || strings.Contains(joined, "/k/12345678") {
		t.Fatalf("secret in whitespace-free mega-line leaked to OnChunk near: %q", joined[max(0, strings.Index(joined, "/k/")-10):min(len(joined), strings.Index(joined, "/k/")+40)])
	}
	if !strings.Contains(joined, "[REDACTED]") {
		t.Fatalf("expected redaction marker in streamed chunk")
	}
	if joined != res.Output {
		t.Fatalf("streamed len=%d want res.Output len=%d", len(joined), len(res.Output))
	}
}

func TestRunDetachedOnHeartbeatDuringSilence(t *testing.T) {
	f := &fakeDetachedExec{}
	polls := 0
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "4242\n", nil
		case strings.Contains(script, "cat /proc/4242/stat"):
			return detStatLine(4242, 111), nil
		case strings.Contains(script, "KGRUN_SIZE"):
			f.mu.Lock()
			polls++
			p := polls
			f.mu.Unlock()
			if p < 6 {
				return "KGRUN_SIZE:0\n", nil
			}
			return "KGRUN_RC:0\nKGRUN_SIZE:0\n", nil
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	c := detTestClient(t)

	type hb struct {
		elapsed time.Duration
		bytes   int64
	}
	var beats []hb
	_, err := c.RunDetached(context.Background(), "k", "sleep 1", jws.DetachedOptions{
		RemoteTimeout:     time.Minute,
		JobID:             "hbjob",
		PollInterval:      10 * time.Millisecond,
		HeartbeatInterval: 20 * time.Millisecond,
		Exec:              f.exec,
		OnHeartbeat: func(elapsed time.Duration, bytes int64) {
			beats = append(beats, hb{elapsed: elapsed, bytes: bytes})
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(beats) < 1 {
		t.Fatalf("expected at least 1 heartbeat during silent polls, got %d", len(beats))
	}
	if beats[0].elapsed <= 0 || beats[0].bytes != 0 {
		t.Fatalf("unexpected first heartbeat: %+v", beats[0])
	}
}
