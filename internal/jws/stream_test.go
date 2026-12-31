package jws_test

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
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

func detCancelSetup(t *testing.T, cancel context.CancelFunc, statStarts []uint64) (*fakeDetachedExec, *jws.Client) {
	f := &fakeDetachedExec{}
	statCalls := 0
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "4242\n", nil
		case strings.Contains(script, "cat /proc/4242/stat"):
			f.mu.Lock()
			i := statCalls
			statCalls++
			f.mu.Unlock()
			if i >= len(statStarts) {
				i = len(statStarts) - 1
			}
			return detStatLine(4242, statStarts[i]), nil
		case strings.Contains(script, "job.pid"):
			return "4242\n", nil
		case strings.Contains(script, "KGRUN_SIZE"):
			cancel()
			return "KGRUN_SIZE:0\n", nil
		case strings.Contains(script, "KGRUN_ALIVE"):
			return "KGRUN_ALIVE\n", nil
		case strings.Contains(script, "kill -"):
			return "", nil
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	return f, detTestClient(t)
}

func TestRunDetachedCancelVerifiedPGIDKill(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	f, c := detCancelSetup(t, cancel, []uint64{555, 555, 555, 555})
	res, err := c.RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "killjob", PollInterval: time.Hour,
		TermGrace: 120 * time.Millisecond, CleanupTimeout: 5 * time.Second, Exec: f.exec,
	})
	if err == nil || !strings.Contains(err.Error(), "context canceled") {
		t.Fatalf("err=%v res=%+v", err, res)
	}
	joined := f.joined()
	termIdx := strings.Index(joined, "kill -TERM -4242")
	killIdx := strings.Index(joined, "kill -KILL -4242")
	if termIdx < 0 || killIdx < 0 || killIdx < termIdx {
		t.Fatalf("expected verified TERM then KILL of PGID 4242:\n%s", joined)
	}
	// All kill-path calls ran under context.WithoutCancel (ctx.Err() nil
	// even though the parent ctx was cancelled first).
	for i, s := range f.scripts {
		if strings.Contains(s, "kill -") && f.ctxErrs[i] != nil {
			t.Fatalf("kill call %d ran with cancelled ctx: %v", i, f.ctxErrs[i])
		}
	}
}

func TestRunDetachedCancelUnverifiedNoKill(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	// Launch captures starttime 555; verification sees 999 (PID reuse).
	f, c := detCancelSetup(t, cancel, []uint64{555, 999})
	_, err := c.RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "killjob", PollInterval: time.Hour,
		TermGrace: 120 * time.Millisecond, CleanupTimeout: 5 * time.Second, Exec: f.exec,
	})
	if err == nil {
		t.Fatal("expected unverified-kill refusal error")
	}
	if strings.Contains(f.joined(), "kill -") {
		t.Fatalf("kill sent despite starttime mismatch:\n%s", f.joined())
	}
	if !strings.Contains(err.Error(), "unverified") && !strings.Contains(err.Error(), "cleanup") {
		t.Fatalf("err should explain refusal: %v", err)
	}
}

func TestRunDetachedCancelProbeErrorNoKill(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	f := &fakeDetachedExec{}
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "4242\n", nil
		case strings.Contains(script, "cat /proc/4242/stat"):
			return detStatLine(4242, 555), nil
		case strings.Contains(script, "job.pid"):
			return "4242\n", nil
		case strings.Contains(script, "KGRUN_SIZE"):
			cancel()
			return "KGRUN_SIZE:0\n", nil
		case strings.Contains(script, "KGRUN_ALIVE"):
			return "", errors.New("transport boom")
		case strings.Contains(script, "kill -"):
			return "", nil
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	c := detTestClient(t)
	_, err := c.RunDetached(ctx, "k", "sleep 60", jws.DetachedOptions{
		RemoteTimeout: time.Minute, JobID: "killjob", PollInterval: time.Hour,
		TermGrace: 120 * time.Millisecond, CleanupTimeout: 5 * time.Second, Exec: f.exec,
	})
	if err == nil {
		t.Fatal("expected probe-error cleanup failure to surface")
	}
	if !strings.Contains(err.Error(), "alive probe") || !strings.Contains(err.Error(), "transport boom") {
		t.Fatalf("cleanup error not surfaced in returned error: %v", err)
	}
	joined := f.joined()
	if !strings.Contains(joined, "kill -TERM -4242") {
		t.Fatalf("expected TERM before probe:\n%s", joined)
	}
	if strings.Contains(joined, "kill -KILL") {
		t.Fatalf("blind KILL sent after probe error:\n%s", joined)
	}
}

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
