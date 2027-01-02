package jws_test

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

func localBashExec(ctx context.Context, _ string, script string, timeout time.Duration) (*jws.ExecResult, error) {
	cmdCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	out, err := exec.CommandContext(cmdCtx, "bash", "-c", script).CombinedOutput()
	if err != nil {
		return nil, fmt.Errorf("bash failed: %w (out=%q)", err, string(out))
	}
	return &jws.ExecResult{Stdout: string(out)}, nil
}

func TestPollRemoteFileCombinedRealBash(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not available")
	}

	dir := t.TempDir()
	logPath := filepath.Join(dir, "engine.log")
	rcPath := filepath.Join(dir, "job.rc")

	// Missing file returns Missing=true without error.
	res, err := jws.PollRemoteFile(context.Background(), localBashExec, "k-1", jws.TailPollRequest{
		Path:       logPath,
		RCPath:     rcPath,
		Offset:     0,
		ChunkBytes: 16,
	}, 5*time.Second)
	if err != nil {
		t.Fatalf("missing poll err: %v", err)
	}
	if !res.Missing || res.RCFound {
		t.Fatalf("expected Missing=true RCFound=false, got %+v", res)
	}

	// Write content and job.rc; verify one combined poll+chunk reads size, rc, and bounded chunk.
	body := "line1 /k/12345/" + testJWE + "/proxy\nline2 ok\n"
	if err := os.WriteFile(logPath, []byte(body), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(rcPath, []byte("42\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	var drained strings.Builder
	var off int64
	calls := 0
	for {
		calls++
		poll, err := jws.PollRemoteFile(context.Background(), localBashExec, "k-1", jws.TailPollRequest{
			Path:       logPath,
			RCPath:     rcPath,
			Offset:     off,
			ChunkBytes: 16,
		}, 5*time.Second)
		if err != nil {
			t.Fatalf("poll %d failed: %v", calls, err)
		}
		if !poll.RCFound || poll.RC != 42 || poll.Size != int64(len(body)) {
			t.Fatalf("poll %d metadata mismatch: %+v", calls, poll)
		}
		drained.Write(poll.Chunk)
		off += int64(len(poll.Chunk))
		if off >= poll.Size {
			break
		}
	}
	if drained.String() != body {
		t.Fatalf("drained=%q want=%q", drained.String(), body)
	}

	// Truncate file: ResetOnShrink=false reports Shrank=true and no chunk; ResetOnShrink=true reads from 0 in one call.
	short := "rotated\n"
	if err := os.WriteFile(logPath, []byte(short), 0o600); err != nil {
		t.Fatal(err)
	}
	noReset, err := jws.PollRemoteFile(context.Background(), localBashExec, "k-1", jws.TailPollRequest{
		Path:          logPath,
		Offset:        off,
		ChunkBytes:    64,
		ResetOnShrink: false,
	}, 5*time.Second)
	if err != nil {
		t.Fatalf("shrink no-reset err: %v", err)
	}
	if !noReset.Shrank || len(noReset.Chunk) != 0 {
		t.Fatalf("expected Shrank=true empty chunk, got %+v", noReset)
	}

	withReset, err := jws.PollRemoteFile(context.Background(), localBashExec, "k-1", jws.TailPollRequest{
		Path:          logPath,
		Offset:        off,
		ChunkBytes:    64,
		ResetOnShrink: true,
	}, 5*time.Second)
	if err != nil {
		t.Fatalf("shrink with-reset err: %v", err)
	}
	if !withReset.Shrank || string(withReset.Chunk) != short || withReset.Size != int64(len(short)) {
		t.Fatalf("expected Shrank=true chunk=%q, got %+v", short, withReset)
	}

	// Symlink rejection.
	linkPath := filepath.Join(dir, "link.log")
	if err := os.Symlink(logPath, linkPath); err != nil {
		t.Fatal(err)
	}
	if _, err := jws.PollRemoteFile(context.Background(), localBashExec, "k-1", jws.TailPollRequest{
		Path:       linkPath,
		ChunkBytes: 64,
	}, 5*time.Second); err == nil || !strings.Contains(err.Error(), "symlink") {
		t.Fatalf("expected symlink rejection error, got %v", err)
	}

	// Non-regular file (directory) rejection.
	subDir := filepath.Join(dir, "adir")
	if err := os.Mkdir(subDir, 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := jws.PollRemoteFile(context.Background(), localBashExec, "k-1", jws.TailPollRequest{
		Path:       subDir,
		ChunkBytes: 64,
	}, 5*time.Second); err == nil || !strings.Contains(err.Error(), "non-regular") {
		t.Fatalf("expected non-regular rejection error, got %v", err)
	}
}

func TestRunDetachedSingleExecPerActivePoll(t *testing.T) {
	content := []byte("single-poll-line\n")
	f := &fakeDetachedExec{}
	f.handler = func(script string) (string, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return "KGRUN_PID:4242\nKGRUN_START:111\n", nil
		case strings.Contains(script, "KGRUN_SIZE") && strings.Contains(script, "KGRUN_DATA"):
			f.mu.Lock()
			f.polls++
			f.mu.Unlock()
			return fmt.Sprintf("KGRUN_RC:0\nKGRUN_SIZE:%d\nKGRUN_DATA:%s\n", len(content), encodeURLB64Test(content)), nil
		}
		return "", fmt.Errorf("unexpected script: %s", script)
	}
	c := detTestClient(t)
	res, err := c.RunDetached(context.Background(), "k-1", "echo hi", jws.DetachedOptions{
		RemoteTimeout: time.Minute,
		JobID:         "singlepoll",
		ChunkBytes:    1024,
		PollInterval:  time.Millisecond,
		Exec:          f.exec,
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Output != string(content) || res.ExitCode != 0 {
		t.Fatalf("unexpected res=%+v", res)
	}
	// 1 launch + 1 combined poll+chunk = 2 total execs.
	if len(f.scripts) != 2 || f.polls != 1 {
		t.Fatalf("expected 1 launch + 1 combined poll (total 2), got scripts=%d polls=%d", len(f.scripts), f.polls)
	}
}

func encodeURLB64Test(b []byte) string {
	// URL-safe padded base64 matching base64 -w 0 | tr '+/' '-_'.
	const alpha = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
	var out strings.Builder
	for i := 0; i < len(b); i += 3 {
		var v uint32
		rem := len(b) - i
		v |= uint32(b[i]) << 16
		if rem > 1 {
			v |= uint32(b[i+1]) << 8
		}
		if rem > 2 {
			v |= uint32(b[i+2])
		}
		out.WriteByte(alpha[(v>>18)&0x3f])
		out.WriteByte(alpha[(v>>12)&0x3f])
		if rem > 1 {
			out.WriteByte(alpha[(v>>6)&0x3f])
		} else {
			out.WriteByte('=')
		}
		if rem > 2 {
			out.WriteByte(alpha[v&0x3f])
		} else {
			out.WriteByte('=')
		}
	}
	return out.String()
}
