package tests

import (
	"bufio"
	"bytes"
	"context"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestCLIOperationalCommandsDoNotBlockOnOpenStdinPipe(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	cfgDir := filepath.Join(repoRoot(t), "configs")
	tmp := t.TempDir()

	cases := []struct {
		name      string
		args      []string
		wantExit  int
		wantInOut bool
	}{
		{"probe", []string{"probe"}, 1, false},
		{"exec", []string{"exec", "--", "echo", "hi"}, 1, false},
		{"stop", []string{"stop"}, 1, false},
		{"status", []string{"status", "--pidfile", filepath.Join(tmp, "status.pid")}, 1, true}, // #50: unhealthy/missing-secret status exits 1
		{"serve", []string{"serve", "--listen", "127.0.0.1:0"}, 1, false},
		{"up", []string{"up", "--skip-bootstrap", "--listen", "127.0.0.1:0", "--pidfile", filepath.Join(tmp, "up.pid"), "--log", filepath.Join(tmp, "up.log")}, 1, false},
		{"verify", []string{"verify", "--configs-dir", cfgDir}, 1, false},
		{"build", []string{"build", "--configs-dir", cfgDir}, 1, false},
		{"logs", []string{"logs"}, 1, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			pr, pw, err := os.Pipe()
			if err != nil {
				t.Fatalf("os.Pipe: %v", err)
			}
			defer func() { _ = pr.Close() }()
			// Intentionally keep pw open until after cmd.Wait() to simulate an
			// unclosed non-TTY stdin pipe in an agent harness.
			defer func() { _ = pw.Close() }()

			ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
			defer cancel()

			cmd := exec.CommandContext(ctx, bin, tc.args...)
			cmd.Env = baseEnvWithoutURL()
			cmd.Stdin = pr
			var stdout, stderr bytes.Buffer
			cmd.Stdout = &stdout
			cmd.Stderr = &stderr

			start := time.Now()
			err = cmd.Run()
			elapsed := time.Since(start)

			if ctx.Err() != nil {
				t.Fatalf("%s hung on unclosed stdin pipe (elapsed=%v stdout=%q stderr=%q)", tc.name, elapsed, stdout.String(), stderr.String())
			}
			if elapsed >= 500*time.Millisecond {
				t.Fatalf("%s completed in %v (want < 500ms)", tc.name, elapsed)
			}
			code := 0
			if err != nil {
				if ee, ok := err.(*exec.ExitError); ok {
					code = ee.ExitCode()
				} else {
					t.Fatalf("%s run error: %v", tc.name, err)
				}
			}
			if code != tc.wantExit {
				t.Fatalf("%s exit=%d want %d (stdout=%q stderr=%q)", tc.name, code, tc.wantExit, stdout.String(), stderr.String())
			}
			target := stderr.String()
			if tc.wantInOut {
				target = stdout.String()
			}
			if !strings.Contains(target, "missing KAGGLE_JUPYTER_URL") {
				t.Fatalf("%s did not reach secreturl.Resolve: stdout=%q stderr=%q", tc.name, stdout.String(), stderr.String())
			}
		})
	}
}

func TestCLIServeReadsSavedRuntimeFileWithOpenStdinPipe(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")
	if err := os.WriteFile(urlFile, []byte(rawURL+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	pr, pw, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = pr.Close() }()
	defer func() { _ = pw.Close() }()

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, "serve", "--listen", "127.0.0.1:0")
	cmd.Env = append(baseEnvWithoutURL(), "KGRUN_URL_FILE="+urlFile)
	cmd.Stdin = pr
	stderrPipe, err := cmd.StderrPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	lineCh := make(chan string, 1)
	go func() {
		sc := bufio.NewScanner(stderrPipe)
		if sc.Scan() {
			lineCh <- sc.Text()
			return
		}
		lineCh <- ""
	}()
	select {
	case line := <-lineCh:
		_ = serveAddrFromStartupLine(t, line)
	case <-time.After(2 * time.Second):
		_ = cmd.Process.Kill()
		t.Fatal("kgrun serve blocked on open stdin pipe instead of reading saved KGRUN_URL_FILE")
	}
	_ = cmd.Process.Signal(syscall.SIGTERM)
	if err := cmd.Wait(); err != nil {
		t.Fatalf("clean shutdown failed: %v", err)
	}
}
