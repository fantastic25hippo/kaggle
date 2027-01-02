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
			defer pr.Close()
			// Intentionally keep pw open until after cmd.Wait() to simulate an
			// unclosed non-TTY stdin pipe in an agent harness.
			defer pw.Close()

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
	defer pr.Close()
	defer pw.Close()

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

func TestCLIBoundedDeadlinesOnOpenPipeAndClipboard(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	const mockURL = "https://example.invalid/k/12345/sent1.sent2.sent3.sent4.sent5/proxy"

	withPathPrefix := func(baseEnv []string, dir string) []string {
		out := make([]string, 0, len(baseEnv)+2)
		foundPath := false
		for _, kv := range baseEnv {
			if strings.HasPrefix(kv, "WAYLAND_DISPLAY=") {
				continue
			}
			if strings.HasPrefix(kv, "PATH=") {
				out = append(out, "PATH="+dir+string(os.PathListSeparator)+strings.TrimPrefix(kv, "PATH="))
				foundPath = true
				continue
			}
			out = append(out, kv)
		}
		if !foundPath {
			out = append(out, "PATH="+dir)
		}
		return out
	}

	t.Run("probe_read_stdin_open_pipe_times_out", func(t *testing.T) {
		t.Parallel()
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "probe", "--read-stdin")
		cmd.Env = baseEnvWithoutURL()
		cmd.Stdin = pr
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		err = cmd.Run()
		if ctx.Err() != nil {
			t.Fatalf("probe --read-stdin hung on open pipe (stdout=%q stderr=%q)", stdout.String(), stderr.String())
		}
		ee, ok := err.(*exec.ExitError)
		if !ok || ee.ExitCode() != 1 {
			t.Fatalf("probe --read-stdin err=%v want exit 1 (stderr=%q)", err, stderr.String())
		}
		if !strings.Contains(stderr.String(), "missing KAGGLE_JUPYTER_URL") {
			t.Fatalf("stderr=%q missing KAGGLE_JUPYTER_URL", stderr.String())
		}
	})

	t.Run("save_url_open_pipe_falls_back_to_clipboard", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		clipDir := filepath.Join(tmp, "bin")
		if err := os.MkdirAll(clipDir, 0o755); err != nil {
			t.Fatal(err)
		}
		mockXclip := filepath.Join(clipDir, "xclip")
		script := "#!/bin/sh\nif [ \"$1\" = \"-o\" ]; then printf '%s\\n' '" + mockURL + "'; fi\n"
		if err := os.WriteFile(mockXclip, []byte(script), 0o755); err != nil {
			t.Fatal(err)
		}

		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "save-url")
		cmd.Env = append(withPathPrefix(baseEnvWithoutURL(), clipDir), "KGRUN_URL_FILE="+urlFile)
		cmd.Stdin = pr
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		if err := cmd.Run(); err != nil {
			t.Fatalf("save-url failed: %v (stdout=%q stderr=%q)", err, stdout.String(), stderr.String())
		}
		if !strings.Contains(stdout.String(), `{"saved":true}`) {
			t.Fatalf("stdout=%q want saved:true", stdout.String())
		}
		saved, err := os.ReadFile(urlFile)
		if err != nil {
			t.Fatal(err)
		}
		if strings.TrimSpace(string(saved)) != mockURL {
			t.Fatalf("saved URL mismatch")
		}
	})

	t.Run("save_url_piped_stdin_still_works", func(t *testing.T) {
		t.Parallel()
		urlFile := filepath.Join(t.TempDir(), "kgrun.url")
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "save-url")
		cmd.Env = append(baseEnvWithoutURL(), "KGRUN_URL_FILE="+urlFile)
		cmd.Stdin = strings.NewReader(mockURL + "\n")
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		if err := cmd.Run(); err != nil {
			t.Fatalf("piped save-url failed: %v (stdout=%q stderr=%q)", err, stdout.String(), stderr.String())
		}
		if !strings.Contains(stdout.String(), `{"saved":true}`) {
			t.Fatalf("stdout=%q want saved:true", stdout.String())
		}
	})

	t.Run("save_url_stalled_clipboard_times_out", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		urlFile := filepath.Join(tmp, "kgrun.url")
		clipDir := filepath.Join(tmp, "bin")
		if err := os.MkdirAll(clipDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(clipDir, "xclip"), []byte("#!/bin/sh\nsleep 30\n"), 0o755); err != nil {
			t.Fatal(err)
		}

		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "save-url")
		cmd.Env = append(withPathPrefix(baseEnvWithoutURL(), clipDir), "KGRUN_URL_FILE="+urlFile)
		cmd.Stdin = pr
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		err = cmd.Run()
		if ctx.Err() != nil {
			t.Fatalf("save-url hung on stalled clipboard (stdout=%q stderr=%q)", stdout.String(), stderr.String())
		}
		ee, ok := err.(*exec.ExitError)
		if !ok || ee.ExitCode() != 1 {
			t.Fatalf("save-url err=%v want exit 1 (stderr=%q)", err, stderr.String())
		}
		if !strings.Contains(stderr.String(), "clipboard read timed out") {
			t.Fatalf("stderr=%q missing clipboard read timed out", stderr.String())
		}
	})

	t.Run("up_from_clipboard_stalled_falls_through", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		clipDir := filepath.Join(tmp, "bin")
		if err := os.MkdirAll(clipDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(clipDir, "xclip"), []byte("#!/bin/sh\nsleep 30\n"), 0o755); err != nil {
			t.Fatal(err)
		}

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "up", "--from-clipboard", "--skip-bootstrap", "--listen", "127.0.0.1:0", "--pidfile", filepath.Join(tmp, "up.pid"), "--log", filepath.Join(tmp, "up.log"))
		cmd.Env = withPathPrefix(baseEnvWithoutURL(), clipDir)
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		err := cmd.Run()
		if ctx.Err() != nil {
			t.Fatalf("up --from-clipboard hung on stalled clipboard (stderr=%q)", stderr.String())
		}
		ee, ok := err.(*exec.ExitError)
		if !ok || ee.ExitCode() != 1 {
			t.Fatalf("up err=%v want exit 1 (stderr=%q)", err, stderr.String())
		}
		if !strings.Contains(stderr.String(), "missing KAGGLE_JUPYTER_URL") {
			t.Fatalf("stderr=%q missing KAGGLE_JUPYTER_URL fallthrough", stderr.String())
		}
	})

	t.Run("forensics_open_pipe_times_out", func(t *testing.T) {
		t.Parallel()
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "forensics")
		cmd.Env = baseEnvWithoutURL()
		cmd.Stdin = pr
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		err = cmd.Run()
		if ctx.Err() != nil {
			t.Fatalf("forensics hung on open pipe (stderr=%q)", stderr.String())
		}
		ee, ok := err.(*exec.ExitError)
		if !ok || ee.ExitCode() != 2 {
			t.Fatalf("forensics err=%v want exit 2 (stderr=%q)", err, stderr.String())
		}
		if !strings.Contains(stderr.String(), "timed out") {
			t.Fatalf("stderr=%q missing timed out", stderr.String())
		}
	})

	t.Run("exec_stdin_timeout_on_open_pipe", func(t *testing.T) {
		t.Parallel()
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		defer pr.Close()
		defer pw.Close()

		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "exec", "--stdin", "--timeout", "250ms")
		cmd.Env = baseEnvWithoutURL()
		cmd.Stdin = pr
		var stdout, stderr bytes.Buffer
		cmd.Stdout, cmd.Stderr = &stdout, &stderr

		err = cmd.Run()
		if ctx.Err() != nil {
			t.Fatalf("exec --stdin hung on open pipe (stderr=%q)", stderr.String())
		}
		ee, ok := err.(*exec.ExitError)
		if !ok || ee.ExitCode() != 1 {
			t.Fatalf("exec --stdin err=%v want exit 1 (stderr=%q)", err, stderr.String())
		}
		if !strings.Contains(stderr.String(), "timed out reading script from stdin") {
			t.Fatalf("stderr=%q missing timeout message", stderr.String())
		}
	})

	for _, sig := range []struct {
		name string
		sig  syscall.Signal
	}{
		{"sigint", syscall.SIGINT},
		{"sigterm", syscall.SIGTERM},
	} {
		sig := sig
		t.Run("exec_stdin_"+sig.name+"_on_open_pipe", func(t *testing.T) {
			t.Parallel()
			pr, pw, err := os.Pipe()
			if err != nil {
				t.Fatal(err)
			}
			defer pr.Close()
			defer pw.Close()

			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()
			cmd := exec.CommandContext(ctx, bin, "exec", "--stdin", "--timeout", "5s")
			cmd.Env = baseEnvWithoutURL()
			cmd.Stdin = pr
			var stdout, stderr bytes.Buffer
			cmd.Stdout, cmd.Stderr = &stdout, &stderr

			if err := cmd.Start(); err != nil {
				t.Fatal(err)
			}
			// Give the process a moment to start and register signal handlers.
			time.Sleep(150 * time.Millisecond)
			if err := cmd.Process.Signal(sig.sig); err != nil {
				t.Fatalf("signal %s: %v", sig.name, err)
			}
			err = cmd.Wait()
			if ctx.Err() != nil {
				t.Fatalf("exec --stdin hung after %s (stderr=%q)", sig.name, stderr.String())
			}
			if err == nil {
				t.Fatalf("expected non-zero exit after %s", sig.name)
			}
		})
	}
}
