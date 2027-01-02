package main

import (
	"bytes"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	testTIOCSPTLCK = 0x40045431
	testTIOCGPTN   = 0x80045430
)

func openTestPTY(t *testing.T) (master, slave *os.File) {
	t.Helper()
	if runtime.GOOS != "linux" {
		t.Skip("PTY allocation test requires Linux /dev/ptmx")
	}
	ptmx, err := os.OpenFile("/dev/ptmx", os.O_RDWR, 0)
	if err != nil {
		t.Fatalf("open /dev/ptmx: %v", err)
	}
	unlock := int32(0)
	if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, ptmx.Fd(), testTIOCSPTLCK, uintptr(unsafe.Pointer(&unlock))); errno != 0 {
		_ = ptmx.Close()
		t.Fatalf("ioctl TIOCSPTLCK: %v", errno)
	}
	var ptsNum uint32
	if _, _, errno := syscall.Syscall(syscall.SYS_IOCTL, ptmx.Fd(), testTIOCGPTN, uintptr(unsafe.Pointer(&ptsNum))); errno != 0 {
		_ = ptmx.Close()
		t.Fatalf("ioctl TIOCGPTN: %v", errno)
	}
	ptsPath := fmt.Sprintf("/dev/pts/%d", ptsNum)
	pts, err := os.OpenFile(ptsPath, os.O_RDWR|syscall.O_NOCTTY, 0)
	if err != nil {
		_ = ptmx.Close()
		t.Fatalf("open %s: %v", ptsPath, err)
	}
	t.Cleanup(func() {
		_ = pts.Close()
		_ = ptmx.Close()
	})
	return ptmx, pts
}

func syntheticURL(id string) string {
	return "http://127.0.0.1:18080/k/" + id + "/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..MOCK_IV_1.MOCK_CT_2.MOCK_TAG_3/proxy"
}

func secretTargetPath(t *testing.T, sec *secreturl.SecretURL) string {
	t.Helper()
	var got string
	if err := sec.WithTarget("ping", func(scheme, host, reqURI string) error {
		got = scheme + "://" + host + reqURI
		return nil
	}); err != nil {
		t.Fatalf("WithTarget: %v", err)
	}
	return got
}

func writeRuntimeURLFile(t *testing.T, rawURL string) string {
	t.Helper()
	p := filepath.Join(t.TempDir(), "kgrun.url")
	if err := os.WriteFile(p, []byte(rawURL+"\n"), 0o600); err != nil {
		t.Fatalf("write runtime URL file: %v", err)
	}
	return p
}

// TestResolveTTYAndPrecedence covers the #41 nonTTYStdin() TTY guard folded
// into secreturl.Resolve (step 5): a TTY stdin is skipped so neither an
// interactive terminal nor a PTY blocks, while a real pipe still loads.
func TestResolveTTYAndPrecedence(t *testing.T) {
	t.Run("tty_falls_back_to_url_file_without_blocking", func(t *testing.T) {
		_, slave := openTestPTY(t)
		t.Setenv(secreturl.EnvVar, "")
		wantURL := syntheticURL("11111111")
		t.Setenv("KGRUN_URL_FILE", writeRuntimeURLFile(t, wantURL))
		t.Setenv("XDG_RUNTIME_DIR", "")

		done := make(chan struct{})
		var sec *secreturl.SecretURL
		var err error
		go func() {
			defer close(done)
			sec, err = secreturl.Resolve(secreturl.ResolveOptions{ReadStdin: true, Stdin: slave})
		}()
		select {
		case <-done:
		case <-time.After(1 * time.Second):
			t.Fatal("Resolve blocked on TTY stdin")
		}
		if err != nil {
			t.Fatalf("Resolve error: %v", err)
		}
		if got := secretTargetPath(t, sec); got != wantURL+"/ping" {
			t.Fatalf("loaded target %q, want %q", got, wantURL+"/ping")
		}
	})

	t.Run("tty_without_url_file_returns_missing_env_immediately", func(t *testing.T) {
		_, slave := openTestPTY(t)
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")

		done := make(chan error, 1)
		go func() {
			_, err := secreturl.Resolve(secreturl.ResolveOptions{ReadStdin: true, Stdin: slave})
			done <- err
		}()
		select {
		case err := <-done:
			if !errors.Is(err, secreturl.ErrMissingEnvVar) {
				t.Fatalf("expected ErrMissingEnvVar, got %v", err)
			}
		case <-time.After(1 * time.Second):
			t.Fatal("Resolve blocked on TTY stdin when URL file is unset")
		}
	})

	// #47 Resolve semantics: a configured-but-missing URL file is benign
	// (falls through to ErrMissingEnvVar), unlike #41's LoadFile error.
	t.Run("tty_with_missing_url_file_returns_missing_immediately", func(t *testing.T) {
		_, slave := openTestPTY(t)
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", filepath.Join(t.TempDir(), "does-not-exist.url"))
		t.Setenv("XDG_RUNTIME_DIR", "")

		done := make(chan error, 1)
		go func() {
			_, err := secreturl.Resolve(secreturl.ResolveOptions{ReadStdin: true, Stdin: slave})
			done <- err
		}()
		select {
		case err := <-done:
			if !errors.Is(err, secreturl.ErrMissingEnvVar) {
				t.Fatalf("expected ErrMissingEnvVar, got %v", err)
			}
		case <-time.After(1 * time.Second):
			t.Fatal("Resolve blocked on TTY stdin when URL file is missing")
		}
	})

	t.Run("closed_stdin_stat_error_falls_back_to_url_file", func(t *testing.T) {
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		_ = pw.Close()
		_ = pr.Close()
		t.Setenv(secreturl.EnvVar, "")
		wantURL := syntheticURL("22222222")
		t.Setenv("KGRUN_URL_FILE", writeRuntimeURLFile(t, wantURL))
		t.Setenv("XDG_RUNTIME_DIR", "")

		sec, err := secreturl.Resolve(secreturl.ResolveOptions{ReadStdin: true, Stdin: pr})
		if err != nil {
			t.Fatalf("Resolve error: %v", err)
		}
		if got := secretTargetPath(t, sec); got != wantURL+"/ping" {
			t.Fatalf("loaded target %q, want %q", got, wantURL+"/ping")
		}
	})

	t.Run("piped_stdin_loads_url", func(t *testing.T) {
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			_ = pr.Close()
			_ = pw.Close()
		})
		pipeURL := syntheticURL("33333333")
		if _, err := pw.WriteString(pipeURL + "\n"); err != nil {
			t.Fatal(err)
		}
		_ = pw.Close()
		t.Setenv(secreturl.EnvVar, "")
		t.Setenv("KGRUN_URL_FILE", writeRuntimeURLFile(t, syntheticURL("44444444")))
		t.Setenv("XDG_RUNTIME_DIR", "")

		sec, err := secreturl.Resolve(secreturl.ResolveOptions{ReadStdin: true, Stdin: pr})
		if err != nil {
			t.Fatalf("Resolve error: %v", err)
		}
		if got := secretTargetPath(t, sec); got != pipeURL+"/ping" {
			t.Fatalf("loaded target %q, want %q", got, pipeURL+"/ping")
		}
	})

	t.Run("env_var_takes_precedence_over_pipe_and_file", func(t *testing.T) {
		pr, pw, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() {
			_ = pr.Close()
			_ = pw.Close()
		})
		if _, err := pw.WriteString(syntheticURL("55555555") + "\n"); err != nil {
			t.Fatal(err)
		}
		_ = pw.Close()
		envURL := syntheticURL("66666666")
		t.Setenv(secreturl.EnvVar, envURL)
		t.Setenv("KGRUN_URL_FILE", writeRuntimeURLFile(t, syntheticURL("77777777")))
		t.Setenv("XDG_RUNTIME_DIR", "")

		sec, err := secreturl.Resolve(secreturl.ResolveOptions{ReadStdin: true, Stdin: pr})
		if err != nil {
			t.Fatalf("Resolve error: %v", err)
		}
		if got := secretTargetPath(t, sec); got != envURL+"/ping" {
			t.Fatalf("loaded target %q, want %q", got, envURL+"/ping")
		}
	})
}

func mockPTYCLIServer(t *testing.T) string {
	t.Helper()
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..MOCK_IV_1.MOCK_CT_2.MOCK_TAG_3"
	secPath := "/k/88888888/" + jwe + "/proxy"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"kid-pty"}]`))
		case r.URL.Path == secPath+"/proxy/8080/health":
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case strings.HasPrefix(r.URL.Path, secPath+"/api/kernels/kid-pty/channels"):
			hj, ok := w.(http.Hijacker)
			if !ok {
				return
			}
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			sum := sha1.Sum([]byte(r.Header.Get("Sec-WebSocket-Key") + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
			_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
			_ = rw.Flush()
			raw, err := readStopMockFrame(rw.Reader)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID string `json:"msg_id"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
			}
			_ = json.Unmarshal(raw, &req)
			mi := strings.Index(req.Content.Code, "__KGRUN_EXIT_")
			marker := req.Content.Code[mi : mi+strings.Index(req.Content.Code[mi:], ":")+1]
			bStart := strings.Index(req.Content.Code, "b64decode('") + len("b64decode('")
			bEnd := strings.Index(req.Content.Code[bStart:], "'")
			scriptBytes, _ := base64.StdEncoding.DecodeString(req.Content.Code[bStart : bStart+bEnd])
			script := string(scriptBytes)

			out := "pty-exec-ok"
			switch {
			case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
				out = `{"pid":0,"dmon_pid":0}`
			case strings.Contains(script, "nvidia-smi"):
				out = "100"
			}
			writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "stream"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"name": "stdout", "text": out + "\n" + marker + "0\n"}})
			writeStopMockFrame(conn, map[string]any{"channel": "shell", "header": map[string]any{"msg_type": "execute_reply"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"status": "ok"}})
			writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "status"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"execution_state": "idle"}})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	return srv.URL + secPath
}

const testReexecEnv = "KGRUN_TEST_REEXEC_MAIN"

func TestMain(m *testing.M) {
	if os.Getenv(testReexecEnv) == "1" {
		os.Exit(run(os.Args))
	}
	os.Exit(m.Run())
}

func cleanEnv(extra ...string) []string {
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool {
		return strings.HasPrefix(kv, secreturl.EnvVar+"=") ||
			strings.HasPrefix(kv, "KGRUN_URL_FILE=") ||
			strings.HasPrefix(kv, "XDG_RUNTIME_DIR=") ||
			strings.HasPrefix(kv, testReexecEnv+"=")
	})
	return append(env, extra...)
}

func TestKgrunPTYNonBlockingCommands(t *testing.T) {
	t.Parallel()
	bin, err := os.Executable()
	if err != nil {
		t.Fatalf("os.Executable: %v", err)
	}

	rawURL := mockPTYCLIServer(t)
	urlFile := writeRuntimeURLFile(t, rawURL)
	pidFile := filepath.Join(t.TempDir(), "kgrun.pid")

	ptyCases := []struct {
		name       string
		args       []string
		wantSubstr string
	}{
		{name: "probe_on_pty", args: []string{"probe", "--timeout", "3s"}, wantSubstr: `"ok":true`},
		{name: "stop_on_pty", args: []string{"stop", "--keep-proxy", "--allow-empty-vram", "--pidfile", pidFile, "--timeout", "3s"}, wantSubstr: `"kept_proxy":true`},
		{name: "exec_on_pty", args: []string{"exec", "--timeout", "3s", "--", "echo", "hello"}, wantSubstr: "pty-exec-ok"},
	}

	for _, tc := range ptyCases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, slave := openTestPTY(t)
			ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
			defer cancel()

			cmd := exec.CommandContext(ctx, bin, tc.args...)
			cmd.Env = cleanEnv(testReexecEnv+"=1", "KGRUN_URL_FILE="+urlFile)
			cmd.Stdin = slave
			var stdout, stderr bytes.Buffer
			cmd.Stdout = &stdout
			cmd.Stderr = &stderr

			err := cmd.Run()
			if errors.Is(ctx.Err(), context.DeadlineExceeded) {
				t.Fatalf("%s hung on PTY stdin (stdout=%q stderr=%q)", tc.name, stdout.String(), stderr.String())
			}
			// Note: stop returns exit 1 when mock /proxy/8080/health is 200 OK (HealthDown=false),
			// which still proves it loaded the URL file without blocking and produced JSON output.
			if tc.name != "stop_on_pty" && err != nil {
				t.Fatalf("%s failed: %v (stdout=%q stderr=%q)", tc.name, err, stdout.String(), stderr.String())
			}
			if !strings.Contains(stdout.String(), tc.wantSubstr) {
				t.Fatalf("%s stdout=%q missing %q (stderr=%q)", tc.name, stdout.String(), tc.wantSubstr, stderr.String())
			}
		})
	}

	t.Run("probe_with_piped_stdin", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "probe", "--read-stdin", "--timeout", "3s")
		cmd.Env = cleanEnv(testReexecEnv + "=1")
		cmd.Stdin = strings.NewReader(rawURL + "\n")
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("piped probe failed: %v (stdout=%q stderr=%q)", err, stdout.String(), stderr.String())
		}
		if !strings.Contains(stdout.String(), `"ok":true`) {
			t.Fatalf("piped probe stdout=%q missing ok:true", stdout.String())
		}
	})

	t.Run("exec_stdin_script_with_url_file", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
		defer cancel()
		cmd := exec.CommandContext(ctx, bin, "exec", "--stdin", "--timeout", "3s")
		cmd.Env = cleanEnv(testReexecEnv+"=1", "KGRUN_URL_FILE="+urlFile)
		cmd.Stdin = strings.NewReader("echo from-stdin\n")
		var stdout, stderr bytes.Buffer
		cmd.Stdout = &stdout
		cmd.Stderr = &stderr
		if err := cmd.Run(); err != nil {
			t.Fatalf("exec --stdin failed: %v (stdout=%q stderr=%q)", err, stdout.String(), stderr.String())
		}
		if !strings.Contains(stdout.String(), "pty-exec-ok") {
			t.Fatalf("exec --stdin stdout=%q missing pty-exec-ok", stdout.String())
		}
	})
}
