package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

type stubWriteCloser struct {
	writeErr error
	closeErr error
	closed   bool
}

func (s *stubWriteCloser) Write(p []byte) (int, error) {
	if s.writeErr != nil {
		return 0, s.writeErr
	}
	return len(p), nil
}

func (s *stubWriteCloser) Close() error {
	s.closed = true
	return s.closeErr
}

func TestUpStdinPipeWriteAndCloseFailure(t *testing.T) {
	sec, err := secreturl.Parse("https://kkb-production.jupyter-proxy.kaggle.net" + upLifePath)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("defaultUpWriteSecret_checks_write_and_close_errors", func(t *testing.T) {
		w1 := &stubWriteCloser{writeErr: errors.New("broken pipe")}
		if err := defaultUpWriteSecret(sec, w1); err == nil || !w1.closed {
			t.Fatalf("write error case: err=%v closed=%v", err, w1.closed)
		}
		w2 := &stubWriteCloser{closeErr: errors.New("close failed")}
		if err := defaultUpWriteSecret(sec, w2); err == nil || !w2.closed {
			t.Fatalf("close error case: err=%v closed=%v", err, w2.closed)
		}
		w3 := &stubWriteCloser{}
		if err := defaultUpWriteSecret(sec, w3); err != nil || !w3.closed {
			t.Fatalf("ok case: err=%v closed=%v", err, w3.closed)
		}
	})

	t.Run("runUp_fails_and_cleans_up_child_on_stdin_error", func(t *testing.T) {
		bin := buildTestKgrunBinary(t)
		rawURL := startMockUpstream(t, okModelsUpstreamHandler)
		listenAddr := reserveFreeLoopbackAddr(t)

		dir := t.TempDir()
		pidPath := filepath.Join(dir, "kgrun.pid")
		logPath := filepath.Join(dir, "kgrun.log")

		t.Setenv(secreturl.EnvVar, rawURL)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv("XDG_RUNTIME_DIR", "")
		t.Setenv("KGRUN_NO_SYSTEMD", "1")
		t.Setenv("KGRUN_RUNS_DIR", filepath.Join(dir, "runs"))

		origExe, origWrite := upExecutable, upWriteSecret
		upExecutable = func() (string, error) { return bin, nil }
		upWriteSecret = func(_ *secreturl.SecretURL, pw io.WriteCloser) error {
			_ = pw.Close()
			return errors.New("injected stdin write error")
		}
		t.Cleanup(func() {
			upExecutable = origExe
			upWriteSecret = origWrite
		})

		code, logOut, _ := captureRunUp(t, []string{
			"--skip-bootstrap",
			"--listen", listenAddr,
			"--pidfile", pidPath,
			"--log", logPath,
		})
		if code != 1 {
			t.Fatalf("expected exit 1 on stdin failure, got %d (log=%q)", code, logOut)
		}
		if _, statErr := os.Stat(pidPath); !os.IsNotExist(statErr) {
			t.Fatalf("expected no pidfile on stdin error, stat err=%v", statErr)
		}
		assertNoReadyFiles(t, dir)
		assertPortFree(t, listenAddr)
	})
}

func TestFakeSystemdHelperProcess(t *testing.T) {
	if os.Getenv("KGRUN_TEST_FAKE_SYSTEMD") != "1" {
		return
	}
	listenAddr := os.Getenv("KGRUN_TEST_FAKE_LISTEN")
	markerPath := os.Getenv("KGRUN_TEST_FAKE_MARKER")
	ln, err := net.Listen("tcp", listenAddr)
	if err != nil {
		os.Exit(2)
	}
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGTERM)
	<-sigCh
	time.Sleep(120 * time.Millisecond)
	_ = ln.Close()
	_ = os.WriteFile(markerPath, []byte("drained\n"), 0o600)
	os.Exit(0)
}

func TestUpSystemdFallbackDrainsBeforeSetsid(t *testing.T) {
	bin := buildTestKgrunBinary(t)
	rawURL := startMockUpstream(t, okModelsUpstreamHandler)
	listenAddr := reserveFreeLoopbackAddr(t)

	dir := t.TempDir()
	pidPath := filepath.Join(dir, "kgrun.pid")
	logPath := filepath.Join(dir, "kgrun.log")
	markerPath := filepath.Join(dir, "systemd-drained.marker")
	fakeBinDir := filepath.Join(dir, "bin")
	if err := os.MkdirAll(fakeBinDir, 0o700); err != nil {
		t.Fatal(err)
	}
	testBin, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	fakeSD := filepath.Join(fakeBinDir, "systemd-run")
	script := fmt.Sprintf("#!/bin/sh\nexec %q -test.run=^TestFakeSystemdHelperProcess$\n", testBin)
	if err := os.WriteFile(fakeSD, []byte(script), 0o700); err != nil {
		t.Fatal(err)
	}

	t.Setenv(secreturl.EnvVar, rawURL)
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv("XDG_RUNTIME_DIR", "")
	t.Setenv("KGRUN_NO_SYSTEMD", "0")
	t.Setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/tmp/fake-bus")
	t.Setenv("PATH", fakeBinDir+string(os.PathListSeparator)+os.Getenv("PATH"))
	t.Setenv("KGRUN_RUNS_DIR", filepath.Join(dir, "runs"))
	t.Setenv("KGRUN_TEST_FAKE_SYSTEMD", "1")
	t.Setenv("KGRUN_TEST_FAKE_LISTEN", listenAddr)
	t.Setenv("KGRUN_TEST_FAKE_MARKER", markerPath)
	t.Cleanup(func() { _, _ = stopLocalProxy(pidPath) })

	origExe, origReadyTO := upExecutable, upReadyTimeout
	upExecutable = func() (string, error) { return bin, nil }
	upReadyTimeout = 250 * time.Millisecond
	t.Cleanup(func() {
		upExecutable = origExe
		upReadyTimeout = origReadyTO
	})

	origStdout := os.Stdout
	rOut, wOut, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = wOut
	t.Cleanup(func() {
		os.Stdout = origStdout
		_ = rOut.Close()
		_ = wOut.Close()
	})

	code, logOut, _ := captureRunUp(t, []string{
		"--skip-bootstrap",
		"--listen", listenAddr,
		"--pidfile", pidPath,
		"--log", logPath,
	})
	_ = wOut.Close()
	os.Stdout = origStdout
	outBytes, _ := io.ReadAll(rOut)

	if code != 0 {
		t.Fatalf("expected setsid fallback to succeed after systemd drain, got exit=%d (log=%q stdout=%q)", code, logOut, string(outBytes))
	}
	if _, err := os.Stat(markerPath); err != nil {
		t.Fatalf("expected systemd child to fully exit before setsid fallback: %v", err)
	}
	var resp upResponse
	if err := json.Unmarshal(outBytes, &resp); err != nil || !resp.Ready {
		t.Fatalf("expected ready JSON response, err=%v resp=%+v raw=%q", err, resp, string(outBytes))
	}
	assertNoReadyFiles(t, dir)
}

func TestUpSignalCancellationCleansUpChild(t *testing.T) {
	bin := buildTestKgrunBinary(t)
	for _, sig := range []syscall.Signal{syscall.SIGINT, syscall.SIGTERM} {
		t.Run(sig.String(), func(t *testing.T) {
			hitModels := make(chan struct{}, 1)
			unblock := make(chan struct{})
			t.Cleanup(func() { close(unblock) })

			rawURL := startMockUpstream(t, func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == upLifePath+"/proxy/8080/v1/models" {
					select {
					case hitModels <- struct{}{}:
					default:
					}
					select {
					case <-unblock:
					case <-r.Context().Done():
					}
					return
				}
				w.WriteHeader(http.StatusOK)
			})
			listenAddr := reserveFreeLoopbackAddr(t)

			dir := t.TempDir()
			pidPath := filepath.Join(dir, "kgrun.pid")
			logPath := filepath.Join(dir, "kgrun.log")

			cmd := exec.Command(bin, "up", "--skip-bootstrap", "--listen", listenAddr, "--pidfile", pidPath, "--log", logPath)
			cmd.Env = cleanEnv(
				secreturl.EnvVar+"="+rawURL,
				"KGRUN_NO_SYSTEMD=1",
				"KGRUN_RUNS_DIR="+filepath.Join(dir, "runs"),
			)
			var stdout, stderr bytes.Buffer
			cmd.Stdout, cmd.Stderr = &stdout, &stderr
			if err := cmd.Start(); err != nil {
				t.Fatalf("start kgrun up: %v", err)
			}

			select {
			case <-hitModels:
			case <-time.After(5 * time.Second):
				_ = cmd.Process.Kill()
				t.Fatalf("timed out waiting for /v1/models probe (stderr=%q)", stderr.String())
			}

			if err := cmd.Process.Signal(sig); err != nil {
				t.Fatalf("send %v: %v", sig, err)
			}
			waitCh := make(chan error, 1)
			go func() { waitCh <- cmd.Wait() }()

			select {
			case err := <-waitCh:
				if err == nil {
					t.Fatalf("expected non-zero exit after %v", sig)
				}
			case <-time.After(5 * time.Second):
				_ = cmd.Process.Kill()
				t.Fatalf("kgrun up did not exit promptly after %v", sig)
			}

			if _, statErr := os.Stat(pidPath); !os.IsNotExist(statErr) {
				t.Fatalf("expected pidfile removed after %v, stat err=%v", sig, statErr)
			}
			assertNoReadyFiles(t, dir)
			assertPortFree(t, listenAddr)
		})
	}
}

func TestQualifySignalCancellation(t *testing.T) {
	for _, sig := range []syscall.Signal{syscall.SIGINT, syscall.SIGTERM} {
		t.Run(sig.String(), func(t *testing.T) {
			started := make(chan struct{})
			canceled := make(chan struct{})

			origRun := qualifyRunE2E
			qualifyRunE2E = func(ctx context.Context, _ qualify.E2EOptions, _ qualify.QualifyVMRunner) (map[string]any, int, error) {
				close(started)
				<-ctx.Done()
				close(canceled)
				return nil, 1, ctx.Err()
			}
			t.Cleanup(func() { qualifyRunE2E = origRun })

			_, f := buildQualifyFlagSet()
			*f.profile = "phase2"
			*f.model = "test-model"

			var logBuf bytes.Buffer
			origLog := stderrLog
			stderrLog = newLogger(&logBuf)
			t.Cleanup(func() { stderrLog = origLog })

			done := make(chan int, 1)
			go func() {
				done <- runQualifyWithFlags(f)
			}()

			select {
			case <-started:
			case <-time.After(2 * time.Second):
				t.Fatal("qualifyRunE2E did not start")
			}

			if err := syscall.Kill(os.Getpid(), sig); err != nil {
				t.Fatalf("send %v: %v", sig, err)
			}

			select {
			case <-canceled:
			case <-time.After(2 * time.Second):
				t.Fatalf("qualifyRunE2E context was not canceled on %v", sig)
			}
			select {
			case code := <-done:
				if code != 1 {
					t.Fatalf("expected exit 1 on %v, got %d", sig, code)
				}
			case <-time.After(2 * time.Second):
				t.Fatalf("runQualifyWithFlags did not return after %v", sig)
			}
		})
	}
}
