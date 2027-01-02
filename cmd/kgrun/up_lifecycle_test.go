package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	upLifeJWE  = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..UP_IV_0001.UP_CT_0002.UP_TAG_0003"
	upLifePath = "/k/77777777/" + upLifeJWE + "/proxy"
)

var (
	builtKgrunOnce sync.Once
	builtKgrunBin  string
	builtKgrunErr  error
)

func buildTestKgrunBinary(t *testing.T) string {
	t.Helper()
	builtKgrunOnce.Do(func() {
		dir, err := os.MkdirTemp("", "kgrun-up-lifecycle-bin-*")
		if err != nil {
			builtKgrunErr = err
			return
		}
		bin := filepath.Join(dir, "kgrun")
		out, err := exec.Command("go", "build", "-o", bin, ".").CombinedOutput()
		if err != nil {
			builtKgrunErr = fmt.Errorf("go build kgrun: %v\n%s", err, out)
			return
		}
		builtKgrunBin = bin
	})
	if builtKgrunErr != nil {
		t.Fatal(builtKgrunErr)
	}
	return builtKgrunBin
}

func reserveFreeLoopbackAddr(t *testing.T) string {
	t.Helper()
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("reserve free port: %v", err)
	}
	addr := ln.Addr().String()
	_ = ln.Close()
	return addr
}

func assertPortFree(t *testing.T, addr string) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		ln, err := net.Listen("tcp", addr)
		if err == nil {
			_ = ln.Close()
			return
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatalf("port %s is still bound (orphaned proxy?)", addr)
}

func assertNoReadyFiles(t *testing.T, dir string) {
	t.Helper()
	matches, err := filepath.Glob(filepath.Join(dir, ".kgrun-ready-*.json*"))
	if err != nil {
		t.Fatalf("glob ready files: %v", err)
	}
	if len(matches) != 0 {
		t.Fatalf("unexpected leftover readiness files: %v", matches)
	}
}

func startMockUpstream(t *testing.T, handler http.HandlerFunc) string {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return srv.URL + upLifePath
}

func okModelsUpstreamHandler(w http.ResponseWriter, r *http.Request) {
	switch r.URL.Path {
	case upLifePath + "/proxy/8080/v1/models":
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"demo-model"}]}`))
	case upLifePath + "/proxy/8080/health", upLifePath + "/api/kernels":
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`[]`))
	default:
		w.WriteHeader(http.StatusNotFound)
	}
}

func TestServeReadyFileSymlinkProtectionAndValidation(t *testing.T) {
	dir := t.TempDir()
	realTarget := filepath.Join(dir, "real.txt")
	if err := os.WriteFile(realTarget, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	symPath := filepath.Join(dir, "ready.json")
	if err := os.Symlink(realTarget, symPath); err != nil {
		t.Fatal(err)
	}
	if err := writeServeReadyFile(symPath, serveReadyPayload{PID: os.Getpid(), Listen: "127.0.0.1:18080", Nonce: "abc"}); err == nil {
		t.Fatal("expected writeServeReadyFile to refuse symlink target")
	}
	if _, ok := readServeReadyFile(symPath, "abc"); ok {
		t.Fatal("expected readServeReadyFile to refuse symlink target")
	}

	nonce, err := generateLaunchNonce()
	if err != nil {
		t.Fatal(err)
	}
	readyPath, err := createPrivateReadyPath(dir, nonce)
	if err != nil {
		t.Fatal(err)
	}
	fi, err := os.Lstat(readyPath)
	if err != nil {
		t.Fatal(err)
	}
	if fi.Mode().Perm() != 0o600 {
		t.Fatalf("ready path perm=%o, want 0600", fi.Mode().Perm())
	}
	if _, ok := readServeReadyFile(readyPath, nonce); ok {
		t.Fatal("empty ready file should not validate")
	}

	want := serveReadyPayload{PID: os.Getpid(), Listen: "127.0.0.1:18080", Nonce: nonce}
	if err := writeServeReadyFile(readyPath, want); err != nil {
		t.Fatalf("writeServeReadyFile: %v", err)
	}
	if _, ok := readServeReadyFile(readyPath, "wrong-nonce"); ok {
		t.Fatal("mismatched nonce must be rejected")
	}
	got, ok := readServeReadyFile(readyPath, nonce)
	if !ok {
		t.Fatal("expected valid ready file to pass validation")
	}
	if got != want {
		t.Fatalf("got payload %+v, want %+v", got, want)
	}
	raw, err := os.ReadFile(readyPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), "kaggle") || strings.Contains(string(raw), "http") {
		t.Fatalf("ready file must not contain URLs or secrets: %s", raw)
	}
}

func TestUpForeignListenerPortConflict(t *testing.T) {
	bin := buildTestKgrunBinary(t)
	rawURL := startMockUpstream(t, okModelsUpstreamHandler)

	// Foreign HTTP server holding the target port and even answering /v1/models 200 OK.
	foreign := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"data":[{"id":"foreign-model"}]}`))
	}))
	defer foreign.Close()
	foreignAddr := strings.TrimPrefix(foreign.URL, "http://")

	dir := t.TempDir()
	pidPath := filepath.Join(dir, "kgrun.pid")
	logPath := filepath.Join(dir, "kgrun.log")
	runsDir := filepath.Join(dir, "runs")

	cmd := exec.Command(bin, "up", "--skip-bootstrap", "--listen", foreignAddr, "--pidfile", pidPath, "--log", logPath)
	cmd.Env = cleanEnv(
		secreturl.EnvVar+"="+rawURL,
		"KGRUN_NO_SYSTEMD=1",
		"KGRUN_RUNS_DIR="+runsDir,
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr

	err := cmd.Run()
	if err == nil {
		t.Fatalf("expected exit 1 on foreign port conflict, got 0 (stdout=%q stderr=%q)", stdout.String(), stderr.String())
	}
	var exitErr *exec.ExitError
	if !errors.As(err, &exitErr) || exitErr.ExitCode() != 1 {
		t.Fatalf("expected exit code 1, got %v (stderr=%q)", err, stderr.String())
	}
	if _, statErr := os.Stat(pidPath); !os.IsNotExist(statErr) {
		t.Fatalf("expected no pidfile on port conflict, stat err=%v", statErr)
	}
	assertNoReadyFiles(t, dir)
	logBytes, _ := os.ReadFile(logPath)
	if !strings.Contains(string(logBytes), "bind_failed") {
		t.Fatalf("expected child bind_failed in log, got:\n%s", logBytes)
	}
}

func TestUpReadyFileHappyPath(t *testing.T) {
	bin := buildTestKgrunBinary(t)
	rawURL := startMockUpstream(t, okModelsUpstreamHandler)
	listenAddr := reserveFreeLoopbackAddr(t)

	dir := t.TempDir()
	pidPath := filepath.Join(dir, "kgrun.pid")
	logPath := filepath.Join(dir, "kgrun.log")
	runsDir := filepath.Join(dir, "runs")
	t.Cleanup(func() { _, _ = stopLocalProxy(pidPath) })

	cmd := exec.Command(bin, "up", "--skip-bootstrap", "--listen", listenAddr, "--pidfile", pidPath, "--log", logPath)
	cmd.Env = cleanEnv(
		secreturl.EnvVar+"="+rawURL,
		"KGRUN_NO_SYSTEMD=1",
		"KGRUN_RUNS_DIR="+runsDir,
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr

	if err := cmd.Run(); err != nil {
		t.Fatalf("kgrun up failed: %v\nstdout=%s\nstderr=%s", err, stdout.String(), stderr.String())
	}
	var resp upResponse
	if err := json.Unmarshal(stdout.Bytes(), &resp); err != nil {
		t.Fatalf("invalid JSON response: %v (%q)", err, stdout.String())
	}
	if !resp.Ready || !resp.LocalBound || !resp.V1ModelsReady {
		t.Fatalf("expected ready response, got %+v", resp)
	}
	pidBytes, err := os.ReadFile(pidPath)
	if err != nil {
		t.Fatalf("read pidfile: %v", err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(pidBytes)))
	if err != nil || !isProcessAlive(pid) {
		t.Fatalf("expected live pid in pidfile, got %q (err=%v)", string(pidBytes), err)
	}
	assertNoReadyFiles(t, dir)
}

func TestUpPostBindRollbackNotReady(t *testing.T) {
	bin := buildTestKgrunBinary(t)
	rawURL := startMockUpstream(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusServiceUnavailable)
	})
	listenAddr := reserveFreeLoopbackAddr(t)

	dir := t.TempDir()
	pidPath := filepath.Join(dir, "kgrun.pid")
	logPath := filepath.Join(dir, "kgrun.log")
	runsDir := filepath.Join(dir, "runs")

	cmd := exec.Command(bin, "up", "--skip-bootstrap", "--listen", listenAddr, "--pidfile", pidPath, "--log", logPath)
	cmd.Env = cleanEnv(
		secreturl.EnvVar+"="+rawURL,
		"KGRUN_NO_SYSTEMD=1",
		"KGRUN_RUNS_DIR="+runsDir,
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &stdout, &stderr

	err := cmd.Run()
	if err == nil {
		t.Fatalf("expected exit 1 when /v1/models is not ready, got 0 (stdout=%q)", stdout.String())
	}
	var resp upResponse
	if jerr := json.Unmarshal(stdout.Bytes(), &resp); jerr != nil {
		t.Fatalf("expected JSON response on !ready, got %v (%q)", jerr, stdout.String())
	}
	if resp.Ready {
		t.Fatalf("expected resp.Ready=false, got %+v", resp)
	}
	if _, statErr := os.Stat(pidPath); !os.IsNotExist(statErr) {
		t.Fatalf("expected pidfile removed on rollback, stat err=%v", statErr)
	}
	assertNoReadyFiles(t, dir)
	assertPortFree(t, listenAddr)
}

func TestUpPostBindRollbackSyncPiError(t *testing.T) {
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

	origExe, origSync := upExecutable, upSyncPi
	upExecutable = func() (string, error) { return bin, nil }
	upSyncPi = func(string, string, string, int, string, *slog.Logger, *progressReporter) (*config.SyncPiResult, error) {
		return nil, errors.New("injected sync-pi failure")
	}
	t.Cleanup(func() {
		upExecutable = origExe
		upSyncPi = origSync
	})

	code, logOut, _ := captureRunUp(t, []string{
		"--skip-bootstrap", "--install-pi",
		"--listen", listenAddr,
		"--pidfile", pidPath,
		"--log", logPath,
	})
	if code != 1 {
		t.Fatalf("expected exit 1 on syncPiOnUp error, got %d (log=%q)", code, logOut)
	}
	if !strings.Contains(logOut, "injected sync-pi failure") {
		t.Fatalf("expected injected error in log, got %q", logOut)
	}
	if _, statErr := os.Stat(pidPath); !os.IsNotExist(statErr) {
		t.Fatalf("expected pidfile removed on syncPiOnUp rollback, stat err=%v", statErr)
	}
	assertNoReadyFiles(t, dir)
	assertPortFree(t, listenAddr)
}
