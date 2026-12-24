package tests

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testJWE = "sent1.sent2.sent3.sent4.sent5"

func buildKgrun(t *testing.T) string {
	t.Helper()
	bin := filepath.Join(t.TempDir(), "kgrun")
	cmd := exec.Command("go", "build", "-o", bin, "../cmd/kgrun")
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("build kgrun failed: %v\n%s", err, out)
	}
	return bin
}

func baseEnvWithoutURL() []string {
	var env []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, secreturl.EnvVar+"=") {
			env = append(env, kv)
		}
	}
	return env
}

func runKgrun(t *testing.T, bin string, env []string, stdin string, args ...string) (string, string, int) {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, bin, args...)
	cmd.Env = env
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	code := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			code = ee.ExitCode()
		} else {
			t.Fatalf("run kgrun %v failed: %v", args, err)
		}
	}
	return stdout.String(), stderr.String(), code
}

func assertNoSecretLeak(t *testing.T, rawURL, stdout, stderr string) {
	t.Helper()
	for _, leak := range []string{testJWE, rawURL} {
		if leak != "" && (strings.Contains(stdout, leak) || strings.Contains(stderr, leak)) {
			t.Fatalf("secret leaked in output (stdout=%q stderr=%q)", stdout, stderr)
		}
	}
}

func newMockKaggle(t *testing.T, handler http.HandlerFunc) (*httptest.Server, string) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return srv, srv.URL + "/k/123/" + testJWE + "/proxy"
}

func TestProbeRunHealthyAndUnreachable(t *testing.T) {
	_, rawURL := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			http.Error(w, "missing UA", http.StatusForbidden)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/api/kernels") || strings.HasSuffix(r.URL.Path, "/proxy/8080/health") {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"ok":true}`))
			return
		}
		http.NotFound(w, r)
	})
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatalf("parse: %v", err)
	}
	rep := probe.Run(context.Background(), sec, nil)
	if !rep.OK || !rep.Kernels.OK || !rep.Health.OK {
		t.Fatalf("expected healthy report, got %+v", rep)
	}

	dead, deadURL := newMockKaggle(t, func(http.ResponseWriter, *http.Request) {})
	dead.Close()
	deadSec, err := secreturl.Parse(deadURL)
	if err != nil {
		t.Fatalf("parse dead: %v", err)
	}
	bad := probe.Run(context.Background(), deadSec, nil)
	if bad.OK || !bad.Kernels.SessionExpired || !bad.Health.SessionExpired {
		t.Fatalf("expected expired report on unreachable server, got %+v", bad)
	}
	if strings.Contains(bad.Kernels.Error, testJWE) || strings.Contains(bad.Health.Error, testJWE) ||
		strings.Contains(bad.Kernels.Error, deadURL) || strings.Contains(bad.Health.Error, deadURL) {
		t.Fatalf("secret leaked in probe errors: %+v", bad)
	}
}

func TestCLIProbeEnvAndStdin(t *testing.T) {
	bin := buildKgrun(t)
	_, rawURL := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			http.Error(w, "missing UA", http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{}`))
	})

	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
	stdout, stderr, code := runKgrun(t, bin, env, "", "probe")
	if code != 0 {
		t.Fatalf("probe via env exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var rep probe.Report
	if err := json.Unmarshal([]byte(stdout), &rep); err != nil {
		t.Fatalf("invalid json %q: %v", stdout, err)
	}
	if !rep.OK || !rep.Kernels.OK || !rep.Health.OK {
		t.Fatalf("unexpected report: %+v", rep)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)

	stdout, stderr, code = runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n", "probe")
	if code != 0 {
		t.Fatalf("probe via stdin exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	rep = probe.Report{}
	if err := json.Unmarshal([]byte(stdout), &rep); err != nil {
		t.Fatalf("invalid json %q: %v", stdout, err)
	}
	if !rep.OK {
		t.Fatalf("unexpected stdin report: %+v", rep)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
}

func TestCLIProbeExpiredCases(t *testing.T) {
	bin := buildKgrun(t)
	cases := []struct {
		name    string
		handler http.HandlerFunc
		close   bool
	}{
		{"404", func(w http.ResponseWriter, r *http.Request) { w.WriteHeader(http.StatusNotFound) }, false},
		{"302", func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, "https://example.invalid/k/9/"+testJWE+"/login", http.StatusFound)
		}, false},
		{"html", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte("<html>login</html>"))
		}, false},
		{"unreachable", func(http.ResponseWriter, *http.Request) {}, true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, rawURL := newMockKaggle(t, tc.handler)
			if tc.close {
				srv.Close()
			}
			env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
			stdout, stderr, code := runKgrun(t, bin, env, "", "probe")
			if code != 1 {
				t.Fatalf("expected exit 1, got %d stdout=%q stderr=%q", code, stdout, stderr)
			}
			var rep probe.Report
			if err := json.Unmarshal([]byte(stdout), &rep); err != nil {
				t.Fatalf("invalid json %q: %v", stdout, err)
			}
			if rep.OK || !rep.Kernels.SessionExpired || !rep.Health.SessionExpired {
				t.Fatalf("expected session_expired=true, got %+v", rep)
			}
			assertNoSecretLeak(t, rawURL, stdout, stderr)
		})
	}
}

func TestCLIArgAndListenValidation(t *testing.T) {
	bin := buildKgrun(t)
	rawURL := "http://127.0.0.1:1/k/123/" + testJWE + "/proxy"
	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)

	badArgs := [][]string{
		{},
		{"unknown"},
		{"probe", "extra"},
		{"serve", "extra"},
		{"probe", rawURL},
		{"probe", "--url", rawURL},
		{"probe", testJWE},
		{"serve", "--listen", "0.0.0.0:18080"},
		{"serve", "--listen", ":18080"},
	}
	for _, args := range badArgs {
		stdout, stderr, code := runKgrun(t, bin, env, "", args...)
		if code == 0 {
			t.Fatalf("expected non-zero exit for args=%v, got 0 (stdout=%q stderr=%q)", args, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
	}
}

func TestCLIServeStartAndGracefulShutdown(t *testing.T) {
	bin := buildKgrun(t)
	_, rawURL := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	for _, sig := range []os.Signal{syscall.SIGTERM, syscall.SIGINT} {
		t.Run(sig.String(), func(t *testing.T) {
			ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
			defer cancel()
			cmd := exec.CommandContext(ctx, bin, "serve", "--listen", "127.0.0.1:0")
			cmd.Env = append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
			var stdout bytes.Buffer
			cmd.Stdout = &stdout
			stderrPipe, err := cmd.StderrPipe()
			if err != nil {
				t.Fatalf("stderr pipe: %v", err)
			}
			if err := cmd.Start(); err != nil {
				t.Fatalf("start: %v", err)
			}
			lineCh := make(chan string, 1)
			var stderrBuf bytes.Buffer
			go func() {
				sc := bufio.NewScanner(stderrPipe)
				first := true
				for sc.Scan() {
					line := sc.Text()
					stderrBuf.WriteString(line + "\n")
					if first {
						first = false
						lineCh <- line
					}
				}
				if first {
					lineCh <- ""
				}
			}()
			select {
			case line := <-lineCh:
				if !strings.HasPrefix(line, "kgrun listening on 127.0.0.1:") {
					t.Fatalf("unexpected startup line: %q", line)
				}
			case <-time.After(5 * time.Second):
				_ = cmd.Process.Kill()
				t.Fatal("timed out waiting for startup line")
			}
			if err := cmd.Process.Signal(sig); err != nil {
				t.Fatalf("signal %v: %v", sig, err)
			}
			if err := cmd.Wait(); err != nil {
				t.Fatalf("expected clean exit 0 on %v, got %v (stderr=%q)", sig, err, stderrBuf.String())
			}
			assertNoSecretLeak(t, rawURL, stdout.String(), stderrBuf.String())
		})
	}
}
