package tests

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"regexp"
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
	return sharedKgrunBin(t)
}

func baseEnvWithoutURL() []string {
	var env []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, secreturl.EnvVar+"=") ||
			strings.HasPrefix(kv, "KGRUN_URL_FILE=") ||
			strings.HasPrefix(kv, "XDG_RUNTIME_DIR=") ||
			strings.HasPrefix(kv, "DBUS_SESSION_BUS_ADDRESS=") ||
			strings.HasPrefix(kv, "KGRUN_NO_SYSTEMD=") ||
			strings.HasPrefix(kv, "XDG_STATE_HOME=") ||
			strings.HasPrefix(kv, "KGRUN_RUNS_DIR=") {
			continue
		}
		env = append(env, kv)
	}
	env = append(env, "KGRUN_NO_SYSTEMD=1")
	if stateHome := os.Getenv("XDG_STATE_HOME"); stateHome != "" {
		env = append(env, "XDG_STATE_HOME="+stateHome)
	}
	if runsDir := os.Getenv("KGRUN_RUNS_DIR"); runsDir != "" {
		env = append(env, "KGRUN_RUNS_DIR="+runsDir)
	}
	return env
}

func TestBaseEnvWithoutURLIsolatesURLEnv(t *testing.T) {
	t.Parallel()
	noSystemd := false
	for _, kv := range baseEnvWithoutURL() {
		for _, prefix := range []string{secreturl.EnvVar + "=", "KGRUN_URL_FILE=", "XDG_RUNTIME_DIR=", "DBUS_SESSION_BUS_ADDRESS="} {
			if strings.HasPrefix(kv, prefix) {
				t.Fatalf("baseEnvWithoutURL leaked %q", prefix)
			}
		}
		if kv == "KGRUN_NO_SYSTEMD=1" {
			noSystemd = true
		}
	}
	if !noSystemd {
		t.Fatalf("baseEnvWithoutURL must set KGRUN_NO_SYSTEMD=1")
	}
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

var utcTimeRe = regexp.MustCompile(`(?:^| )time=\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z(?: |$)`)

func assertUTCTimestamp(t *testing.T, label, line string) {
	t.Helper()
	if !utcTimeRe.MatchString(line) {
		t.Fatalf("%s missing UTC RFC3339 timestamp: %q", label, line)
	}
}

func serveAddrFromStartupLine(t *testing.T, line string) string {
	t.Helper()
	assertUTCTimestamp(t, "serve startup", line)
	for _, want := range []string{"level=INFO", "event=serve_listen", "kgrun listening on 127.0.0.1:"} {
		if !strings.Contains(line, want) {
			t.Fatalf("startup line missing %q: %q", want, line)
		}
	}
	var addr string
	for _, f := range strings.Fields(line) {
		if v, ok := strings.CutPrefix(f, "listen="); ok {
			addr = v
		}
	}
	if addr == "" || !strings.Contains(line, "kgrun listening on "+addr) {
		t.Fatalf("startup line missing address/listen field: %q", line)
	}
	return addr
}

func findLogLine(t *testing.T, text, event string) string {
	t.Helper()
	for _, l := range strings.Split(text, "\n") {
		if strings.Contains(l, "event="+event) {
			return l
		}
	}
	t.Fatalf("missing log event %s in:\n%s", event, text)
	return ""
}

func isProcessAlive(pid int) bool {
	if syscall.Kill(pid, 0) != nil {
		return false
	}
	b, err := os.ReadFile(fmt.Sprintf("/proc/%d/status", pid))
	return err != nil || !strings.Contains(string(b), "State:\tZ")
}

func newMockCLIServer(t *testing.T, handler http.HandlerFunc) (*httptest.Server, string) {
	t.Helper()
	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)
	return srv, srv.URL + "/k/123/" + testJWE + "/proxy"
}

func TestProbeRunHealthyAndUnreachable(t *testing.T) {
	t.Parallel()
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			http.Error(w, "missing UA", http.StatusForbidden)
			return
		}
		if strings.HasSuffix(r.URL.Path, "/api/kernels") {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`[]`))
			return
		}
		if strings.HasSuffix(r.URL.Path, "/proxy/8080/health") {
			w.Header().Set("Content-Type", "application/json")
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

	dead, deadURL := newMockCLIServer(t, func(http.ResponseWriter, *http.Request) {})
	dead.Close()
	deadSec, err := secreturl.Parse(deadURL)
	if err != nil {
		t.Fatalf("parse dead: %v", err)
	}
	bad := probe.Run(context.Background(), deadSec, nil)
	if bad.OK || bad.Class != probe.ClassTransport || bad.Kernels.Class != probe.ClassTransport || bad.Health.Class != probe.ClassTransport || bad.Kernels.SessionExpired || bad.Health.SessionExpired {
		t.Fatalf("expected transport error report on unreachable server, got %+v", bad)
	}
	if strings.Contains(bad.Kernels.Error, testJWE) || strings.Contains(bad.Health.Error, testJWE) ||
		strings.Contains(bad.Kernels.Error, deadURL) || strings.Contains(bad.Health.Error, deadURL) {
		t.Fatalf("secret leaked in probe errors: %+v", bad)
	}
}

func TestCLIProbeEnvAndStdin(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			http.Error(w, "missing UA", http.StatusForbidden)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/api/kernels") {
			_, _ = w.Write([]byte(`[]`))
			return
		}
		_, _ = w.Write([]byte(`{"status":"ok"}`))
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

	stdout, stderr, code = runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n", "probe", "--read-stdin")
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
	t.Parallel()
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
			t.Parallel()
			srv, rawURL := newMockCLIServer(t, tc.handler)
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
			if tc.close {
				if rep.OK || rep.Class != probe.ClassTransport || rep.Kernels.SessionExpired || rep.Health.SessionExpired {
					t.Fatalf("expected class=transport session_expired=false, got %+v", rep)
				}
			} else if rep.OK || !rep.Kernels.SessionExpired || !rep.Health.SessionExpired {
				t.Fatalf("expected session_expired=true, got %+v", rep)
			}
			assertNoSecretLeak(t, rawURL, stdout, stderr)
		})
	}
}

func TestCLIArgAndListenValidation(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	rawURL := "http://127.0.0.1:1/k/123/" + testJWE + "/proxy"
	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)

	badArgs := [][]string{
		{},
		{"unknown"},
		{"probe", "extra"},
		{"serve", "extra"},
		{"save-url", "extra"},
		{"save-url", "--bad"},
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
