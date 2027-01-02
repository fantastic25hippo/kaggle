package main

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"strconv"
	"strings"
	"testing"
)

func healthServer(t *testing.T, status int, contentType, body string) *httptest.Server {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if contentType != "" {
			w.Header().Set("Content-Type", contentType)
		}
		w.WriteHeader(status)
		fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv
}

func withProcStates(t *testing.T, pidStates map[int]string) {
	t.Helper()
	root := t.TempDir()
	for pid, state := range pidStates {
		dir := root + "/" + strconv.Itoa(pid)
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		stat := fmt.Sprintf("%d (llama-server) %s 1 %d %d 0 -1 4194304\n", pid, state, pid, pid)
		if err := os.WriteFile(dir+"/stat", []byte(stat), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	old := procRoot
	procRoot = root
	t.Cleanup(func() { procRoot = old })
}

func withProcRoot(t *testing.T, alivePids ...int) {
	t.Helper()
	states := make(map[int]string, len(alivePids))
	for _, pid := range alivePids {
		states[pid] = "S"
	}
	withProcStates(t, states)
}

func TestHealthCheckPass(t *testing.T) {
	withProcRoot(t, 4242)
	for _, body := range []string{`{"ok":true}`, `{"status":"ok"}`, `{"status":"OK"}`} {
		srv := healthServer(t, 200, "application/json", body)
		if !healthCheckOnce(srv.URL, 4242) {
			t.Fatalf("200 + JSON %s + alive pid must pass", body)
		}
		var out, errb strings.Builder
		if code := runHealthCheck([]string{srv.URL, "4242"}, &out, &errb); code != 0 {
			t.Fatalf("runHealthCheck pass for %s must exit 0, got %d", body, code)
		}
	}
}

func TestHealthCheckFailures(t *testing.T) {
	withProcStates(t, map[int]string{
		4242: "S",
		4343: "Z",
		4444: "X",
	})
	cases := []struct {
		name string
		srv  *httptest.Server
		pid  int
	}{
		{"503", healthServer(t, 503, "application/json", `{"ok":false}`), 4242},
		{"html", healthServer(t, 200, "text/html", `<html></html>`), 4242},
		{"plaintext", healthServer(t, 200, "text/plain", `{"status":"ok"}`), 4242},
		{"badjson", healthServer(t, 200, "application/json", `not json`), 4242},
		{"empty_object", healthServer(t, 200, "application/json", `{}`), 4242},
		{"array", healthServer(t, 200, "application/json", `[]`), 4242},
		{"null", healthServer(t, 200, "application/json", `null`), 4242},
		{"status_error", healthServer(t, 200, "application/json", `{"status":"error"}`), 4242},
		{"status_loading", healthServer(t, 200, "application/json", `{"status":"loading model"}`), 4242},
		{"ok_false", healthServer(t, 200, "application/json", `{"ok":false}`), 4242},
		{"deadpid", healthServer(t, 200, "application/json", `{"ok":true}`), 999999},
		{"zombiepid", healthServer(t, 200, "application/json", `{"ok":true}`), 4343},
		{"deadstatepid", healthServer(t, 200, "application/json", `{"ok":true}`), 4444},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if healthCheckOnce(tc.srv.URL, tc.pid) {
				t.Fatalf("%s must fail", tc.name)
			}
			var out, errb strings.Builder
			if code := runHealthCheck([]string{tc.srv.URL, strconv.Itoa(tc.pid)}, &out, &errb); code == 0 {
				t.Fatalf("%s must exit non-zero", tc.name)
			}
		})
	}
}

func TestHealthCheckUsage(t *testing.T) {
	var out, errb strings.Builder
	if code := runHealthCheck(nil, &out, &errb); code != 2 {
		t.Fatalf("no args must exit 2, got %d", code)
	}
	if code := runHealthCheck([]string{"http://x", "abc"}, &out, &errb); code != 2 {
		t.Fatalf("bad pid must exit 2, got %d", code)
	}
}

func TestMainDispatch(t *testing.T) {
	var out, errb strings.Builder
	if code := run([]string{"version"}, &out, &errb); code != 0 || !strings.Contains(out.String(), "kgrun-vm") {
		t.Fatalf("version dispatch: code=%d out=%q", code, out.String())
	}
	if code := run([]string{"bogus"}, &out, &errb); code != 2 {
		t.Fatalf("unknown subcommand must exit 2, got %d", code)
	}
	if code := run(nil, &out, &errb); code != 2 {
		t.Fatalf("no subcommand must exit 2, got %d", code)
	}
}
