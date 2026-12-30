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

func withProcRoot(t *testing.T, alivePids ...int) {
	t.Helper()
	root := t.TempDir()
	for _, pid := range alivePids {
		if err := os.MkdirAll(root+"/"+strconv.Itoa(pid), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	old := procRoot
	procRoot = root
	t.Cleanup(func() { procRoot = old })
}

func TestHealthCheckPass(t *testing.T) {
	withProcRoot(t, 4242)
	srv := healthServer(t, 200, "application/json", `{"ok":true}`)
	if !healthCheckOnce(srv.URL, 4242) {
		t.Fatal("200 + JSON + alive pid must pass")
	}
	var out, errb strings.Builder
	if code := runHealthCheck([]string{srv.URL, "4242"}, &out, &errb); code != 0 {
		t.Fatalf("runHealthCheck pass must exit 0, got %d", code)
	}
}

func TestHealthCheckFailures(t *testing.T) {
	withProcRoot(t, 4242)
	cases := []struct {
		name string
		srv  *httptest.Server
		pid  int
	}{
		{"503", healthServer(t, 503, "application/json", `{"ok":false}`), 4242},
		{"html", healthServer(t, 200, "text/html", `<html></html>`), 4242},
		{"badjson", healthServer(t, 200, "application/json", `not json`), 4242},
		{"deadpid", healthServer(t, 200, "application/json", `{"ok":true}`), 999999},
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
