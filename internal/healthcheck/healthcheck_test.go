package healthcheck_test

import (
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/healthcheck"
)

func makeResp(status int, contentType, body string) *http.Response {
	h := http.Header{}
	if contentType != "" {
		h.Set("Content-Type", contentType)
	}
	return &http.Response{
		StatusCode: status,
		Header:     h,
		Body:       io.NopCloser(strings.NewReader(body)),
	}
}

func TestValidateHealthResponse(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name        string
		resp        *http.Response
		wantErr     bool
		errContains string
	}{
		{
			name: "status ok",
			resp: makeResp(http.StatusOK, "application/json", `{"status":"ok"}`),
		},
		{
			name: "status OK uppercase with charset",
			resp: makeResp(http.StatusOK, "application/json; charset=utf-8", `{"status":"OK","slots_idle":2}`),
		},
		{
			name: "ok true",
			resp: makeResp(http.StatusOK, "application/json", `{"ok":true}`),
		},
		{
			name: "status ok and ok true",
			resp: makeResp(http.StatusOK, "application/json", `{"status":"Ok","ok":true}`),
		},
		{
			name:    "nil response",
			resp:    nil,
			wantErr: true,
		},
		{
			name:    "nil body",
			resp:    &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": []string{"application/json"}}},
			wantErr: true,
		},
		{
			name:    "status 204 rejected",
			resp:    makeResp(http.StatusNoContent, "application/json", `{"status":"ok"}`),
			wantErr: true,
		},
		{
			name:    "status 503 rejected",
			resp:    makeResp(http.StatusServiceUnavailable, "application/json", `{"error":{"code":503,"message":"loading model"}}`),
			wantErr: true,
		},
		{
			name:    "missing content-type",
			resp:    makeResp(http.StatusOK, "", `{"status":"ok"}`),
			wantErr: true,
		},
		{
			name:    "plain text content-type",
			resp:    makeResp(http.StatusOK, "text/plain", `{"status":"ok"}`),
			wantErr: true,
		},
		{
			name:    "html content-type",
			resp:    makeResp(http.StatusOK, "text/html; charset=utf-8", `<html>ok</html>`),
			wantErr: true,
		},
		{
			name:    "non-exact json media type",
			resp:    makeResp(http.StatusOK, "application/json-patch+json", `{"status":"ok"}`),
			wantErr: true,
		},
		{
			name:    "empty object",
			resp:    makeResp(http.StatusOK, "application/json", `{}`),
			wantErr: true,
		},
		{
			name:    "empty array",
			resp:    makeResp(http.StatusOK, "application/json", `[]`),
			wantErr: true,
		},
		{
			name:    "null",
			resp:    makeResp(http.StatusOK, "application/json", `null`),
			wantErr: true,
		},
		{
			name:    "loading model status",
			resp:    makeResp(http.StatusOK, "application/json", `{"status":"loading model"}`),
			wantErr: true,
		},
		{
			name:    "error status",
			resp:    makeResp(http.StatusOK, "application/json", `{"status":"error"}`),
			wantErr: true,
		},
		{
			name:    "ok false",
			resp:    makeResp(http.StatusOK, "application/json", `{"ok":false}`),
			wantErr: true,
		},
		{
			name:    "ok string true rejected",
			resp:    makeResp(http.StatusOK, "application/json", `{"ok":"true"}`),
			wantErr: true,
		},
		{
			name:    "status ok with ok false contradictory",
			resp:    makeResp(http.StatusOK, "application/json", `{"status":"ok","ok":false}`),
			wantErr: true,
		},
		{
			name:    "status error with ok true contradictory",
			resp:    makeResp(http.StatusOK, "application/json", `{"status":"error","ok":true}`),
			wantErr: true,
		},
		{
			name:    "error object without status or ok",
			resp:    makeResp(http.StatusOK, "application/json", `{"error":{"code":503,"message":"loading"}}`),
			wantErr: true,
		},
		{
			name:    "malformed json",
			resp:    makeResp(http.StatusOK, "application/json", `not json`),
			wantErr: true,
		},
		{
			name:    "trailing garbage after json",
			resp:    makeResp(http.StatusOK, "application/json", `{"status":"ok"} trailing`),
			wantErr: true,
		},
		{
			name:    "oversized body",
			resp:    makeResp(http.StatusOK, "application/json", `{"status":"ok","pad":"`+strings.Repeat("a", int(healthcheck.MaxBodyBytes))+`"}`),
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := healthcheck.ValidateHealthResponse(tc.resp)
			if tc.wantErr && err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("expected nil error, got %v", err)
			}
		})
	}
}

func TestValidateKernelsResponse(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name    string
		resp    *http.Response
		wantErr bool
	}{
		{
			name: "empty array",
			resp: makeResp(http.StatusOK, "application/json", `[]`),
		},
		{
			name: "kernel list with charset",
			resp: makeResp(http.StatusOK, "application/json; charset=utf-8", `[{"id":"kid-1","name":"python3"}]`),
		},
		{
			name:    "non-200 status",
			resp:    makeResp(http.StatusBadGateway, "application/json", `[]`),
			wantErr: true,
		},
		{
			name:    "html content-type",
			resp:    makeResp(http.StatusOK, "text/html", `<html>login</html>`),
			wantErr: true,
		},
		{
			name:    "plain text content-type",
			resp:    makeResp(http.StatusOK, "text/plain", `[]`),
			wantErr: true,
		},
		{
			name:    "json object rejected",
			resp:    makeResp(http.StatusOK, "application/json", `{}`),
			wantErr: true,
		},
		{
			name:    "json null rejected",
			resp:    makeResp(http.StatusOK, "application/json", `null`),
			wantErr: true,
		},
		{
			name:    "plain text body with json header",
			resp:    makeResp(http.StatusOK, "application/json", `payload-to-drain`),
			wantErr: true,
		},
		{
			name:    "trailing json rejected",
			resp:    makeResp(http.StatusOK, "application/json", `[] {}`),
			wantErr: true,
		},
		{
			name:    "oversized body rejected",
			resp:    makeResp(http.StatusOK, "application/json", `["`+strings.Repeat("x", int(healthcheck.MaxBodyBytes))+`"]`),
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := healthcheck.ValidateKernelsResponse(tc.resp)
			if tc.wantErr && err == nil {
				t.Fatalf("expected error, got nil")
			}
			if !tc.wantErr && err != nil {
				t.Fatalf("expected nil error, got %v", err)
			}
		})
	}
}

func TestProcessAlive(t *testing.T) {
	t.Parallel()

	root := t.TempDir()
	writeProcFile := func(pid int, file, content string) {
		t.Helper()
		dir := filepath.Join(root, strconv.Itoa(pid))
		if err := os.MkdirAll(dir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, file), []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}

	writeProcFile(101, "stat", "101 (llama-server) S 1 101 101 0 -1 4194304\n")
	writeProcFile(102, "stat", "102 (my (weird) proc) R 1 102 102 0 -1 4194304\n")
	writeProcFile(103, "stat", "103 (llama-server) Z 1 103 103 0 -1 4194304\n")
	writeProcFile(104, "stat", "104 (llama-server) X 1 104 104 0 -1 4194304\n")
	writeProcFile(105, "stat", "105 (llama-server) x 1 105 105 0 -1 4194304\n")
	writeProcFile(106, "status", "Name:\tllama-server\nUmask:\t0022\nState:\tS (sleeping)\n")
	writeProcFile(107, "status", "Name:\tllama-server\nState:\tZ (zombie)\n")
	writeProcFile(108, "status", "Name:\tllama-server\nState:\tX (dead)\n")
	if err := os.MkdirAll(filepath.Join(root, "109"), 0o755); err != nil {
		t.Fatal(err)
	}

	cases := []struct {
		name string
		pid  int
		want bool
	}{
		{"sleeping stat", 101, true},
		{"running stat with parens in comm", 102, true},
		{"zombie stat", 103, false},
		{"dead X stat", 104, false},
		{"dead x stat", 105, false},
		{"sleeping status fallback", 106, true},
		{"zombie status fallback", 107, false},
		{"dead status fallback", 108, false},
		{"empty proc dir without stat or status", 109, false},
		{"missing pid", 99999, false},
		{"zero pid", 0, false},
		{"negative pid", -1, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := healthcheck.ProcessAlive(root, tc.pid); got != tc.want {
				t.Fatalf("ProcessAlive(%d) = %v, want %v", tc.pid, got, tc.want)
			}
		})
	}
}
