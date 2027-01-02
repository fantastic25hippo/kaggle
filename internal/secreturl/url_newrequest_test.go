package secreturl_test

import (
	"context"
	"net/http"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestNewRequestStructURLBuildingAndValidation(t *testing.T) {
	const (
		jwe      = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"
		basePath = "/k/12345678/" + jwe + "/proxy"
	)
	u, err := secreturl.Parse("http://127.0.0.1:9999" + basePath)
	if err != nil {
		t.Fatalf("Parse: %v", err)
	}

	// Legitimate paths preserve base path and raw query.
	req, err := u.NewRequest(context.Background(), http.MethodGet, "/proxy/8080/v1/models", "foo=bar&x=1%202", nil)
	if err != nil {
		t.Fatalf("NewRequest valid: %v", err)
	}
	if req.URL.Path != basePath+"/proxy/8080/v1/models" {
		t.Fatalf("Path = %q, want %q", req.URL.Path, basePath+"/proxy/8080/v1/models")
	}
	if req.URL.RawQuery != "foo=bar&x=1%202" {
		t.Fatalf("RawQuery = %q, want %q", req.URL.RawQuery, "foo=bar&x=1%202")
	}
	if req.Header.Get("User-Agent") != secreturl.UserAgent {
		t.Fatalf("User-Agent = %q, want %q", req.Header.Get("User-Agent"), secreturl.UserAgent)
	}

	// Percent-encoded traversal/delimiter characters in relPath must NOT be decoded a second time.
	noDoubleDecode := []string{
		"/proxy/8080/v1/%2e%2e/%2e%2e/api/kernels",
		"/proxy/8080/v1/%252e%252e/%252e%252e/api/kernels",
		"/proxy/8080/v1/%20/%252e%252e/%252e%252e/api/kernels",
		"/proxy/8080/v1/models%3fcanary=1",
		"/proxy/8080/v1/models%23frag",
		"/proxy/8080/v1/models%2f..%2fapi/kernels",
	}
	for _, rel := range noDoubleDecode {
		req, err := u.NewRequest(context.Background(), http.MethodGet, rel, "", nil)
		if err != nil {
			t.Fatalf("NewRequest(%q) unexpected error: %v", rel, err)
		}
		if req.URL.RawQuery != "" {
			t.Fatalf("NewRequest(%q) injected RawQuery=%q", rel, req.URL.RawQuery)
		}
		if req.URL.Fragment != "" {
			t.Fatalf("NewRequest(%q) injected Fragment=%q", rel, req.URL.Fragment)
		}
		if !strings.HasPrefix(req.URL.Path, basePath+"/proxy/8080/") {
			t.Fatalf("NewRequest(%q) escaped prefix: Path=%q", rel, req.URL.Path)
		}
		if strings.Contains(req.URL.Path, "/../") || strings.Contains(req.URL.RequestURI(), "/../") {
			t.Fatalf("NewRequest(%q) emitted traversal: Path=%q RequestURI=%q", rel, req.URL.Path, req.URL.RequestURI())
		}
		if strings.Contains(req.URL.RequestURI(), "?") {
			t.Fatalf("NewRequest(%q) emitted query delimiter in RequestURI=%q", rel, req.URL.RequestURI())
		}
	}

	// Literal traversal, query/fragment delimiters, backslashes, and control characters must be rejected.
	invalidPaths := []string{
		"/proxy/8080/v1/../api/kernels",
		"../api/kernels",
		"/proxy/8080/v1/models?canary=1",
		"/proxy/8080/v1/models#frag",
		`/proxy/8080/v1/..\api/kernels`,
		"/proxy/8080/v1/models\r\n",
		"/proxy/8080/v1/models\x00",
		"/proxy/8080/v1/models\x7f",
	}
	for _, rel := range invalidPaths {
		req, err := u.NewRequest(context.Background(), http.MethodGet, rel, "", nil)
		if err == nil {
			t.Fatalf("NewRequest(%q) expected error, got req=%v", rel, req.URL.RequestURI())
		}
		if strings.Contains(err.Error(), jwe) {
			t.Fatalf("NewRequest(%q) error leaked JWE: %v", rel, err)
		}
	}

	// Invalid query (fragment or control char) must be rejected without leaking JWE.
	for _, q := range []string{"a=1#frag", "a=1\r\n", "a=1\x00"} {
		if _, err := u.NewRequest(context.Background(), http.MethodGet, "/proxy/8080/v1/models", q, nil); err == nil {
			t.Fatalf("NewRequest with rawQuery=%q expected error", q)
		} else if strings.Contains(err.Error(), jwe) {
			t.Fatalf("NewRequest rawQuery=%q error leaked JWE: %v", q, err)
		}
	}

	// Invalid HTTP method error must still be scrubbed.
	if _, err := u.NewRequest(context.Background(), "BAD METHOD", "/proxy/8080/health", "", nil); err == nil {
		t.Fatalf("expected error for invalid HTTP method")
	} else if strings.Contains(err.Error(), jwe) {
		t.Fatalf("invalid method error leaked JWE: %v", err)
	}
}
