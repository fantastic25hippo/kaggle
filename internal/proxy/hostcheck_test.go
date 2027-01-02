package proxy_test

import (
	"bytes"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestLoopbackHostOriginAndContentTypeChecks(t *testing.T) {
	var upstreamHits int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testProxyPath)
	if err != nil {
		t.Fatal(err)
	}
	h, err := proxy.New(proxy.Config{Secret: sec})
	if err != nil {
		t.Fatal(err)
	}

	t.Run("rejects_non_loopback_host", func(t *testing.T) {
		badHosts := []string{
			"evil.example:18080",
			"evil.example",
			"localhost.evil.example:18080",
			"127.0.0.1.evil.example:18080",
			"0.0.0.0:18080",
			"127.0.0.2:18080",
			"",
		}
		for _, host := range badHosts {
			before := upstreamHits
			req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[]}`))
			req.Host = host
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusForbidden {
				t.Fatalf("host %q: expected 403, got %d: %s", host, rec.Code, rec.Body.String())
			}
			if rec.Header().Get("Access-Control-Allow-Origin") != "" {
				t.Fatalf("host %q: unexpected Access-Control-Allow-Origin header", host)
			}
			if upstreamHits != before {
				t.Fatalf("host %q: request must not reach upstream", host)
			}
		}
	})

	t.Run("accepts_valid_loopback_hosts", func(t *testing.T) {
		goodHosts := []string{
			"127.0.0.1:18080",
			"127.0.0.1",
			"localhost:18080",
			"LOCALHOST:18080",
			"localhost",
			"[::1]:18080",
			"[::1]",
			"::1",
		}
		for _, host := range goodHosts {
			req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/health", nil)
			req.Host = host
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("host %q: expected 200, got %d: %s", host, rec.Code, rec.Body.String())
			}
		}
	})

	t.Run("rejects_cross_origin_and_sec_fetch_site", func(t *testing.T) {
		cases := []struct {
			name      string
			origins   []string
			fetchSite []string
		}{
			{"evil_origin", []string{"http://evil.example"}, nil},
			{"null_origin", []string{"null"}, nil},
			{"empty_origin", []string{""}, nil},
			{"origin_with_path", []string{"http://127.0.0.1:18080/foo"}, nil},
			{"origin_subdomain_spoof", []string{"http://localhost.evil.example"}, nil},
			{"multi_origin_one_bad", []string{"http://127.0.0.1:18080", "http://evil.example"}, nil},
			{"sec_fetch_cross_site", nil, []string{"cross-site"}},
			{"sec_fetch_same_site", nil, []string{"same-site"}},
			{"sec_fetch_empty", nil, []string{""}},
			{"combined_csrf", []string{"http://evil.example"}, []string{"cross-site"}},
		}
		for _, tc := range cases {
			before := upstreamHits
			req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[]}`))
			req.Header.Set("Content-Type", "application/json")
			for _, o := range tc.origins {
				req.Header.Add("Origin", o)
			}
			for _, s := range tc.fetchSite {
				req.Header.Add("Sec-Fetch-Site", s)
			}
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusForbidden {
				t.Fatalf("%s: expected 403, got %d: %s", tc.name, rec.Code, rec.Body.String())
			}
			if rec.Header().Get("Access-Control-Allow-Origin") != "" {
				t.Fatalf("%s: unexpected Access-Control-Allow-Origin header", tc.name)
			}
			if upstreamHits != before {
				t.Fatalf("%s: request must not reach upstream", tc.name)
			}
		}
	})

	t.Run("accepts_loopback_origin_and_same_origin_or_none_fetch_site", func(t *testing.T) {
		cases := []struct {
			origin    string
			fetchSite string
		}{
			{"http://127.0.0.1:18080", "same-origin"},
			{"http://localhost:3000", "none"},
			{"http://[::1]:18080", "same-origin"},
			{"https://localhost", "none"},
			{"", ""},
		}
		for _, tc := range cases {
			req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[]}`))
			req.Header.Set("Content-Type", "application/json")
			if tc.origin != "" {
				req.Header.Set("Origin", tc.origin)
			}
			if tc.fetchSite != "" {
				req.Header.Set("Sec-Fetch-Site", tc.fetchSite)
			}
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("origin=%q fetchSite=%q: expected 200, got %d: %s", tc.origin, tc.fetchSite, rec.Code, rec.Body.String())
			}
			if rec.Header().Get("Access-Control-Allow-Origin") != "" {
				t.Fatalf("origin=%q: must never emit Access-Control-Allow-Origin", tc.origin)
			}
		}
	})

	t.Run("enforces_json_content_type_on_body_bearing_v1_requests", func(t *testing.T) {
		badCTs := []string{
			"",
			"text/plain",
			"text/plain; charset=utf-8",
			"application/x-www-form-urlencoded",
			"multipart/form-data; boundary=abc",
			"invalid/type; bad==",
		}
		for _, method := range []string{http.MethodPost, http.MethodPut, http.MethodPatch} {
			for _, ct := range badCTs {
				before := upstreamHits
				req := httptest.NewRequest(method, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[]}`))
				if ct != "" {
					req.Header.Set("Content-Type", ct)
				}
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				if rec.Code != http.StatusUnsupportedMediaType {
					t.Fatalf("%s ct=%q: expected 415, got %d: %s", method, ct, rec.Code, rec.Body.String())
				}
				if upstreamHits != before {
					t.Fatalf("%s ct=%q: request must not reach upstream", method, ct)
				}
			}
		}

		// Valid JSON media types with parameters succeed.
		for _, ct := range []string{"application/json", "application/json; charset=utf-8", "APPLICATION/JSON; charset=UTF-8"} {
			req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[]}`))
			req.Header.Set("Content-Type", ct)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("ct=%q: expected 200, got %d: %s", ct, rec.Code, rec.Body.String())
			}
		}

		// GET /v1/models and GET /health without Content-Type still succeed.
		for _, path := range []string{"/health", "/v1/models"} {
			req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080"+path, nil)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusOK {
				t.Fatalf("GET %s: expected 200, got %d: %s", path, rec.Code, rec.Body.String())
			}
		}
	})
}

func TestOptionalBearerTokenValidation(t *testing.T) {
	const secretToken = "super-secret-local-bearer-token-42"
	var upstreamHits int
	var gotUpstreamAuth string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits++
		gotUpstreamAuth = r.Header.Get("Authorization")
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer srv.Close()

	var logBuf bytes.Buffer
	sec, err := secreturl.Parse(srv.URL + testProxyPath)
	if err != nil {
		t.Fatal(err)
	}
	h, err := proxy.New(proxy.Config{
		Secret:      sec,
		Logger:      slog.New(slog.NewTextHandler(&logBuf, nil)),
		BearerToken: secretToken,
	})
	if err != nil {
		t.Fatal(err)
	}

	// /health remains accessible without bearer token.
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/health", nil))
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /health: expected 200, got %d: %s", rec.Code, rec.Body.String())
	}

	// Missing, wrong, or malformed Authorization headers are rejected with 401 on /v1/*.
	badAuths := []string{
		"",
		"Basic dXNlcjpwYXNz",
		"Bearer wrong-token",
		"Bearer " + secretToken + "extra",
		"Token " + secretToken,
	}
	for _, auth := range badAuths {
		before := upstreamHits
		req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/models", nil)
		if auth != "" {
			req.Header.Set("Authorization", auth)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusUnauthorized {
			t.Fatalf("auth %q: expected 401, got %d: %s", auth, rec.Code, rec.Body.String())
		}
		if strings.Contains(rec.Body.String(), secretToken) {
			t.Fatalf("bearer token leaked in 401 response body")
		}
		if upstreamHits != before {
			t.Fatalf("auth %q: unauthorized request must not reach upstream", auth)
		}
	}

	// Valid bearer token succeeds on /v1/* and is never forwarded upstream or logged.
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"m","messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Authorization", "Bearer "+secretToken)
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("valid bearer token: expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if gotUpstreamAuth != "" {
		t.Fatalf("bearer token must not be forwarded upstream, got %q", gotUpstreamAuth)
	}
	if strings.Contains(logBuf.String(), secretToken) {
		t.Fatalf("bearer token leaked in structured logs: %s", logBuf.String())
	}
}
