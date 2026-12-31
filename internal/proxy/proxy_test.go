package proxy_test

import (
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testProxyPath = "/k/12345678/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy"

func TestBodyCapsAndMalformedToolCallsAndTimings(t *testing.T) {
	var seenModel string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/v1/big"):
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(bytes.Repeat([]byte("a"), proxy.MaxBodyBytes+10))
		case strings.HasSuffix(r.URL.Path, "/v1/chat/completions"):
			var p map[string]any
			_ = json.NewDecoder(r.Body).Decode(&p)
			seenModel, _ = p["model"].(string)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"id":"1","choices":[{"index":0,"message":{"role":"assistant","tool_calls":["not-an-object"]},"finish_reason":"tool_calls"}]}`))
		case strings.HasSuffix(r.URL.Path, "/v1/401"):
			w.WriteHeader(http.StatusUnauthorized)
		case strings.HasSuffix(r.URL.Path, "/v1/502"):
			w.WriteHeader(http.StatusBadGateway)
		default:
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"ok":true}`))
		}
	}))
	defer srv.Close()

	var logBuf bytes.Buffer
	logger := slog.New(slog.NewTextHandler(&logBuf, nil))
	sec, _ := secreturl.Parse(srv.URL + testProxyPath)
	h, err := proxy.New(proxy.Config{
		Secret:                   sec,
		Logger:                   logger,
		KeepAliveCommentInterval: time.Second,
		ServedModelID:            "served-default",
		ModelAliasMap:            map[string]string{"alias-a": "mapped-a"},
	})
	if err != nil {
		t.Fatal(err)
	}

	// 1. Incoming >16 MiB body -> 413
	bigReq := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", bytes.NewReader(bytes.Repeat([]byte("x"), proxy.MaxBodyBytes+1)))
	bigReq.Header.Set("Content-Type", "application/json")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, bigReq)
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413, got %d: %s", rec.Code, rec.Body.String())
	}

	// 2. Upstream >16 MiB body -> 502
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/big", nil))
	if rec2.Code != http.StatusBadGateway {
		t.Fatalf("expected 502, got %d: %s", rec2.Code, rec2.Body.String())
	}

	// 3. Malformed tool_calls in SSE path -> 502 JSON (no panic) + model alias rewrite
	sseReq := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"alias-a","stream":true,"messages":[]}`))
	sseReq.Header.Set("Content-Type", "application/json")
	rec3 := httptest.NewRecorder()
	h.ServeHTTP(rec3, sseReq)
	if rec3.Code != http.StatusBadGateway || !strings.Contains(rec3.Body.String(), "invalid_upstream_json") {
		t.Fatalf("expected 502 invalid_upstream_json, got %d: %s", rec3.Code, rec3.Body.String())
	}
	if seenModel != "mapped-a" {
		t.Fatalf("expected rewritten model mapped-a, got %q", seenModel)
	}

	// 4. 401 -> 503 kaggle_session_expired
	rec4 := httptest.NewRecorder()
	h.ServeHTTP(rec4, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/401", nil))
	if rec4.Code != http.StatusServiceUnavailable || !strings.Contains(rec4.Body.String(), "kaggle_session_expired") {
		t.Fatalf("expected 503 kaggle_session_expired on 401, got %d: %s", rec4.Code, rec4.Body.String())
	}

	// 5. 502 -> 503 upstream_unavailable
	rec5 := httptest.NewRecorder()
	h.ServeHTTP(rec5, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/502", nil))
	if rec5.Code != http.StatusServiceUnavailable || !strings.Contains(rec5.Body.String(), "upstream_unavailable") {
		t.Fatalf("expected 503 upstream_unavailable on 502, got %d: %s", rec5.Code, rec5.Body.String())
	}

	// 6. OK logs upstream_timings
	rec6 := httptest.NewRecorder()
	h.ServeHTTP(rec6, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/health", nil))
	if rec6.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d", rec6.Code)
	}
	_, _ = io.ReadAll(rec6.Result().Body)
	logs := logBuf.String()
	for _, want := range []string{"event=upstream_timings", "upstream_ms=", "bytes=", "stream=false"} {
		if !strings.Contains(logs, want) {
			t.Fatalf("missing %q in logs: %s", want, logs)
		}
	}
}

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
