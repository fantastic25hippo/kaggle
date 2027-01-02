package proxy_test

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
	"sync/atomic"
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

	// 4. 401 -> 503 kaggle_session_expired with recovery hints
	rec4 := httptest.NewRecorder()
	h.ServeHTTP(rec4, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/401", nil))
	if rec4.Code != http.StatusServiceUnavailable || !strings.Contains(rec4.Body.String(), "kaggle_session_expired") {
		t.Fatalf("expected 503 kaggle_session_expired on 401, got %d: %s", rec4.Code, rec4.Body.String())
	}
	for _, hint := range []string{"kgrun save-url", "kgrun up --from-clipboard"} {
		if !strings.Contains(rec4.Body.String(), hint) {
			t.Fatalf("expected 503 session expired body to include %q, got %s", hint, rec4.Body.String())
		}
	}

	// 5. 502 -> 503 upstream_unavailable with recovery hints
	rec5 := httptest.NewRecorder()
	h.ServeHTTP(rec5, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/502", nil))
	if rec5.Code != http.StatusServiceUnavailable || !strings.Contains(rec5.Body.String(), "upstream_unavailable") {
		t.Fatalf("expected 503 upstream_unavailable on 502, got %d: %s", rec5.Code, rec5.Body.String())
	}
	for _, hint := range []string{"kgrun status", "kgrun up"} {
		if !strings.Contains(rec5.Body.String(), hint) {
			t.Fatalf("expected 503 upstream unavailable body to include %q, got %s", hint, rec5.Body.String())
		}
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

func TestUpstreamUnavailableJSONAndModelFallback(t *testing.T) {
	var payload struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(proxy.UpstreamUnavailableJSON), &payload); err != nil {
		t.Fatalf("invalid UpstreamUnavailableJSON: %v", err)
	}
	if payload.Error.Code != "upstream_unavailable" {
		t.Fatalf("code=%q want upstream_unavailable", payload.Error.Code)
	}
	for _, hint := range []string{"kgrun status", "kgrun up"} {
		if !strings.Contains(payload.Error.Message, hint) {
			t.Fatalf("message=%q missing %q", payload.Error.Message, hint)
		}
	}

	var seenModels []string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var body map[string]any
		_ = json.NewDecoder(r.Body).Decode(&body)
		m, _ := body["model"].(string)
		seenModels = append(seenModels, m)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"ok","choices":[]}`))
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testProxyPath)
	if err != nil {
		t.Fatal(err)
	}
	h, err := proxy.New(proxy.Config{
		Secret:        sec,
		ServedModelID: "served-model-id",
		ModelAliasMap: map[string]string{"provider/model-id": "served-model-id"},
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, reqModel := range []string{"provider/model-id", "other-client-model"} {
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"`+reqModel+`","stream":false,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("model %q: expected 200, got %d: %s", reqModel, rec.Code, rec.Body.String())
		}
	}
	if len(seenModels) != 2 || seenModels[0] != "served-model-id" || seenModels[1] != "served-model-id" {
		t.Fatalf("expected both requests rewritten to served-model-id, got %v", seenModels)
	}
}

func TestStrictProxyPathValidation(t *testing.T) {
	var upstreamHits atomic.Int32
	var lastPath, lastRawQuery string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		lastPath = r.URL.Path
		lastRawQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true}`))
	}))
	defer upstream.Close()

	sec, err := secreturl.Parse(upstream.URL + testProxyPath)
	if err != nil {
		t.Fatal(err)
	}
	h, err := proxy.New(proxy.Config{Secret: sec})
	if err != nil {
		t.Fatal(err)
	}
	proxySrv := httptest.NewServer(h)
	defer proxySrv.Close()

	sendRaw := func(target string) (*http.Response, string) {
		t.Helper()
		conn, err := net.Dial("tcp", proxySrv.Listener.Addr().String())
		if err != nil {
			t.Fatalf("dial %q: %v", target, err)
		}
		defer func() { _ = conn.Close() }()
		_, err = fmt.Fprintf(conn, "GET %s HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", target)
		if err != nil {
			t.Fatalf("write %q: %v", target, err)
		}
		resp, err := http.ReadResponse(bufio.NewReader(conn), &http.Request{Method: http.MethodGet})
		if err != nil {
			t.Fatalf("read response %q: %v", target, err)
		}
		body, _ := io.ReadAll(resp.Body)
		_ = resp.Body.Close()
		return resp, string(body)
	}

	rejectedTargets := []string{
		"/v1/%2e%2e/%2e%2e/api/kernels",
		"/v1/%2E%2E/%2E%2E/api/kernels",
		"/v1/%252e%252e/%252e%252e/%252e%252e/api/kernels",
		"/v1/%20/%252e%252e/%252e%252e/%252e%252e/%252e%252e/api/kernels",
		"/v1/models%2f..%2fapi/kernels",
		"/v1/models%2Ffoo",
		"/v1/models%3fcanary=1",
		"/v1/models%3Fcanary=1",
		"/v1/models%23frag",
		`/v1/..\api/kernels`,
		`/v1/models\foo`,
		"/v1/../api/kernels",
		"/v1/./models",
		"/v1/models/.",
		"/v1//models",
		"/v1/",
		"/health/",
		"/health%3fcanary=1",
		"/api/kernels",
		"/proxy/8080/health",
	}

	for _, target := range rejectedTargets {
		resp, body := sendRaw(target) //nolint:bodyclose // sendRaw already closes resp.Body
		if resp.StatusCode != http.StatusNotFound {
			t.Fatalf("target %q: expected 404, got %d (body=%q)", target, resp.StatusCode, body)
		}
		if !strings.Contains(body, `"code":"not_found"`) {
			t.Fatalf("target %q: expected not_found JSON body, got %q", target, body)
		}
	}
	if got := upstreamHits.Load(); got != 0 {
		t.Fatalf("expected 0 upstream hits for rejected targets, got %d (lastPath=%q)", got, lastPath)
	}

	// Direct handler checks for control characters and synthetic RawPath/RequestURI mismatches.
	badReqs := []*http.Request{
		{Method: http.MethodGet, Host: "127.0.0.1:18080", URL: &url.URL{Path: "/v1/models\x00"}, RequestURI: "/v1/models\x00"},
		{Method: http.MethodGet, Host: "127.0.0.1:18080", URL: &url.URL{Path: "/v1/models\n"}, RequestURI: "/v1/models\n"},
		{Method: http.MethodGet, Host: "127.0.0.1:18080", URL: &url.URL{Path: "/v1/models", RawPath: "/v1/%6dodels"}},
		{Method: http.MethodGet, Host: "127.0.0.1:18080", URL: &url.URL{Path: "/v1/models"}, RequestURI: "*"},
	}
	for i, req := range badReqs {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusNotFound {
			t.Fatalf("badReq[%d]: expected 404, got %d: %s", i, rec.Code, rec.Body.String())
		}
	}
	if got := upstreamHits.Load(); got != 0 {
		t.Fatalf("expected 0 upstream hits after direct bad requests, got %d", got)
	}

	// Allowed paths must continue working and preserve RawQuery.
	allowed := []struct {
		target    string
		wantPath  string
		wantQuery string
	}{
		{"/health", testProxyPath + "/proxy/8080/health", ""},
		{"/v1/models", testProxyPath + "/proxy/8080/v1/models", ""},
		{"/v1/models?foo=bar&x=1%202", testProxyPath + "/proxy/8080/v1/models", "foo=bar&x=1%202"},
		{"/v1/chat/completions", testProxyPath + "/proxy/8080/v1/chat/completions", ""},
		{"/v1/completions", testProxyPath + "/proxy/8080/v1/completions", ""},
	}
	for _, tc := range allowed {
		resp, body := sendRaw(tc.target) //nolint:bodyclose // sendRaw already closes resp.Body
		if resp.StatusCode != http.StatusOK {
			t.Fatalf("allowed target %q: expected 200, got %d (body=%q)", tc.target, resp.StatusCode, body)
		}
		if lastPath != tc.wantPath || lastRawQuery != tc.wantQuery {
			t.Fatalf("allowed target %q: upstream got path=%q query=%q, want path=%q query=%q", tc.target, lastPath, lastRawQuery, tc.wantPath, tc.wantQuery)
		}
	}
}

func TestSSEPostKeepAliveNon200Errors(t *testing.T) {
	t.Parallel()
	const jweToken = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"

	cases := []struct {
		name            string
		status          int
		contentType     string
		body            string
		delay           time.Duration
		wantHeadersSent bool
		wantContains    []string
		wantExactJSON   string
	}{
		{
			name:            "slow_503_json_loading_model",
			status:          http.StatusServiceUnavailable,
			contentType:     "application/json",
			body:            "{\n  \"error\": {\n    \"code\": 503,\n    \"message\": \"Loading model\",\n    \"type\": \"unavailable_error\"\n  }\n}",
			delay:           45 * time.Millisecond,
			wantHeadersSent: true,
			wantExactJSON:   `{"error":{"code":503,"message":"Loading model","type":"unavailable_error"}}`,
		},
		{
			name:            "slow_400_json",
			status:          http.StatusBadRequest,
			contentType:     "application/json",
			body:            `{"error":{"message":"invalid prompt","type":"invalid_request_error"}}`,
			delay:           45 * time.Millisecond,
			wantHeadersSent: true,
			wantExactJSON:   `{"error":{"message":"invalid prompt","type":"invalid_request_error"}}`,
		},
		{
			name:            "slow_429_json",
			status:          http.StatusTooManyRequests,
			contentType:     "application/json",
			body:            `{"error":{"message":"rate limit exceeded","type":"rate_limit_error"}}`,
			delay:           45 * time.Millisecond,
			wantHeadersSent: true,
			wantExactJSON:   `{"error":{"message":"rate limit exceeded","type":"rate_limit_error"}}`,
		},
		{
			name:            "slow_500_non_error_json",
			status:          http.StatusInternalServerError,
			contentType:     "application/json",
			body:            `{"detail":"internal crash"}`,
			delay:           45 * time.Millisecond,
			wantHeadersSent: true,
			wantContains:    []string{`"code":"upstream_http_error"`, `"status":500`, `internal crash`},
		},
		{
			name:            "slow_504_multiline_plain_text_secret_echo",
			status:          http.StatusGatewayTimeout,
			contentType:     "text/plain",
			body:            "504 Gateway Timeout\nupstream https://example.com" + testProxyPath + "/proxy/8080 failed\nplease retry",
			delay:           45 * time.Millisecond,
			wantHeadersSent: true,
			wantContains:    []string{`"code":"upstream_http_error"`, `"status":504`, `[REDACTED]`, `504 Gateway Timeout\n`},
		},
		{
			name:            "slow_503_empty_body_fallback",
			status:          http.StatusServiceUnavailable,
			contentType:     "text/plain",
			body:            "   \n",
			delay:           45 * time.Millisecond,
			wantHeadersSent: true,
			wantExactJSON:   `{"error":{"code":"upstream_http_error","status":503,"message":"Service Unavailable"}}`,
		},
		{
			name:            "fast_503_pre_keepalive_passthrough",
			status:          http.StatusServiceUnavailable,
			contentType:     "application/json",
			body:            `{"error":{"code":503,"message":"Loading model at ` + testProxyPath + `"}}`,
			delay:           0,
			wantHeadersSent: false,
			wantContains:    []string{`Loading model at [REDACTED]`},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.delay > 0 {
					time.Sleep(tc.delay)
				}
				w.Header().Set("Content-Type", tc.contentType)
				w.WriteHeader(tc.status)
				_, _ = io.WriteString(w, tc.body)
			}))
			defer srv.Close()

			var logBuf bytes.Buffer
			sec, err := secreturl.Parse(srv.URL + testProxyPath)
			if err != nil {
				t.Fatal(err)
			}
			h, err := proxy.New(proxy.Config{
				Secret:                   sec,
				KeepAliveCommentInterval: 15 * time.Millisecond,
				Logger:                   slog.New(slog.NewTextHandler(&logBuf, nil)),
			})
			if err != nil {
				t.Fatal(err)
			}

			req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)

			respBody := rec.Body.String()
			logs := logBuf.String()

			for _, secret := range []string{testProxyPath, jweToken} {
				if strings.Contains(respBody, secret) {
					t.Fatalf("response leaked secret %q: %s", secret, respBody)
				}
				if strings.Contains(logs, secret) {
					t.Fatalf("logs leaked secret %q: %s", secret, logs)
				}
			}

			for _, want := range []string{
				"level=WARN",
				"msg=upstream_error",
				"stream=true",
				fmt.Sprintf("headers_sent=%t", tc.wantHeadersSent),
				fmt.Sprintf("upstream_status=%d", tc.status),
				"session_expired=false",
			} {
				if !strings.Contains(logs, want) {
					t.Fatalf("logs missing %q:\n%s", want, logs)
				}
			}
			if strings.Contains(logs, "upstream_timings") {
				t.Fatalf("unexpected upstream_timings log on error:\n%s", logs)
			}

			if !tc.wantHeadersSent {
				if rec.Code != tc.status {
					t.Fatalf("expected status %d, got %d: %s", tc.status, rec.Code, respBody)
				}
				if gotCT := rec.Header().Get("Content-Type"); gotCT != tc.contentType {
					t.Fatalf("expected Content-Type %q, got %q", tc.contentType, gotCT)
				}
				for _, want := range tc.wantContains {
					if !strings.Contains(respBody, want) {
						t.Fatalf("response missing %q: %s", want, respBody)
					}
				}
				return
			}

			if rec.Code != http.StatusOK {
				t.Fatalf("expected HTTP 200 SSE stream, got %d: %s", rec.Code, respBody)
			}
			if gotCT := rec.Header().Get("Content-Type"); gotCT != "text/event-stream" {
				t.Fatalf("expected text/event-stream, got %q", gotCT)
			}
			if !strings.Contains(respBody, ": keep-alive\n\n") {
				t.Fatalf("expected keep-alive comment in body: %q", respBody)
			}
			if strings.Contains(respBody, "chat.completion.chunk") || strings.Contains(respBody, "[DONE]") {
				t.Fatalf("unexpected completion chunk or [DONE] in error stream: %q", respBody)
			}

			var dataLines []string
			for _, line := range strings.Split(respBody, "\n") {
				if strings.HasPrefix(line, "data: ") {
					dataLines = append(dataLines, strings.TrimPrefix(line, "data: "))
				}
			}
			if len(dataLines) != 1 {
				t.Fatalf("expected exactly 1 data frame, got %d (%q)", len(dataLines), respBody)
			}
			payload := dataLines[0]
			var parsed map[string]any
			if err := json.Unmarshal([]byte(payload), &parsed); err != nil || parsed["error"] == nil {
				t.Fatalf("data frame is not valid error JSON: err=%v payload=%q", err, payload)
			}
			if tc.wantExactJSON != "" && payload != tc.wantExactJSON {
				t.Fatalf("payload=%s, want %s", payload, tc.wantExactJSON)
			}
			for _, want := range tc.wantContains {
				if !strings.Contains(payload, want) {
					t.Fatalf("payload missing %q: %s", want, payload)
				}
			}
		})
	}
}
