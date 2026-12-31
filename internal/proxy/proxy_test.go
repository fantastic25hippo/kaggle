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
	bigReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(bytes.Repeat([]byte("x"), proxy.MaxBodyBytes+1)))
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, bigReq)
	if rec.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413, got %d: %s", rec.Code, rec.Body.String())
	}

	// 2. Upstream >16 MiB body -> 502
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, httptest.NewRequest(http.MethodGet, "/v1/big", nil))
	if rec2.Code != http.StatusBadGateway {
		t.Fatalf("expected 502, got %d: %s", rec2.Code, rec2.Body.String())
	}

	// 3. Malformed tool_calls in SSE path -> 502 JSON (no panic) + model alias rewrite
	sseReq := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"alias-a","stream":true,"messages":[]}`))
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
	h.ServeHTTP(rec4, httptest.NewRequest(http.MethodGet, "/v1/401", nil))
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
	h.ServeHTTP(rec5, httptest.NewRequest(http.MethodGet, "/v1/502", nil))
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
	h.ServeHTTP(rec6, httptest.NewRequest(http.MethodGet, "/health", nil))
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
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"model":"`+reqModel+`","stream":false,"messages":[]}`))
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
