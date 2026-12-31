package tests

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func newMockKaggle(t *testing.T, handler http.HandlerFunc) (*httptest.Server, *secreturl.SecretURL) {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("User-Agent") != secreturl.UserAgent {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		handler(w, r)
	}))
	t.Cleanup(srv.Close)
	u, err := secreturl.Parse(srv.URL + sentinelPath)
	if err != nil {
		t.Fatalf("Parse mock URL: %v", err)
	}
	return srv, u
}

func TestSyntheticSSEPathB(t *testing.T) {
	t.Parallel()
	var (
		mu        sync.Mutex
		gotBody   map[string]any
		gotPath   string
		gotAuth   string
		gotAccept string
		gotCT     string
		gotUA     string
	)
	_, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		gotPath = r.URL.Path
		gotAuth = r.Header.Get("Authorization")
		gotAccept = r.Header.Get("Accept")
		gotCT = r.Header.Get("Content-Type")
		gotUA = r.Header.Get("User-Agent")
		b, _ := io.ReadAll(r.Body)
		_ = json.Unmarshal(b, &gotBody)
		mu.Unlock()

		time.Sleep(60 * time.Millisecond)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{
			"id":"chatcmpl-1",
			"object":"chat.completion",
			"created":1700000000,
			"model":"test-model",
			"system_fingerprint":"fp-1",
			"choices":[{
				"index":0,
				"message":{
					"role":"assistant",
					"reasoning_content":"let me think",
					"content":"hello world",
					"tool_calls":[
						{"id":"call_a","type":"function","function":{"name":"foo","arguments":"{}"}},
						{"id":"call_b","type":"function","function":{"name":"bar","arguments":"{\"x\":1}"}}
					]
				},
				"finish_reason":"tool_calls"
			}],
			"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}
		}`))
	})

	h, err := proxy.New(proxy.Config{
		Secret:                   u,
		KeepAliveCommentInterval: 20 * time.Millisecond,
		UpstreamTimeout:          5 * time.Second,
	})
	if err != nil {
		t.Fatalf("proxy.New: %v", err)
	}

	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"test-model","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("Authorization", "Bearer should-not-forward")
	req.Header.Set("User-Agent", "EvilClient/9.9")

	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	if !strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected text/event-stream, got %q", rec.Header().Get("Content-Type"))
	}

	mu.Lock()
	defer mu.Unlock()
	if gotPath != sentinelPath+"/proxy/8080/v1/chat/completions" {
		t.Fatalf("unexpected upstream path: %s", gotPath)
	}
	if gotAuth != "" || gotUA != secreturl.UserAgent || gotAccept != "text/event-stream" || gotCT != "application/json" {
		t.Fatalf("bad forwarded headers: auth=%q ua=%q accept=%q ct=%q", gotAuth, gotUA, gotAccept, gotCT)
	}
	if gotBody["stream"] != false {
		t.Fatalf("expected stream=false upstream, got %v", gotBody["stream"])
	}
	if _, has := gotBody["stream_options"]; has {
		t.Fatalf("expected stream_options stripped upstream")
	}

	raw := rec.Body.String()
	assertNoLeak(t, "SSE body", raw)
	if !strings.Contains(raw, ": keep-alive\n\n") {
		t.Fatalf("expected : keep-alive comment in SSE output: %s", raw)
	}
	if !strings.Contains(raw, "data: [DONE]\n\n") {
		t.Fatalf("expected [DONE] terminator in SSE output: %s", raw)
	}

	var chunks []map[string]any
	for _, line := range strings.Split(raw, "\n") {
		if !strings.HasPrefix(line, "data: ") || line == "data: [DONE]" {
			continue
		}
		var m map[string]any
		if err := json.Unmarshal([]byte(strings.TrimPrefix(line, "data: ")), &m); err != nil {
			t.Fatalf("invalid SSE JSON %q: %v", line, err)
		}
		chunks = append(chunks, m)
	}
	if len(chunks) != 2 {
		t.Fatalf("expected 2 SSE data chunks (delta + finish), got %d: %s", len(chunks), raw)
	}

	deltaChunk := chunks[0]
	if deltaChunk["object"] != "chat.completion.chunk" || deltaChunk["id"] != "chatcmpl-1" || deltaChunk["model"] != "test-model" || deltaChunk["system_fingerprint"] != "fp-1" {
		t.Fatalf("unexpected delta chunk metadata: %#v", deltaChunk)
	}
	choice0 := deltaChunk["choices"].([]any)[0].(map[string]any)
	delta := choice0["delta"].(map[string]any)
	if delta["role"] != "assistant" || delta["reasoning_content"] != "let me think" || delta["content"] != "hello world" {
		t.Fatalf("unexpected delta content: %#v", delta)
	}
	if choice0["finish_reason"] != nil {
		t.Fatalf("expected null finish_reason in delta chunk, got %#v", choice0["finish_reason"])
	}
	tcs := delta["tool_calls"].([]any)
	if len(tcs) != 2 {
		t.Fatalf("expected 2 tool_calls, got %d", len(tcs))
	}
	for i, tc := range tcs {
		idx, ok := tc.(map[string]any)["index"].(float64)
		if !ok || int(idx) != i {
			t.Fatalf("expected tool_calls[%d].index == %d, got %#v", i, i, tc)
		}
	}

	finishChunk := chunks[1]
	fChoice0 := finishChunk["choices"].([]any)[0].(map[string]any)
	if fChoice0["finish_reason"] != "tool_calls" {
		t.Fatalf("expected finish_reason=tool_calls, got %#v", fChoice0["finish_reason"])
	}
	if finishChunk["usage"] == nil {
		t.Fatalf("expected usage in finish chunk")
	}
}

func TestPassthroughAndHeaderSafety(t *testing.T) {
	t.Parallel()
	var gotAuth, gotUA, gotPath, gotQuery string
	_, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		gotAuth = r.Header.Get("Authorization")
		gotUA = r.Header.Get("User-Agent")
		gotPath = r.URL.Path
		gotQuery = r.URL.RawQuery
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"data":[{"id":"m1"}],"echo":"` + sentinelURL + `"}`))
	})

	h, err := proxy.New(proxy.Config{Secret: u})
	if err != nil {
		t.Fatalf("proxy.New: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/models?a=1", nil)
	req.Header.Set("Authorization", "Bearer secret")
	req.Header.Set("User-Agent", "BadUA")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("GET /v1/models expected 200, got %d", rec.Code)
	}
	if gotPath != sentinelPath+"/proxy/8080/v1/models" || gotQuery != "a=1" || gotAuth != "" || gotUA != secreturl.UserAgent {
		t.Fatalf("bad upstream request: path=%q query=%q auth=%q ua=%q", gotPath, gotQuery, gotAuth, gotUA)
	}
	assertNoLeak(t, "passthrough response", rec.Body.String())

	req = httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"model":"m1","stream":false,"messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("POST non-stream expected 200, got %d", rec.Code)
	}

	for _, bad := range []string{"/secret", "/v1/../admin", "/api/kernels"} {
		rec = httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080"+bad, nil))
		if rec.Code != http.StatusNotFound {
			t.Fatalf("expected 404 for %q, got %d", bad, rec.Code)
		}
	}
}

func TestKeepAliveIdleOnly(t *testing.T) {
	t.Parallel()
	var pings atomic.Int32
	_, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == sentinelPath+"/api/kernels" {
			pings.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	})

	var pinged atomic.Int32
	k := keepalive.New(u, nil, 120*time.Millisecond, func(status int, err error) {
		if status == http.StatusOK && err == nil {
			pinged.Add(1)
		}
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	for i := 0; i < 5; i++ {
		time.Sleep(25 * time.Millisecond)
		k.Touch()
	}
	if n := pings.Load(); n != 0 {
		t.Fatalf("expected 0 pings during continuous activity, got %d", n)
	}

	for deadline := time.Now().Add(2 * time.Second); time.Now().Before(deadline) && (pings.Load() < 1 || pinged.Load() < 1); {
		time.Sleep(10 * time.Millisecond)
	}
	if n := pings.Load(); n < 1 {
		t.Fatalf("expected >=1 ping after idle gap, got %d", n)
	}
	if pinged.Load() < 1 {
		t.Fatalf("expected onPing callback with 200/nil")
	}

	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatalf("keepalive.Run did not stop on ctx cancel")
	}
}

func TestSessionExpiredBeforeAndAfterHeaders(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		fn   http.HandlerFunc
	}{
		{"302", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Location", "https://example.invalid"+sentinelPath+"/login")
			w.WriteHeader(http.StatusFound)
		}},
		{"404", func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
		}},
		{"html", func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/html")
			_, _ = w.Write([]byte("<html>login</html>"))
		}},
	}
	for _, tc := range cases {
		t.Run("fast_"+tc.name, func(t *testing.T) {
			t.Parallel()
			_, u := newMockKaggle(t, tc.fn)
			h, err := proxy.New(proxy.Config{Secret: u, KeepAliveCommentInterval: 80 * time.Millisecond})
			if err != nil {
				t.Fatal(err)
			}
			req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
			req.Header.Set("Content-Type", "application/json")
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, req)
			if rec.Code != http.StatusServiceUnavailable {
				t.Fatalf("expected 503, got %d: %s", rec.Code, rec.Body.String())
			}
			if !strings.Contains(rec.Body.String(), "kaggle_session_expired") {
				t.Fatalf("expected kaggle_session_expired, got %s", rec.Body.String())
			}
			assertNoLeak(t, tc.name, rec.Body.String())
		})
	}

	srv, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {})
	srv.Close()
	h, _ := proxy.New(proxy.Config{Secret: u, KeepAliveCommentInterval: 80 * time.Millisecond})
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/models", nil))
	if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "upstream_unavailable") {
		t.Fatalf("expected 503 upstream_unavailable on disconnect, got %d: %s", rec.Code, rec.Body.String())
	}
	assertNoLeak(t, "disconnect", rec.Body.String())

	_, uSlow := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		time.Sleep(45 * time.Millisecond)
		w.WriteHeader(http.StatusNotFound)
	})
	hSlow, _ := proxy.New(proxy.Config{Secret: uSlow, KeepAliveCommentInterval: 15 * time.Millisecond})
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	rec = httptest.NewRecorder()
	hSlow.ServeHTTP(rec, req)
	body := rec.Body.String()
	if rec.Code != http.StatusOK || !strings.Contains(body, ": keep-alive\n\n") || !strings.Contains(body, "data: "+secreturl.SessionExpiredJSON) {
		t.Fatalf("expected SSE keep-alive + error frame, got code=%d body=%s", rec.Code, body)
	}
	assertNoLeak(t, "slow failure SSE", body)
}

func assertLogFields(t *testing.T, label, logText string, wants ...string) {
	t.Helper()
	if !strings.Contains(logText, "level=WARN") || !strings.Contains(logText, "msg=upstream_error") {
		t.Fatalf("%s missing structured upstream_error line: %q", label, logText)
	}
	for _, want := range wants {
		if !strings.Contains(logText, want) {
			t.Fatalf("%s log missing %q: %q", label, want, logText)
		}
	}
	assertNoLeak(t, label+" log", logText)
}

func TestUpstreamErrorStructuredLoggingAndScrub(t *testing.T) {
	t.Parallel()
	t.Run("non_stream_transport_error_scrubs_secret", func(t *testing.T) {
		t.Parallel()
		srv, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {})
		srv.Close()
		var logBuf bytes.Buffer
		h, err := proxy.New(proxy.Config{Secret: u, Logger: slog.New(slog.NewTextHandler(&logBuf, nil))})
		if err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/models", nil))
		if rec.Code != http.StatusServiceUnavailable || !strings.Contains(rec.Body.String(), "upstream_unavailable") {
			t.Fatalf("expected 503 upstream_unavailable, got %d: %s", rec.Code, rec.Body.String())
		}
		assertNoLeak(t, "non-stream error response", rec.Body.String())
		logText := logBuf.String()
		assertLogFields(t, "non_stream_transport_error", logText,
			"status=503", "code=upstream_unavailable", "stream=false", "path=/v1/models",
			"upstream_status=0", "session_expired=false", "err=", "[REDACTED]")
		if strings.Contains(logText, `err=""`) {
			t.Fatalf("transport error must populate err: %q", logText)
		}
	})

	t.Run("non_stream_upstream_400_logged", func(t *testing.T) {
		t.Parallel()
		_, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadRequest)
			_, _ = w.Write([]byte(`{"error":{"message":"bad request"}}`))
		})
		var logBuf bytes.Buffer
		h, err := proxy.New(proxy.Config{Secret: u, Logger: slog.New(slog.NewTextHandler(&logBuf, nil))})
		if err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":false,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusBadRequest {
			t.Fatalf("expected passthrough 400, got %d: %s", rec.Code, rec.Body.String())
		}
		logText := logBuf.String()
		assertLogFields(t, "non_stream_upstream_400", logText,
			"status=400", "stream=false", "path=/v1/chat/completions",
			"upstream_status=400", "session_expired=false")
	})

	t.Run("stream_sse_expired_logged", func(t *testing.T) {
		t.Parallel()
		_, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusNotFound)
		})
		var logBuf bytes.Buffer
		h, err := proxy.New(proxy.Config{
			Secret:                   u,
			KeepAliveCommentInterval: 80 * time.Millisecond,
			Logger:                   slog.New(slog.NewTextHandler(&logBuf, nil)),
		})
		if err != nil {
			t.Fatal(err)
		}
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("expected 503, got %d: %s", rec.Code, rec.Body.String())
		}
		logText := logBuf.String()
		assertLogFields(t, "stream_sse_expired", logText,
			"status=503", "code=kaggle_session_expired", "stream=true", "path=/v1/chat/completions",
			"upstream_status=404", "session_expired=true", "headers_sent=false", "err=")
	})

	t.Run("stream_sse_transport_error_scrubs_secret", func(t *testing.T) {
		t.Parallel()
		srv, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {})
		srv.Close()
		var logBuf bytes.Buffer
		h, err := proxy.New(proxy.Config{
			Secret:                   u,
			KeepAliveCommentInterval: 80 * time.Millisecond,
			Logger:                   slog.New(slog.NewTextHandler(&logBuf, nil)),
		})
		if err != nil {
			t.Fatal(err)
		}
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)
		if rec.Code != http.StatusServiceUnavailable {
			t.Fatalf("expected 503, got %d: %s", rec.Code, rec.Body.String())
		}
		assertNoLeak(t, "stream error response", rec.Body.String())
		logText := logBuf.String()
		assertLogFields(t, "stream_sse_transport_error", logText,
			"status=503", "code=upstream_unavailable", "stream=true", "path=/v1/chat/completions",
			"upstream_status=0", "session_expired=false", "headers_sent=false", "err=", "[REDACTED]")
		if strings.Contains(logText, `err=""`) {
			t.Fatalf("transport error must populate err: %q", logText)
		}
	})
}

func TestPanicRecovery(t *testing.T) {
	t.Parallel()
	_, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	})
	var logBuf bytes.Buffer
	h, err := proxy.New(proxy.Config{
		Secret:     u,
		OnActivity: func() { panic("boom " + sentinelURL) },
		Logger:     slog.New(slog.NewTextHandler(&logBuf, nil)),
	})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/health", nil))
	if rec.Code != http.StatusInternalServerError {
		t.Fatalf("expected 500 on panic, got %d: %s", rec.Code, rec.Body.String())
	}
	assertNoLeak(t, "panic response", rec.Body.String())
	assertNoLeak(t, "panic log", logBuf.String())
	if !strings.Contains(logBuf.String(), secreturl.Redacted) {
		t.Fatalf("expected redacted panic in log: %s", logBuf.String())
	}
}
