package proxy_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"slices"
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

	// 4. 401 -> 503 kaggle_session_expired
	rec4 := httptest.NewRecorder()
	h.ServeHTTP(rec4, httptest.NewRequest(http.MethodGet, "/v1/401", nil))
	if rec4.Code != http.StatusServiceUnavailable || !strings.Contains(rec4.Body.String(), "kaggle_session_expired") {
		t.Fatalf("expected 503 kaggle_session_expired on 401, got %d: %s", rec4.Code, rec4.Body.String())
	}

	// 5. 502 -> 503 upstream_unavailable
	rec5 := httptest.NewRecorder()
	h.ServeHTTP(rec5, httptest.NewRequest(http.MethodGet, "/v1/502", nil))
	if rec5.Code != http.StatusServiceUnavailable || !strings.Contains(rec5.Body.String(), "upstream_unavailable") {
		t.Fatalf("expected 503 upstream_unavailable on 502, got %d: %s", rec5.Code, rec5.Body.String())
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

func TestRewriteStreamingNonStreamingAndNestedPreservation(t *testing.T) {
	var lastBody []byte
	var lastPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastPath = r.URL.Path
		lastBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"chatcmpl-1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testProxyPath)
	h, err := proxy.New(proxy.Config{
		Secret:                   sec,
		KeepAliveCommentInterval: time.Second,
		ServedModelID:            "served-default",
		ModelAliasMap:            map[string]string{"alias-a": "mapped-a"},
	})
	if err != nil {
		t.Fatal(err)
	}

	t.Run("streaming_chat_rewrites_stream_strips_stream_options_and_preserves_nested_messages", func(t *testing.T) {
		nestedMessages := `[{"role":"system","content":"You are helpful."},{"role":"user","content":"Check big int and unicode: 日本語 🚀","metadata":{"seq":1,"nested":[1,2,3],"flag":true}},{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{\"id\":9007199254740993}"}}]}]`
		nestedTools := `[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{"id":{"type":"integer"}}}}}]`
		payload := fmt.Sprintf(`{"model":"alias-a","stream":true,"stream_options":{"include_usage":true},"id_slot":4,"tools":%s,"messages":%s}`, nestedTools, nestedMessages)

		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
		}
		if !strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
			t.Fatalf("expected SSE content-type, got %q", rec.Header().Get("Content-Type"))
		}
		if !strings.Contains(rec.Body.String(), "data: [DONE]\n\n") {
			t.Fatalf("expected SSE [DONE] marker, got %q", rec.Body.String())
		}

		var got map[string]json.RawMessage
		if err := json.Unmarshal(lastBody, &got); err != nil {
			t.Fatalf("upstream body invalid JSON: %v", err)
		}
		if string(got["model"]) != `"mapped-a"` {
			t.Fatalf("expected model mapped-a, got %s", got["model"])
		}
		if string(got["cache_prompt"]) != "true" {
			t.Fatalf("expected cache_prompt true, got %s", got["cache_prompt"])
		}
		if string(got["stream"]) != "false" {
			t.Fatalf("expected stream false upstream, got %s", got["stream"])
		}
		if _, has := got["stream_options"]; has {
			t.Fatalf("expected stream_options deleted upstream, got %s", got["stream_options"])
		}
		if string(got["id_slot"]) != "4" {
			t.Fatalf("expected id_slot 4 preserved, got %s", got["id_slot"])
		}
		if string(got["messages"]) != nestedMessages {
			t.Fatalf("nested messages altered:\ngot:  %s\nwant: %s", got["messages"], nestedMessages)
		}
		if string(got["tools"]) != nestedTools {
			t.Fatalf("nested tools altered:\ngot:  %s\nwant: %s", got["tools"], nestedTools)
		}
	})

	t.Run("non_streaming_post_chat_completions", func(t *testing.T) {
		// Unchanged payload (cache_prompt present, model already matches servedModelID, stream: false)
		payload := `{"model":"served-default","cache_prompt":false,"stream":false,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
		}
		if strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
			t.Fatalf("expected non-SSE response for stream:false, got %q", rec.Header().Get("Content-Type"))
		}
		if string(lastBody) != payload {
			t.Fatalf("expected unchanged body forwarded verbatim:\ngot:  %s\nwant: %s", lastBody, payload)
		}
	})

	t.Run("non_boolean_stream_values_do_not_trigger_sse", func(t *testing.T) {
		for _, streamVal := range []string{`"true"`, `1`, `null`, `{}`} {
			payload := fmt.Sprintf(`{"model":"served-default","cache_prompt":true,"stream":%s,"stream_options":{"include_usage":true},"messages":[]}`, streamVal)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload)))
			if rec.Code != http.StatusOK {
				t.Fatalf("stream=%s: expected 200, got %d", streamVal, rec.Code)
			}
			if strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
				t.Fatalf("stream=%s: unexpected SSE response", streamVal)
			}
			if string(lastBody) != payload {
				t.Fatalf("stream=%s: expected body unchanged:\ngot:  %s\nwant: %s", streamVal, lastBody, payload)
			}
		}
	})

	t.Run("non_string_model_falls_back_to_served_model_id", func(t *testing.T) {
		for _, modelVal := range []string{`123`, `null`, `true`} {
			payload := fmt.Sprintf(`{"model":%s,"cache_prompt":true,"messages":[]}`, modelVal)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload)))
			if rec.Code != http.StatusOK {
				t.Fatalf("model=%s: expected 200, got %d", modelVal, rec.Code)
			}
			var got map[string]json.RawMessage
			if err := json.Unmarshal(lastBody, &got); err != nil {
				t.Fatalf("model=%s: invalid JSON: %v", modelVal, err)
			}
			if string(got["model"]) != `"served-default"` {
				t.Fatalf("model=%s: expected served-default, got %s", modelVal, got["model"])
			}
		}
	})

	t.Run("completions_route_does_not_force_stream_false", func(t *testing.T) {
		payload := `{"model":"alias-a","stream":true,"stream_options":{"include_usage":true},"prompt":"hello"}`
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200, got %d", rec.Code)
		}
		if strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
			t.Fatalf("expected non-SSE for /v1/completions")
		}
		var got map[string]json.RawMessage
		if err := json.Unmarshal(lastBody, &got); err != nil {
			t.Fatalf("invalid JSON: %v", err)
		}
		if string(got["stream"]) != "true" {
			t.Fatalf("expected stream true preserved on /v1/completions, got %s", got["stream"])
		}
		if _, has := got["stream_options"]; !has {
			t.Fatalf("expected stream_options preserved on /v1/completions")
		}
		if string(got["model"]) != `"mapped-a"` || string(got["cache_prompt"]) != "true" {
			t.Fatalf("expected model and cache_prompt rewritten on /v1/completions, got %s", lastBody)
		}
	})

	t.Run("invalid_and_non_object_json_passthrough", func(t *testing.T) {
		for _, payload := range []string{`not-json{`, `[1,2,3]`, `"just-a-string"`, `42`, `null`} {
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(payload)))
			if rec.Code != http.StatusOK {
				t.Fatalf("payload=%q: expected 200, got %d", payload, rec.Code)
			}
			if string(lastBody) != payload {
				t.Fatalf("payload=%q: expected verbatim passthrough, got %q", payload, lastBody)
			}
		}
		// Non-completion route skips JSON parsing completely.
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/models", strings.NewReader(`{"model":"alias-a"}`)))
		if rec.Code != http.StatusOK || !strings.HasSuffix(lastPath, "/v1/models") {
			t.Fatalf("expected /v1/models 200, got %d path=%q", rec.Code, lastPath)
		}
		if string(lastBody) != `{"model":"alias-a"}` {
			t.Fatalf("expected /v1/models body untouched, got %s", lastBody)
		}
	})
}

func buildStreamingChatPayload(targetBytes int) []byte {
	const prefix = `{"model":"alias-a","stream":true,"stream_options":{"include_usage":true},"messages":[`
	const suffix = `]}`
	const msgFmt = `{"role":"user","content":"Turn %04d: %s"}`

	var buf bytes.Buffer
	buf.Grow(targetBytes + 256)
	buf.WriteString(prefix)

	chunk := strings.Repeat("abcdefghij", 20) // 200 chars per message
	for i := 0; ; i++ {
		entry := fmt.Sprintf(msgFmt, i, chunk)
		sep := ""
		if i > 0 {
			sep = ","
		}
		rem := targetBytes - (buf.Len() + len(sep) + len(suffix))
		if rem <= len(entry)+64 {
			// Final message sized to hit targetBytes exactly.
			overhead := len(sep) + len(`{"role":"user","content":""}`) + len(suffix)
			pad := targetBytes - buf.Len() - overhead
			if pad < 0 {
				pad = 0
			}
			buf.WriteString(sep)
			buf.WriteString(`{"role":"user","content":"`)
			buf.WriteString(strings.Repeat("z", pad))
			buf.WriteString(`"}`)
			break
		}
		buf.WriteString(sep)
		buf.WriteString(entry)
	}
	buf.WriteString(suffix)
	return buf.Bytes()
}

type noopUpstreamTransport struct {
	respBody []byte
}

func (t noopUpstreamTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	_, _ = io.Copy(io.Discard, req.Body)
	_ = req.Body.Close()
	return &http.Response{
		StatusCode: http.StatusOK,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       io.NopCloser(bytes.NewReader(t.respBody)),
		Request:    req,
	}, nil
}

func TestMetricProxyRequestOverhead(t *testing.T) {
	const payloadSize = 504075
	payload := buildStreamingChatPayload(payloadSize)
	if len(payload) != payloadSize {
		t.Fatalf("expected payload size %d, got %d", payloadSize, len(payload))
	}

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testProxyPath)
	h, err := proxy.New(proxy.Config{
		Secret:                   sec,
		Logger:                   slog.New(slog.NewTextHandler(io.Discard, nil)),
		KeepAliveCommentInterval: time.Second,
		ServedModelID:            "served-default",
		ModelAliasMap:            map[string]string{"alias-a": "mapped-a"},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Warmup
	for range 3 {
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("warmup failed: %d", rec.Code)
		}
	}

	const samples = 25
	durs := make([]time.Duration, samples)
	for i := range samples {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload))
		rec := httptest.NewRecorder()
		start := time.Now()
		h.ServeHTTP(rec, req)
		durs[i] = time.Since(start)
		if rec.Code != http.StatusOK {
			t.Fatalf("sample %d failed: %d", i, rec.Code)
		}
	}
	slices.Sort(durs)
	median := durs[len(durs)/2]
	p95 := durs[(len(durs)*95)/100]
	t.Logf("proxy request overhead (%d bytes, n=%d): median=%.2fms p95=%.2fms",
		len(payload), samples, float64(median)/float64(time.Millisecond), float64(p95)/float64(time.Millisecond))
}

func BenchmarkServeHTTP(b *testing.B) {
	sec, _ := secreturl.Parse("https://example.invalid" + testProxyPath)
	client := &http.Client{
		Transport: noopUpstreamTransport{
			respBody: []byte(`{"id":"1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`),
		},
	}
	h, err := proxy.New(proxy.Config{
		Secret:                   sec,
		Client:                   client,
		Logger:                   slog.New(slog.NewTextHandler(io.Discard, nil)),
		KeepAliveCommentInterval: time.Second,
		ServedModelID:            "served-default",
		ModelAliasMap:            map[string]string{"alias-a": "mapped-a"},
	})
	if err != nil {
		b.Fatal(err)
	}

	for _, tc := range []struct {
		name string
		size int
	}{
		{"504KB_streaming", 504075},
		{"2MB_streaming", 2 << 20},
	} {
		payload := buildStreamingChatPayload(tc.size)
		b.Run(tc.name, func(b *testing.B) {
			b.ReportAllocs()
			b.SetBytes(int64(len(payload)))
			b.ResetTimer()
			for i := 0; i < b.N; i++ {
				req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader(payload))
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				if rec.Code != http.StatusOK {
					b.Fatalf("unexpected status %d", rec.Code)
				}
			}
		})
	}
}
