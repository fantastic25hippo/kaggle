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

// jsonPostReq builds a loopback-Host JSON POST request (#66 Host/Content-Type checks).
func jsonPostReq(target string, body io.Reader) *http.Request {
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080"+target, body)
	req.Header.Set("Content-Type", "application/json")
	return req
}

func TestRewriteStreamingNonStreamingAndNestedPreservation(t *testing.T) {
	var lastBody []byte
	var lastPath string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		lastPath = r.URL.Path
		lastBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "application/json")
		if strings.HasSuffix(r.URL.Path, "/v1/completions") {
			_, _ = w.Write([]byte(`{"id":"cmpl-1","object":"text_completion","created":1700000000,"model":"mapped-a","choices":[{"index":0,"text":"  return a + b","logprobs":{"tokens":["  return"],"token_logprobs":[-0.1]},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":4,"total_tokens":14}}`))
			return
		}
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
		h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(payload)))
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
		h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(payload)))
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
			h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(payload)))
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
			h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(payload)))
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

	t.Run("streaming_completions_rewrites_stream_strips_stream_options_preserves_fim_suffix_and_emits_text_completion_sse", func(t *testing.T) {
		payload := `{"model":"alias-a","stream":true,"stream_options":{"include_usage":true},"prompt":"func add(a, b int) int {\n","suffix":"\n}"}`
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, jsonPostReq("/v1/completions", strings.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200, got %d: %s", rec.Code, rec.Body.String())
		}
		if !strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
			t.Fatalf("expected SSE content-type, got %q", rec.Header().Get("Content-Type"))
		}
		if gotCC := rec.Header().Get("Cache-Control"); gotCC != "no-cache" {
			t.Fatalf("expected Cache-Control no-cache, got %q", gotCC)
		}

		var got map[string]json.RawMessage
		if err := json.Unmarshal(lastBody, &got); err != nil {
			t.Fatalf("invalid JSON: %v", err)
		}
		if string(got["stream"]) != "false" {
			t.Fatalf("expected stream false upstream on /v1/completions, got %s", got["stream"])
		}
		if _, has := got["stream_options"]; has {
			t.Fatalf("expected stream_options deleted upstream on /v1/completions, got %s", got["stream_options"])
		}
		if string(got["model"]) != `"mapped-a"` || string(got["cache_prompt"]) != "true" {
			t.Fatalf("expected model and cache_prompt rewritten on /v1/completions, got %s", lastBody)
		}
		if string(got["prompt"]) != `"func add(a, b int) int {\n"` {
			t.Fatalf("expected prompt preserved, got %s", got["prompt"])
		}
		if string(got["suffix"]) != `"\n}"` {
			t.Fatalf("expected FIM suffix preserved, got %s", got["suffix"])
		}

		var dataFrames []string
		for _, line := range strings.Split(rec.Body.String(), "\n") {
			if strings.HasPrefix(line, "data: ") {
				dataFrames = append(dataFrames, strings.TrimPrefix(line, "data: "))
			}
		}
		if len(dataFrames) != 3 || dataFrames[2] != "[DONE]" {
			t.Fatalf("expected 2 JSON frames + [DONE], got %d frames: %q", len(dataFrames), rec.Body.String())
		}

		var contentFrame map[string]any
		if err := json.Unmarshal([]byte(dataFrames[0]), &contentFrame); err != nil {
			t.Fatalf("invalid content frame JSON: %v (%s)", err, dataFrames[0])
		}
		if contentFrame["object"] != "text_completion" {
			t.Fatalf("content frame object=%v, want text_completion", contentFrame["object"])
		}
		if _, hasUsage := contentFrame["usage"]; hasUsage {
			t.Fatalf("content frame must not include usage: %s", dataFrames[0])
		}
		choices, ok := contentFrame["choices"].([]any)
		if !ok || len(choices) != 1 {
			t.Fatalf("content frame choices=%v, want 1 choice", contentFrame["choices"])
		}
		ch0 := choices[0].(map[string]any)
		if ch0["index"] != float64(0) || ch0["text"] != "  return a + b" || ch0["finish_reason"] != nil || ch0["logprobs"] == nil {
			t.Fatalf("unexpected content frame choice: %#v", ch0)
		}

		var finalFrame map[string]any
		if err := json.Unmarshal([]byte(dataFrames[1]), &finalFrame); err != nil {
			t.Fatalf("invalid final frame JSON: %v (%s)", err, dataFrames[1])
		}
		if finalFrame["object"] != "text_completion" {
			t.Fatalf("final frame object=%v, want text_completion", finalFrame["object"])
		}
		fChoices := finalFrame["choices"].([]any)
		fch0 := fChoices[0].(map[string]any)
		if fch0["index"] != float64(0) || fch0["text"] != "" || fch0["finish_reason"] != "stop" {
			t.Fatalf("unexpected final frame choice: %#v", fch0)
		}
		usage, ok := finalFrame["usage"].(map[string]any)
		if !ok || usage["total_tokens"] != float64(14) {
			t.Fatalf("expected usage forwarded on final frame, got %#v", finalFrame["usage"])
		}
	})

	t.Run("non_streaming_and_non_boolean_stream_completions_unchanged", func(t *testing.T) {
		for _, streamVal := range []string{`false`, `"true"`, `1`, `null`, `{}`} {
			payload := fmt.Sprintf(`{"model":"served-default","cache_prompt":false,"stream":%s,"stream_options":{"include_usage":true},"prompt":"hello","suffix":"world"}`, streamVal)
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, jsonPostReq("/v1/completions", strings.NewReader(payload)))
			if rec.Code != http.StatusOK {
				t.Fatalf("stream=%s: expected 200, got %d", streamVal, rec.Code)
			}
			if strings.Contains(rec.Header().Get("Content-Type"), "text/event-stream") {
				t.Fatalf("stream=%s: unexpected SSE response on /v1/completions", streamVal)
			}
			if string(lastBody) != payload {
				t.Fatalf("stream=%s: expected body unchanged:\ngot:  %s\nwant: %s", streamVal, lastBody, payload)
			}
		}
	})

	t.Run("invalid_and_non_object_json_passthrough", func(t *testing.T) {
		for _, payload := range []string{`not-json{`, `[1,2,3]`, `"just-a-string"`, `42`, `null`} {
			rec := httptest.NewRecorder()
			h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(payload)))
			if rec.Code != http.StatusOK {
				t.Fatalf("payload=%q: expected 200, got %d", payload, rec.Code)
			}
			if string(lastBody) != payload {
				t.Fatalf("payload=%q: expected verbatim passthrough, got %q", payload, lastBody)
			}
		}
		// Non-completion route skips JSON parsing completely.
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, jsonPostReq("/v1/models", strings.NewReader(`{"model":"alias-a"}`)))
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
		h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", bytes.NewReader(payload)))
		if rec.Code != http.StatusOK {
			t.Fatalf("warmup failed: %d", rec.Code)
		}
	}

	const samples = 25
	durs := make([]time.Duration, samples)
	for i := range samples {
		req := jsonPostReq("/v1/chat/completions", bytes.NewReader(payload))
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
				req := jsonPostReq("/v1/chat/completions", bytes.NewReader(payload))
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)
				if rec.Code != http.StatusOK {
					b.Fatalf("unexpected status %d", rec.Code)
				}
			}
		})
	}
}
