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

func TestCompletionsStreamingKeepAliveUsageScrubbingAndErrors(t *testing.T) {
	t.Parallel()
	const jweToken = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"

	t.Run("slow_streaming_completions_keepalive_choices_usage_and_scrubbing", func(t *testing.T) {
		t.Parallel()
		var gotUpstream map[string]any
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_ = json.NewDecoder(r.Body).Decode(&gotUpstream)
			time.Sleep(45 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			_, _ = io.WriteString(w, `{"id":"cmpl-slow","object":"text_completion","created":1700000001,"model":"mapped-a","choices":[{"index":0,"text":"secret `+testProxyPath+` ok","logprobs":{"tokens":["secret"],"token_logprobs":[-0.2]},"finish_reason":"stop"},{"index":1,"text":"alt","logprobs":null,"finish_reason":"length"}],"usage":{"prompt_tokens":12,"completion_tokens":6,"total_tokens":18}}`)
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
			ModelAliasMap:            map[string]string{"alias-a": "mapped-a"},
		})
		if err != nil {
			t.Fatal(err)
		}

		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/completions", strings.NewReader(`{"model":"alias-a","stream":true,"stream_options":{"include_usage":true},"prompt":"def foo():\n","suffix":"\n    pass"}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		body := rec.Body.String()
		logs := logBuf.String()
		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200, got %d: %s", rec.Code, body)
		}
		if gotCT := rec.Header().Get("Content-Type"); gotCT != "text/event-stream" {
			t.Fatalf("expected text/event-stream, got %q", gotCT)
		}
		if gotCC := rec.Header().Get("Cache-Control"); gotCC != "no-cache" {
			t.Fatalf("expected Cache-Control no-cache, got %q", gotCC)
		}
		if !strings.Contains(body, ": keep-alive\n\n") {
			t.Fatalf("expected : keep-alive comment in body: %q", body)
		}
		if gotUpstream["stream"] != false || gotUpstream["suffix"] != "\n    pass" {
			t.Fatalf("unexpected upstream payload: %#v", gotUpstream)
		}
		if _, hasSO := gotUpstream["stream_options"]; hasSO {
			t.Fatalf("expected stream_options removed upstream: %#v", gotUpstream)
		}
		for _, secret := range []string{testProxyPath, jweToken} {
			if strings.Contains(body, secret) {
				t.Fatalf("response leaked secret %q: %s", secret, body)
			}
			if strings.Contains(logs, secret) {
				t.Fatalf("logs leaked secret %q: %s", secret, logs)
			}
		}
		if !strings.Contains(logs, "event=upstream_timings") || !strings.Contains(logs, "stream=true") {
			t.Fatalf("expected upstream_timings stream=true in logs: %s", logs)
		}

		var dataFrames []string
		for _, line := range strings.Split(body, "\n") {
			if strings.HasPrefix(line, "data: ") {
				dataFrames = append(dataFrames, strings.TrimPrefix(line, "data: "))
			}
		}
		if len(dataFrames) != 3 || dataFrames[2] != "[DONE]" {
			t.Fatalf("expected 2 JSON frames + [DONE], got %d: %q", len(dataFrames), body)
		}

		var contentFrame, finalFrame map[string]any
		if err := json.Unmarshal([]byte(dataFrames[0]), &contentFrame); err != nil {
			t.Fatalf("content frame invalid JSON: %v", err)
		}
		if err := json.Unmarshal([]byte(dataFrames[1]), &finalFrame); err != nil {
			t.Fatalf("final frame invalid JSON: %v", err)
		}
		if contentFrame["object"] != "text_completion" || finalFrame["object"] != "text_completion" {
			t.Fatalf("expected object=text_completion on both frames, got %v and %v", contentFrame["object"], finalFrame["object"])
		}
		if _, has := contentFrame["usage"]; has {
			t.Fatalf("content frame should not have usage: %s", dataFrames[0])
		}
		if usage, ok := finalFrame["usage"].(map[string]any); !ok || usage["total_tokens"] != float64(18) {
			t.Fatalf("final frame missing usage: %#v", finalFrame["usage"])
		}
		cChoices := contentFrame["choices"].([]any)
		fChoices := finalFrame["choices"].([]any)
		if len(cChoices) != 2 || len(fChoices) != 2 {
			t.Fatalf("expected 2 choices in both frames, got %d and %d", len(cChoices), len(fChoices))
		}
		c0 := cChoices[0].(map[string]any)
		c1 := cChoices[1].(map[string]any)
		if c0["text"] != "secret [REDACTED] ok" || c0["finish_reason"] != nil || c0["logprobs"] == nil {
			t.Fatalf("unexpected choice 0 in content frame: %#v", c0)
		}
		if c1["text"] != "alt" || c1["finish_reason"] != nil || c1["logprobs"] != nil {
			t.Fatalf("unexpected choice 1 in content frame: %#v", c1)
		}
		f0 := fChoices[0].(map[string]any)
		f1 := fChoices[1].(map[string]any)
		if f0["text"] != "" || f0["finish_reason"] != "stop" || f1["text"] != "" || f1["finish_reason"] != "length" {
			t.Fatalf("unexpected final choices: %#v / %#v", f0, f1)
		}
	})

	t.Run("malformed_upstream_json_and_choices_return_invalid_upstream_json", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name            string
			body            string
			delay           time.Duration
			wantHeadersSent bool
		}{
			{"fast_invalid_json", `not-json{`, 0, false},
			{"fast_null_json", `null`, 0, false},
			{"fast_malformed_choices_type", `{"id":"cmpl-1","choices":"bad"}`, 0, false},
			{"fast_malformed_choice_entry", `{"id":"cmpl-1","choices":["not-an-object"]}`, 0, false},
			{"slow_malformed_choice_entry", `{"id":"cmpl-1","choices":[123]}`, 45 * time.Millisecond, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if tc.delay > 0 {
						time.Sleep(tc.delay)
					}
					w.Header().Set("Content-Type", "application/json")
					_, _ = io.WriteString(w, tc.body)
				}))
				defer srv.Close()

				sec, _ := secreturl.Parse(srv.URL + testProxyPath)
				h, err := proxy.New(proxy.Config{
					Secret:                   sec,
					KeepAliveCommentInterval: 15 * time.Millisecond,
					Logger:                   slog.New(slog.NewTextHandler(io.Discard, nil)),
				})
				if err != nil {
					t.Fatal(err)
				}

				req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/completions", strings.NewReader(`{"stream":true,"prompt":"hi"}`))
				req.Header.Set("Content-Type", "application/json")
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)

				respBody := rec.Body.String()
				if !tc.wantHeadersSent {
					if rec.Code != http.StatusBadGateway || !strings.Contains(respBody, `"invalid_upstream_json"`) {
						t.Fatalf("expected 502 invalid_upstream_json, got %d: %s", rec.Code, respBody)
					}
					return
				}
				if rec.Code != http.StatusOK || !strings.Contains(respBody, ": keep-alive\n\n") || !strings.Contains(respBody, `data: {"error":{"code":"invalid_upstream_json"`) {
					t.Fatalf("expected SSE invalid_upstream_json after keep-alive, got %d: %q", rec.Code, respBody)
				}
			})
		}
	})

	t.Run("upstream_http_errors_pre_and_post_keepalive", func(t *testing.T) {
		t.Parallel()
		for _, tc := range []struct {
			name            string
			delay           time.Duration
			wantHeadersSent bool
		}{
			{"fast_503_pre_keepalive", 0, false},
			{"slow_503_post_keepalive", 45 * time.Millisecond, true},
		} {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					if tc.delay > 0 {
						time.Sleep(tc.delay)
					}
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusServiceUnavailable)
					_, _ = io.WriteString(w, `{"error":{"code":503,"message":"Loading model at `+testProxyPath+`"}}`)
				}))
				defer srv.Close()

				sec, _ := secreturl.Parse(srv.URL + testProxyPath)
				h, err := proxy.New(proxy.Config{
					Secret:                   sec,
					KeepAliveCommentInterval: 15 * time.Millisecond,
					Logger:                   slog.New(slog.NewTextHandler(io.Discard, nil)),
				})
				if err != nil {
					t.Fatal(err)
				}

				req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/completions", strings.NewReader(`{"stream":true,"prompt":"hi"}`))
				req.Header.Set("Content-Type", "application/json")
				rec := httptest.NewRecorder()
				h.ServeHTTP(rec, req)

				respBody := rec.Body.String()
				if strings.Contains(respBody, testProxyPath) || strings.Contains(respBody, jweToken) {
					t.Fatalf("response leaked secret: %s", respBody)
				}
				if !tc.wantHeadersSent {
					if rec.Code != http.StatusServiceUnavailable || !strings.Contains(respBody, "Loading model at [REDACTED]") {
						t.Fatalf("expected scrubbed 503 passthrough, got %d: %s", rec.Code, respBody)
					}
					return
				}
				if rec.Code != http.StatusOK || !strings.Contains(respBody, ": keep-alive\n\n") || !strings.Contains(respBody, `data: {"error":{"code":503,"message":"Loading model at [REDACTED]"}}`) {
					t.Fatalf("expected scrubbed SSE error frame after keep-alive, got %d: %q", rec.Code, respBody)
				}
				if strings.Contains(respBody, "text_completion") || strings.Contains(respBody, "[DONE]") {
					t.Fatalf("unexpected completion chunk or [DONE] in error stream: %q", respBody)
				}
			})
		}
	})
}
