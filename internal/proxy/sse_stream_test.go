package proxy_test

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

// TestDirectSSEStreamingTTFTNoBuffering verifies that a streaming chat
// completion forwards stream=true and stream_options to upstream, flushes the
// first SSE frame BEFORE upstream sends the second frame (regression guard
// against full-body buffering), emits keep-alive comments between slow chunks,
// and holds OnInferenceStart/OnInferenceEnd across the entire streamed body.
func TestDirectSSEStreamingTTFTNoBuffering(t *testing.T) {
	t.Parallel()

	firstFrameSent := make(chan time.Time, 1)
	releaseSecond := make(chan struct{})
	var gotUpstreamBody []byte

	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		gotUpstreamBody, _ = io.ReadAll(r.Body)
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		w.Header().Set("Cache-Control", "no-cache")
		w.WriteHeader(http.StatusOK)
		rc := http.NewResponseController(w)

		_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"hello\"}}]}\n\n")
		_ = rc.Flush()
		firstFrameSent <- time.Now()

		// Block until the client has ALREADY received the first frame!
		// If the proxy ever buffered the full response, this would deadlock.
		select {
		case <-releaseSecond:
		case <-time.After(3 * time.Second):
			return
		}

		// Pause longer than KeepAliveCommentInterval to trigger an inter-chunk keep-alive.
		time.Sleep(45 * time.Millisecond)

		_, _ = io.WriteString(w, "data: {\"id\":\"c1\",\"object\":\"chat.completion.chunk\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\" world\"},\"finish_reason\":\"stop\"}]}\n\n")
		_, _ = io.WriteString(w, "data: [DONE]\n\n")
		_ = rc.Flush()
	}))
	defer upstream.Close()

	sec, err := secreturl.Parse(upstream.URL + testProxyPath)
	if err != nil {
		t.Fatal(err)
	}
	var logBuf bytes.Buffer
	var inFlight, infStarts, infEnds, actCount atomic.Int32
	h, err := proxy.New(proxy.Config{
		Secret:                   sec,
		KeepAliveCommentInterval: 15 * time.Millisecond,
		Logger:                   slog.New(slog.NewTextHandler(&logBuf, nil)),
		OnActivity:               func() { actCount.Add(1) },
		OnInferenceStart: func() bool {
			infStarts.Add(1)
			inFlight.Add(1)
			return true
		},
		OnInferenceEnd: func() {
			inFlight.Add(-1)
			infEnds.Add(1)
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	proxySrv := httptest.NewServer(h)
	defer proxySrv.Close()

	reqBody := `{"model":"m1","stream":true,"stream_options":{"include_usage":true},"messages":[{"role":"user","content":"hi"}]}`
	req, err := http.NewRequest(http.MethodPost, proxySrv.URL+"/v1/chat/completions", strings.NewReader(reqBody))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	resp, err := proxySrv.Client().Do(req)
	if err != nil {
		t.Fatalf("POST /v1/chat/completions: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		b, _ := io.ReadAll(resp.Body)
		t.Fatalf("expected 200, got %d: %s", resp.StatusCode, b)
	}
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("expected text/event-stream, got %q", resp.Header.Get("Content-Type"))
	}

	br := bufio.NewReader(resp.Body)
	firstLineCh := make(chan string, 1)
	go func() {
		line, _ := br.ReadString('\n')
		firstLineCh <- line
	}()

	var firstLine string
	select {
	case firstLine = <-firstLineCh:
	case <-time.After(2 * time.Second):
		close(releaseSecond)
		t.Fatal("timed out waiting for first SSE frame before upstream sent second frame (buffering regression)")
	}
	firstReceivedAt := time.Now()
	sentAt := <-firstFrameSent
	if ttftLag := firstReceivedAt.Sub(sentAt); ttftLag > 100*time.Millisecond {
		t.Fatalf("TTFT lag too high: %v (expected immediate flush)", ttftLag)
	}
	if !strings.Contains(firstLine, `"content":"hello"`) {
		t.Fatalf("unexpected first SSE line: %q", firstLine)
	}

	// Inference must still be tracked as in-flight while stream is open.
	if got := inFlight.Load(); got != 1 {
		t.Fatalf("inFlight while streaming = %d, want 1", got)
	}
	if got := infEnds.Load(); got != 0 {
		t.Fatalf("infEnds while streaming = %d, want 0", got)
	}

	// Now let upstream send keep-alive gap + second chunk + [DONE].
	close(releaseSecond)
	rest, err := io.ReadAll(br)
	if err != nil {
		t.Fatalf("reading remaining SSE body: %v", err)
	}
	full := firstLine + string(rest)

	if !strings.Contains(full, ": keep-alive\n") {
		t.Fatalf("expected inter-chunk keep-alive comment in stream, got:\n%s", full)
	}
	if !strings.Contains(full, `"content":" world"`) || !strings.Contains(full, "data: [DONE]\n\n") {
		t.Fatalf("missing second chunk or [DONE] in stream, got:\n%s", full)
	}

	// Wait briefly for server handler defer OnInferenceEnd to run.
	deadline := time.Now().Add(500 * time.Millisecond)
	for time.Now().Before(deadline) && infEnds.Load() == 0 {
		time.Sleep(5 * time.Millisecond)
	}
	if inFlight.Load() != 0 || infStarts.Load() != 1 || infEnds.Load() != 1 || actCount.Load() < 2 {
		t.Fatalf("callbacks after stream: inFlight=%d starts=%d ends=%d act=%d", inFlight.Load(), infStarts.Load(), infEnds.Load(), actCount.Load())
	}

	// Verify upstream received stream:true and stream_options preserved.
	var upPayload map[string]json.RawMessage
	if err := json.Unmarshal(gotUpstreamBody, &upPayload); err != nil {
		t.Fatalf("upstream body invalid JSON: %v", err)
	}
	if string(upPayload["stream"]) != "true" {
		t.Fatalf("upstream stream=%s, want true", upPayload["stream"])
	}
	if string(upPayload["stream_options"]) != `{"include_usage":true}` {
		t.Fatalf("upstream stream_options=%s, want {\"include_usage\":true}", upPayload["stream_options"])
	}

	// Verify upstream_timings logged with stream=true.
	logs := logBuf.String()
	for _, want := range []string{"event=upstream_timings", "stream=true", "status=200"} {
		if !strings.Contains(logs, want) {
			t.Fatalf("logs missing %q:\n%s", want, logs)
		}
	}
}

// TestDirectSSESecretRedactionAcrossReadBoundary verifies that Kaggle URLs,
// raw JWE tokens, and foreign /k/<id>/<jwe> paths are redacted in streaming
// SSE chunks — including when a secret straddles a 32 KiB bufio.Reader
// boundary inside a single long SSE line — and in non-streaming responses.
func TestDirectSSESecretRedactionAcrossReadBoundary(t *testing.T) {
	t.Parallel()
	const (
		jweToken    = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"
		foreignPath = "/k/99999/foreign.jwe.token.secret/proxy"
	)

	var upstreamURL string
	upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		fullURL := upstreamURL + testProxyPath
		if bytes.Contains(body, []byte(`"stream":true`)) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			rc := http.NewResponseController(w)

			// Chunk 1: full URL, bare JWE, and foreign /k/ path.
			_, _ = io.WriteString(w, "data: {\"chunk\":1,\"u\":\""+fullURL+"/v1\",\"j\":\""+jweToken+"\",\"f\":\""+foreignPath+"\"}\n\n")
			_ = rc.Flush()

			// Chunk 2: long line (> 32 KiB) where a secret straddles the 32 KiB read boundary.
			padLen := (32 << 10) - 20
			longLine := "data: {\"pad\":\"" + strings.Repeat("x", padLen) + fullURL + "/tail\",\"f\":\"" + foreignPath + "\"}\n\n"
			_, _ = io.WriteString(w, longLine)
			_, _ = io.WriteString(w, "data: [DONE]\n\n")
			_ = rc.Flush()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"u":"`+fullURL+`","j":"`+jweToken+`","f":"`+foreignPath+`"}`)
	}))
	defer upstream.Close()
	upstreamURL = upstream.URL

	sec, err := secreturl.Parse(upstream.URL + testProxyPath)
	if err != nil {
		t.Fatal(err)
	}
	h, err := proxy.New(proxy.Config{
		Secret:                   sec,
		KeepAliveCommentInterval: time.Second,
	})
	if err != nil {
		t.Fatal(err)
	}

	secrets := []string{upstreamURL + testProxyPath, testProxyPath, jweToken, foreignPath, "foreign.jwe.token.secret"}

	// 1. Streaming SSE redaction (including 32 KiB boundary straddle).
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`)))
	if rec.Code != http.StatusOK {
		t.Fatalf("streaming expected 200, got %d: %s", rec.Code, rec.Body.String())
	}
	sseOut := rec.Body.String()
	for _, s := range secrets {
		if strings.Contains(sseOut, s) {
			t.Fatalf("streaming SSE leaked secret %q", s)
		}
	}
	if strings.Count(sseOut, secreturl.Redacted) < 5 {
		t.Fatalf("expected >=5 redactions in SSE output, got %d", strings.Count(sseOut, secreturl.Redacted))
	}

	// 2. Non-streaming JSON redaction via ScrubBytes.
	rec2 := httptest.NewRecorder()
	h.ServeHTTP(rec2, jsonPostReq("/v1/chat/completions", strings.NewReader(`{"stream":false,"messages":[]}`)))
	if rec2.Code != http.StatusOK {
		t.Fatalf("non-streaming expected 200, got %d: %s", rec2.Code, rec2.Body.String())
	}
	jsonOut := rec2.Body.String()
	for _, s := range secrets {
		if strings.Contains(jsonOut, s) {
			t.Fatalf("non-streaming response leaked secret %q: %s", s, jsonOut)
		}
	}
	if strings.Count(jsonOut, secreturl.Redacted) < 3 {
		t.Fatalf("expected >=3 redactions in non-streaming output, got %d: %s", strings.Count(jsonOut, secreturl.Redacted), jsonOut)
	}
}

// TestDirectSSEMaxBodyBytesOverflow verifies MaxBodyBytes (16 MiB) enforcement
// on streaming SSE responses both before headers are sent (HTTP 502) and
// mid-stream after earlier frames were flushed (SSE error event).
func TestDirectSSEMaxBodyBytesOverflow(t *testing.T) {
	t.Parallel()

	t.Run("mid_stream_overflow_emits_sse_error", func(t *testing.T) {
		t.Parallel()
		upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			chunk := "data: {\"c\":\"" + strings.Repeat("a", 64<<10) + "\"}\n\n"
			for written := 0; written <= proxy.MaxBodyBytes+len(chunk); written += len(chunk) {
				if _, err := io.WriteString(w, chunk); err != nil {
					return
				}
			}
		}))
		defer upstream.Close()

		sec, _ := secreturl.Parse(upstream.URL + testProxyPath)
		h, err := proxy.New(proxy.Config{Secret: sec, KeepAliveCommentInterval: time.Second})
		if err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`)))
		if rec.Code != http.StatusOK {
			t.Fatalf("expected HTTP 200 SSE stream after first frame flushed, got %d", rec.Code)
		}
		body := rec.Body.String()
		if !strings.HasSuffix(body, "data: "+proxy.ResponseTooLargeJSON+"\n\n") {
			tail := body
			if len(tail) > 256 {
				tail = tail[len(tail)-256:]
			}
			t.Fatalf("expected stream to terminate with ResponseTooLargeJSON SSE frame, tail=%q", tail)
		}
	})

	t.Run("first_line_overflow_before_headers_returns_502", func(t *testing.T) {
		t.Parallel()
		upstream := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "text/event-stream")
			w.WriteHeader(http.StatusOK)
			// Single line > 16 MiB without newline: headers are not sent yet when limit trips.
			block := bytes.Repeat([]byte("a"), 64<<10)
			for written := 0; written <= proxy.MaxBodyBytes+len(block); written += len(block) {
				if _, err := w.Write(block); err != nil {
					return
				}
			}
		}))
		defer upstream.Close()

		sec, _ := secreturl.Parse(upstream.URL + testProxyPath)
		h, err := proxy.New(proxy.Config{Secret: sec, KeepAliveCommentInterval: 30 * time.Second})
		if err != nil {
			t.Fatal(err)
		}
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, jsonPostReq("/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`)))
		if rec.Code != http.StatusBadGateway {
			t.Fatalf("expected HTTP 502 on pre-header overflow, got %d", rec.Code)
		}
		if rec.Body.String() != proxy.ResponseTooLargeJSON {
			t.Fatalf("expected ResponseTooLargeJSON, got %q", rec.Body.String())
		}
	})
}
