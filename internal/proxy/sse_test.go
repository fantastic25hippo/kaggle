package proxy_test

import (
	"bytes"
	"context"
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

func newTestSSEHandler(t *testing.T, upstreamURL string, keepAlive time.Duration) (*proxy.Handler, *bytes.Buffer) {
	t.Helper()
	var logBuf bytes.Buffer
	sec, err := secreturl.Parse(upstreamURL + testProxyPath)
	if err != nil {
		t.Fatal(err)
	}
	h, err := proxy.New(proxy.Config{
		Secret:                   sec,
		KeepAliveCommentInterval: keepAlive,
		Logger:                   slog.New(slog.NewTextHandler(&logBuf, nil)),
	})
	if err != nil {
		t.Fatal(err)
	}
	return h, &logBuf
}

func TestServeSSEUncoveredErrorAndDisconnectPaths(t *testing.T) {
	t.Parallel()

	t.Run("upstream_too_large_before_headers", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(bytes.Repeat([]byte("a"), proxy.MaxBodyBytes+1))
		}))
		defer srv.Close()

		h, logBuf := newTestSSEHandler(t, srv.URL, time.Hour)
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusBadGateway {
			t.Fatalf("expected 502, got %d: %s", rec.Code, rec.Body.String())
		}
		if rec.Body.String() != proxy.ResponseTooLargeJSON {
			t.Fatalf("body=%q, want %q", rec.Body.String(), proxy.ResponseTooLargeJSON)
		}
		if !strings.Contains(logBuf.String(), "code=upstream_response_too_large") {
			t.Fatalf("missing log code in %s", logBuf.String())
		}
	})

	t.Run("upstream_too_large_after_keepalive", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(45 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(bytes.Repeat([]byte("a"), proxy.MaxBodyBytes+1))
		}))
		defer srv.Close()

		h, logBuf := newTestSSEHandler(t, srv.URL, 15*time.Millisecond)
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 SSE stream, got %d: %s", rec.Code, rec.Body.String())
		}
		body := rec.Body.String()
		if !strings.Contains(body, ": keep-alive\n\n") || !strings.Contains(body, "data: "+proxy.ResponseTooLargeJSON+"\n\n") {
			t.Fatalf("unexpected SSE body: %q", body)
		}
		if !strings.Contains(logBuf.String(), "headers_sent=true") {
			t.Fatalf("expected headers_sent=true in logs: %s", logBuf.String())
		}
	})

	t.Run("post_keepalive_upstream_unavailable", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(45 * time.Millisecond)
			w.WriteHeader(http.StatusBadGateway)
		}))
		defer srv.Close()

		h, logBuf := newTestSSEHandler(t, srv.URL, 15*time.Millisecond)
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 SSE stream, got %d: %s", rec.Code, rec.Body.String())
		}
		body := rec.Body.String()
		if !strings.Contains(body, ": keep-alive\n\n") || !strings.Contains(body, "data: "+proxy.UpstreamUnavailableJSON+"\n\n") {
			t.Fatalf("unexpected SSE body: %q", body)
		}
		if !strings.Contains(logBuf.String(), "code=upstream_unavailable") || !strings.Contains(logBuf.String(), "headers_sent=true") {
			t.Fatalf("unexpected logs: %s", logBuf.String())
		}
	})

	t.Run("post_keepalive_invalid_upstream_json", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			time.Sleep(45 * time.Millisecond)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{not-valid-json`)
		}))
		defer srv.Close()

		h, logBuf := newTestSSEHandler(t, srv.URL, 15*time.Millisecond)
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()
		h.ServeHTTP(rec, req)

		if rec.Code != http.StatusOK {
			t.Fatalf("expected 200 SSE stream, got %d: %s", rec.Code, rec.Body.String())
		}
		body := rec.Body.String()
		wantFrame := `data: {"error":{"code":"invalid_upstream_json","message":"Invalid JSON response from upstream engine"}}` + "\n\n"
		if !strings.Contains(body, ": keep-alive\n\n") || !strings.Contains(body, wantFrame) {
			t.Fatalf("unexpected SSE body: %q", body)
		}
		if !strings.Contains(logBuf.String(), "code=invalid_upstream_json") || !strings.Contains(logBuf.String(), "headers_sent=true") {
			t.Fatalf("unexpected logs: %s", logBuf.String())
		}
	})

	t.Run("client_disconnect_via_context_done", func(t *testing.T) {
		t.Parallel()
		entered := make(chan struct{})
		release := make(chan struct{})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			close(entered)
			select {
			case <-release:
			case <-r.Context().Done():
			}
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"id":"1","choices":[]}`)
		}))
		defer func() {
			close(release)
			srv.Close()
		}()

		h, _ := newTestSSEHandler(t, srv.URL, time.Hour)
		ctx, cancel := context.WithCancel(context.Background())
		req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`)).WithContext(ctx)
		req.Header.Set("Content-Type", "application/json")
		rec := httptest.NewRecorder()

		done := make(chan struct{})
		go func() {
			defer close(done)
			h.ServeHTTP(rec, req)
		}()

		<-entered
		cancel()

		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("serveSSE did not return after client context cancellation")
		}
		if strings.Contains(rec.Body.String(), "[DONE]") {
			t.Fatalf("unexpected completion data after client disconnect: %q", rec.Body.String())
		}
	})
}
