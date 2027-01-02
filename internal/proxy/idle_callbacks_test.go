package proxy

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestInferenceCallbacksExcludeHealthAndTrackStreamingSSE(t *testing.T) {
	streamEntered := make(chan struct{})
	releaseStream := make(chan struct{})
	const basePath = "/k/123/a.b.c.d/proxy"
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch strings.TrimPrefix(r.URL.Path, basePath) {
		case "/proxy/8080/health":
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"status":"ok"}`)
		case "/proxy/8080/v1/models":
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"data":[]}`)
		case "/proxy/8080/v1/chat/completions":
			close(streamEntered)
			<-releaseStream
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = io.WriteString(w, `{"id":"c1","object":"chat.completion","choices":[{"index":0,"message":{"role":"assistant","content":"hi"},"finish_reason":"stop"}]}`)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer up.Close()

	sec, err := secreturl.Parse(up.URL + basePath)
	if err != nil {
		t.Fatalf("secreturl.Parse: %v", err)
	}

	var actCount, infStarts, infEnds, inFlight atomic.Int32
	h, err := New(Config{
		Secret:                   sec,
		Client:                   up.Client(),
		KeepAliveCommentInterval: 15 * time.Millisecond,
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
		t.Fatalf("proxy.New: %v", err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()

	// 1. /health triggers OnActivity (for keeper.Touch) but NOT inference callbacks.
	resp, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatalf("GET /health: %v", err)
	}
	_ = resp.Body.Close()
	if actCount.Load() == 0 {
		t.Fatal("expected OnActivity to be called on /health")
	}
	if infStarts.Load() != 0 || infEnds.Load() != 0 {
		t.Fatalf("/health triggered inference callbacks: starts=%d ends=%d", infStarts.Load(), infEnds.Load())
	}

	// 2. /v1/models is a cheap health-style listing: it must NOT trigger
	// inference callbacks, so it cannot reset the idle autostop timer.
	resp, err = http.Get(srv.URL + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	_ = resp.Body.Close()
	if infStarts.Load() != 0 || infEnds.Load() != 0 || inFlight.Load() != 0 {
		t.Fatalf("after /v1/models: starts=%d ends=%d inFlight=%d, want all 0 (models listing must not reset idle)", infStarts.Load(), infEnds.Load(), inFlight.Load())
	}

	// 3. Streaming SSE /v1/chat/completions keeps inFlight==1 until upstream completes.
	streamDone := make(chan error, 1)
	go func() {
		r, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			streamDone <- err
			return
		}
		_, _ = io.ReadAll(r.Body)
		_ = r.Body.Close()
		streamDone <- nil
	}()
	<-streamEntered
	time.Sleep(40 * time.Millisecond)
	if got := inFlight.Load(); got != 1 {
		t.Fatalf("inFlight during SSE stream = %d, want 1", got)
	}
	if got := infEnds.Load(); got != 0 {
		t.Fatalf("infEnds during SSE stream = %d, want 0 (must not end early)", got)
	}

	close(releaseStream)
	if err := <-streamDone; err != nil {
		t.Fatalf("SSE request failed: %v", err)
	}
	if got := inFlight.Load(); got != 0 || infStarts.Load() != 1 || infEnds.Load() != 1 {
		t.Fatalf("after SSE stream: starts=%d ends=%d inFlight=%d, want 1/1/0", infStarts.Load(), infEnds.Load(), inFlight.Load())
	}
}

func TestInferenceRejectedWhileIdleAutostopInProgress(t *testing.T) {
	const basePath = "/k/123/a.b.c.d/proxy"
	var upstreamHits atomic.Int32
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		upstreamHits.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer up.Close()
	sec, err := secreturl.Parse(up.URL + basePath)
	if err != nil {
		t.Fatalf("secreturl.Parse: %v", err)
	}
	var infEnds atomic.Int32
	h, err := New(Config{
		Secret:           sec,
		Client:           up.Client(),
		OnInferenceStart: func() bool { return false },
		OnInferenceEnd:   func() { infEnds.Add(1) },
	})
	if err != nil {
		t.Fatalf("proxy.New: %v", err)
	}
	srv := httptest.NewServer(h)
	defer srv.Close()

	resp, err := http.Post(srv.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatalf("POST: %v", err)
	}
	body, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusServiceUnavailable {
		t.Fatalf("status = %d, want 503; body=%s", resp.StatusCode, body)
	}
	if !strings.Contains(string(body), `"code":"upstream_unavailable"`) || !strings.Contains(string(body), "Idle autostop is in progress") || !strings.Contains(string(body), "kgrun up") {
		t.Fatalf("body = %s, want upstream_unavailable with plain-language idle autostop and kgrun up hint", body)
	}
	if upstreamHits.Load() != 0 {
		t.Fatalf("upstream hits = %d, want 0 (doomed request must not be forwarded)", upstreamHits.Load())
	}
	if infEnds.Load() != 0 {
		t.Fatalf("OnInferenceEnd called %d times for a rejected begin, want 0", infEnds.Load())
	}
}
