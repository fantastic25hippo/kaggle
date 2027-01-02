package main

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"
)

func TestBackendDaemonHTTPHealthReusesConnection(t *testing.T) {
	const body503 = `{"error":{"code":503,"message":"loading model"}}` // 48 bytes
	if len(body503) != 48 {
		t.Fatalf("expected 48-byte JSON body, got %d", len(body503))
	}

	var newConns atomic.Int64
	var reqCount atomic.Int64
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			http.NotFound(w, r)
			return
		}
		reqCount.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusServiceUnavailable)
		_, _ = fmt.Fprint(w, body503)
	}))
	srv.Config.ConnState = func(_ net.Conn, state http.ConnState) {
		if state == http.StateNew {
			newConns.Add(1)
		}
	}
	srv.Start()
	defer srv.Close()

	addr := srv.Listener.Addr().(*net.TCPAddr)
	d := &backendDaemon{
		host: addr.IP.String(),
		port: addr.Port,
	}
	defer func() {
		if d.httpClient != nil {
			d.httpClient.CloseIdleConnections()
		}
	}()

	const polls = 50
	for i := 0; i < polls; i++ {
		if ok := d.httpHealth(1 * time.Second); ok {
			t.Fatalf("poll %d: expected httpHealth=false for 503 response", i)
		}
	}
	if d.httpClient == nil {
		t.Fatal("expected httpHealth to lazily initialize d.httpClient")
	}
	if d.httpClient.Timeout != 0 {
		t.Fatalf("expected d.httpClient.Timeout == 0, got %v", d.httpClient.Timeout)
	}
	if got := reqCount.Load(); got != polls {
		t.Fatalf("served %d health requests, want %d", got, polls)
	}
	if got := newConns.Load(); got != 1 {
		t.Fatalf("opened %d TCP connections across %d polls, want 1", got, polls)
	}
}

func TestBackendDaemonCompleteHonorsRequestTimeoutAfterHealth(t *testing.T) {
	var completionDelay atomic.Int64
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		switch r.URL.Path {
		case "/health":
			w.WriteHeader(http.StatusOK)
			_, _ = fmt.Fprint(w, `{"status":"ok"}`)
		case "/completion":
			delay := time.Duration(completionDelay.Load())
			select {
			case <-time.After(delay):
			case <-r.Context().Done():
				return
			}
			_, _ = fmt.Fprint(w, `{"tokens":[5],"completion_probabilities":[{"id":5,"logprob":-0.1}],"timings":{"prompt_per_second":1,"predicted_per_second":2,"prompt_ms":3,"predicted_ms":4}}`)
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	addr := srv.Listener.Addr().(*net.TCPAddr)
	d := &backendDaemon{
		host:           addr.IP.String(),
		port:           addr.Port,
		requestTimeout: 2 * time.Second,
	}
	defer func() {
		if d.httpClient != nil {
			d.httpClient.CloseIdleConnections()
		}
	}()

	// Lazily initialize d.httpClient with a short per-poll health timeout.
	if !d.httpHealth(40 * time.Millisecond) {
		t.Fatal("expected initial httpHealth to succeed")
	}
	if d.httpClient == nil || d.httpClient.Timeout != 0 {
		t.Fatalf("expected lazily initialized d.httpClient with Timeout=0, got %+v", d.httpClient)
	}

	// Completion slower than health timeout (120ms > 40ms) must succeed under requestTimeout (2s).
	completionDelay.Store(int64(120 * time.Millisecond))
	res, err := d.complete(context.Background(), "hello", 1)
	if err != nil {
		t.Fatalf("complete failed after httpHealth lazy init: %v", err)
	}
	if len(res.Tokens) != 1 || res.Tokens[0] != 5 {
		t.Fatalf("unexpected completion result: %+v", res)
	}

	// Completion slower than requestTimeout must time out.
	d.requestTimeout = 60 * time.Millisecond
	completionDelay.Store(int64(250 * time.Millisecond))
	_, err = d.complete(context.Background(), "hello", 1)
	if err == nil {
		t.Fatal("expected complete to time out when exceeding requestTimeout")
	}
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected context.DeadlineExceeded, got %v", err)
	}
}

func TestBackendDaemonHTTPHealthValidation(t *testing.T) {
	cases := []struct {
		name        string
		status      int
		contentType string
		body        string
		want        bool
	}{
		{"ready status ok", http.StatusOK, "application/json", `{"status":"ok"}`, true},
		{"ready ok true", http.StatusOK, "application/json; charset=utf-8", `{"ok":true}`, true},
		{"204 no content rejected", http.StatusNoContent, "application/json", ``, false},
		{"503 loading rejected", http.StatusServiceUnavailable, "application/json", `{"error":{"code":503,"message":"loading model"}}`, false},
		{"plain text rejected", http.StatusOK, "text/plain", `{"status":"ok"}`, false},
		{"html rejected", http.StatusOK, "text/html", `<html>ok</html>`, false},
		{"loading model 200 rejected", http.StatusOK, "application/json", `{"status":"loading model"}`, false},
		{"error 200 rejected", http.StatusOK, "application/json", `{"status":"error"}`, false},
		{"empty object rejected", http.StatusOK, "application/json", `{}`, false},
		{"ok false rejected", http.StatusOK, "application/json", `{"ok":false}`, false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.contentType != "" {
					w.Header().Set("Content-Type", tc.contentType)
				}
				w.WriteHeader(tc.status)
				_, _ = fmt.Fprint(w, tc.body)
			}))
			defer srv.Close()

			addr := srv.Listener.Addr().(*net.TCPAddr)
			d := &backendDaemon{host: addr.IP.String(), port: addr.Port}
			defer func() {
				if d.httpClient != nil {
					d.httpClient.CloseIdleConnections()
				}
			}()

			if got := d.httpHealth(1 * time.Second); got != tc.want {
				t.Fatalf("httpHealth() = %v, want %v", got, tc.want)
			}
		})
	}
}
