package main

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestCheckHealthDownFailsClosedOnExpiredContextAndTimeouts(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "MOCK_IV_1.MOCK_CT_2.MOCK_TAG_3"
	secPath := "/k/99999999/" + jwe + "/proxy"

	t.Run("expired_parent_context", func(t *testing.T) {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.WriteHeader(http.StatusBadGateway)
		}))
		defer srv.Close()
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer cancel()
		if checkHealthDown(ctx, sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on expired parent context; want false (fail closed)")
		}
		if calls.Load() != 0 {
			t.Fatalf("expected 0 HTTP calls on expired parent context, got %d", calls.Load())
		}
	})

	t.Run("canceled_parent_context", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusBadGateway)
		}))
		defer srv.Close()
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if checkHealthDown(ctx, sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on canceled parent context; want false (fail closed)")
		}
	})

	t.Run("context_deadline_exceeded", func(t *testing.T) {
		release := make(chan struct{})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-release:
			case <-r.Context().Done():
			}
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(func() { close(release) })
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
		defer cancel()
		if checkHealthDown(ctx, sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on context deadline exceeded; want false (fail closed)")
		}
	})

	t.Run("http_client_transport_timeout", func(t *testing.T) {
		release := make(chan struct{})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-release:
			case <-r.Context().Done():
			}
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(func() { close(release) })
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		hc := &http.Client{Timeout: 80 * time.Millisecond}
		if checkHealthDown(context.Background(), sec, hc) {
			t.Fatalf("checkHealthDown returned true on HTTP client timeout; want false (fail closed)")
		}
	})

	t.Run("http_502_is_down_and_http_200_is_up", func(t *testing.T) {
		var status atomic.Int32
		status.Store(http.StatusBadGateway)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(int(status.Load()))
		}))
		defer srv.Close()
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		if !checkHealthDown(context.Background(), sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned false on HTTP 502; want true")
		}
		status.Store(http.StatusOK)
		if checkHealthDown(context.Background(), sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on HTTP 200; want false")
		}
	})

	t.Run("connection_refused_is_down", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
		closedURL := srv.URL
		srv.Close()
		sec, err := secreturl.Parse(closedURL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		if !checkHealthDown(context.Background(), sec, &http.Client{Timeout: time.Second}) {
			t.Fatalf("checkHealthDown returned false on connection refused; want true")
		}
	})
}
