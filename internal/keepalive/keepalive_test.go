package keepalive

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testJWE = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
const testBasePath = "/k/12345678/" + testJWE + "/proxy"

type hbResult struct {
	status int
	err    error
}

type errRoundTripper struct {
	err error
}

func (e errRoundTripper) RoundTrip(*http.Request) (*http.Response, error) {
	return nil, e.err
}

func mustParseSecret(t *testing.T, raw string) *secreturl.SecretURL {
	t.Helper()
	u, err := secreturl.Parse(raw)
	if err != nil {
		t.Fatalf("secreturl.Parse: %v", err)
	}
	return u
}

func TestNewDefaults(t *testing.T) {
	t.Parallel()
	sec := mustParseSecret(t, "http://127.0.0.1:8080"+testBasePath)

	k0 := New(sec, nil, 0, nil)
	if k0.iv != DefaultInterval {
		t.Fatalf("zero interval: got %v, want %v", k0.iv, DefaultInterval)
	}
	if k0.c == nil || k0.c.Timeout != 15*time.Second {
		t.Fatalf("default client: got %+v, want non-nil 15s timeout", k0.c)
	}
	if k0.ch == nil || cap(k0.ch) != 1 {
		t.Fatalf("touch channel cap=%d, want 1", cap(k0.ch))
	}

	kNeg := New(sec, nil, -10*time.Second, nil)
	if kNeg.iv != DefaultInterval {
		t.Fatalf("negative interval: got %v, want %v", kNeg.iv, DefaultInterval)
	}

	customClient := &http.Client{Timeout: 3 * time.Second}
	kCustom := New(sec, customClient, 25*time.Millisecond, func(int, error) {})
	if kCustom.c != customClient || kCustom.iv != 25*time.Millisecond || kCustom.cb == nil {
		t.Fatalf("custom New args not preserved: %+v", kCustom)
	}
}

func TestKeeperPeriodicHeartbeatsAndCancel(t *testing.T) {
	t.Parallel()
	var reqCount atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet || r.URL.Path != testBasePath+"/api/kernels" {
			t.Errorf("unexpected request %s %s", r.Method, r.URL.Path)
			http.Error(w, "bad path", http.StatusBadRequest)
			return
		}
		if ua := r.Header.Get("User-Agent"); ua != secreturl.UserAgent {
			t.Errorf("User-Agent=%q, want %q", ua, secreturl.UserAgent)
		}
		reqCount.Add(1)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`[]`))
	}))
	defer srv.Close()

	sec := mustParseSecret(t, srv.URL+testBasePath)
	results := make(chan hbResult, 8)
	k := New(sec, nil, 15*time.Millisecond, func(status int, err error) {
		select {
		case results <- hbResult{status: status, err: err}:
		default:
		}
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	for i := range 2 {
		select {
		case res := <-results:
			if res.status != http.StatusOK || res.err != nil {
				t.Fatalf("heartbeat %d: status=%d err=%v, want 200 nil", i+1, res.status, res.err)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("timed out waiting for heartbeat %d", i+1)
		}
	}

	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Run did not exit promptly after context cancel")
	}
	if reqCount.Load() < 2 {
		t.Fatalf("expected >=2 GET /api/kernels requests, got %d", reqCount.Load())
	}

	// Nil callback must not panic.
	nilDone := make(chan struct{})
	nilHit := make(chan struct{}, 1)
	srv2 := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case nilHit <- struct{}{}:
		default:
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
	}))
	defer srv2.Close()
	ctx2, cancel2 := context.WithCancel(context.Background())
	kNil := New(mustParseSecret(t, srv2.URL+testBasePath), nil, 10*time.Millisecond, nil)
	go func() {
		defer close(nilDone)
		kNil.Run(ctx2)
	}()
	select {
	case <-nilHit:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for nil-callback heartbeat")
	}
	cancel2()
	select {
	case <-nilDone:
	case <-time.After(2 * time.Second):
		t.Fatal("nil-callback Run did not exit after cancel")
	}
}

func TestKeeperTouchResetsTimer(t *testing.T) {
	t.Parallel()
	hits := make(chan hbResult, 4)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
	}))
	defer srv.Close()

	sec := mustParseSecret(t, srv.URL+testBasePath)
	k := New(sec, nil, 80*time.Millisecond, func(status int, err error) {
		hits <- hbResult{status: status, err: err}
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	// Repeatedly Touch() faster than the 80ms interval; also double-Touch to
	// exercise the non-blocking default branch when k.ch is already full.
	ticker := time.NewTicker(20 * time.Millisecond)
	for range 6 {
		<-ticker.C
		k.Touch()
		k.Touch()
		select {
		case res := <-hits:
			ticker.Stop()
			cancel()
			<-done
			t.Fatalf("unexpected heartbeat while touching: %+v", res)
		default:
		}
	}
	ticker.Stop()

	// Once touching stops, a heartbeat must arrive.
	select {
	case res := <-hits:
		if res.status != http.StatusOK || res.err != nil {
			t.Fatalf("post-idle heartbeat: status=%d err=%v, want 200 nil", res.status, res.err)
		}
	case <-time.After(2 * time.Second):
		cancel()
		<-done
		t.Fatal("timed out waiting for heartbeat after Touch stopped")
	}

	cancel()
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("Run did not exit after cancel")
	}
}

func TestKeeperSessionExpiredResponses(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name        string
		status      int
		contentType string
		location    string
	}{
		{name: "401", status: http.StatusUnauthorized, contentType: "application/json"},
		{name: "403", status: http.StatusForbidden, contentType: "application/json"},
		{name: "404", status: http.StatusNotFound, contentType: "application/json"},
		{name: "302", status: http.StatusFound, contentType: "application/json", location: "/account/login"},
		{name: "text_html", status: http.StatusOK, contentType: "text/html; charset=utf-8"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.location != "" {
					w.Header().Set("Location", tc.location)
				}
				w.Header().Set("Content-Type", tc.contentType)
				w.WriteHeader(tc.status)
			}))
			defer srv.Close()

			sec := mustParseSecret(t, srv.URL+testBasePath)
			resCh := make(chan hbResult, 1)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			k := New(sec, nil, 10*time.Millisecond, func(status int, err error) {
				select {
				case resCh <- hbResult{status: status, err: err}:
				default:
				}
				cancel()
			})

			done := make(chan struct{})
			go func() {
				defer close(done)
				k.Run(ctx)
			}()

			select {
			case res := <-resCh:
				if res.status != tc.status {
					t.Fatalf("status=%d, want %d", res.status, tc.status)
				}
				if res.err == nil || !errors.Is(res.err, ErrSessionExpired) || !strings.Contains(res.err.Error(), "kaggle session expired") {
					t.Fatalf("err=%v, want kaggle session expired", res.err)
				}
			case <-time.After(2 * time.Second):
				cancel()
				t.Fatalf("timed out waiting for %s response", tc.name)
			}
			<-done
		})
	}
}

func TestKeeperTransportErrorScrubbed(t *testing.T) {
	t.Parallel()
	rawURL := "https://example.invalid" + testBasePath
	sec := mustParseSecret(t, rawURL)
	leakyErr := errors.New("dial failed for " + rawURL + "/api/kernels token=" + testJWE)
	client := &http.Client{Transport: errRoundTripper{err: leakyErr}}

	resCh := make(chan hbResult, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	k := New(sec, client, 10*time.Millisecond, func(status int, err error) {
		select {
		case resCh <- hbResult{status: status, err: err}:
		default:
		}
		cancel()
	})

	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	select {
	case res := <-resCh:
		if res.status != 0 {
			t.Fatalf("status=%d, want 0 on transport error", res.status)
		}
		if res.err == nil {
			t.Fatal("expected non-nil scrubbed transport error")
		}
		if errors.Is(res.err, ErrSessionExpired) {
			t.Fatalf("transport error must not be ErrSessionExpired: %v", res.err)
		}
		msg := res.err.Error()
		if !strings.Contains(msg, secreturl.Redacted) {
			t.Fatalf("expected %q in scrubbed error, got %q", secreturl.Redacted, msg)
		}
		for _, secret := range []string{testJWE, testBasePath, rawURL} {
			if strings.Contains(msg, secret) {
				t.Fatalf("transport error leaked %q: %q", secret, msg)
			}
		}
	case <-time.After(2 * time.Second):
		cancel()
		t.Fatal("timed out waiting for transport error callback")
	}
	<-done
}
