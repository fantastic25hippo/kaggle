package keepalive_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testJWE = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"
const testProxyPath = "/k/12345678/" + testJWE + "/proxy"

type pingResult struct {
	status int
	err    error
}

func runSinglePing(t *testing.T, sec *secreturl.SecretURL) pingResult {
	t.Helper()
	ch := make(chan pingResult, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	k := keepalive.New(sec, nil, 15*time.Millisecond, func(st int, err error) {
		select {
		case ch <- pingResult{status: st, err: err}:
			cancel()
		default:
		}
	})
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	var res pingResult
	select {
	case res = <-ch:
	case <-time.After(2 * time.Second):
		cancel()
		t.Fatal("timed out waiting for keepalive callback")
	}
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("keepalive.Run did not exit after cancel")
	}
	return res
}

func TestKeepAliveSessionExpiredCallback(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name   string
		status int
		ct     string
	}{
		{"401", http.StatusUnauthorized, "application/json"},
		{"403", http.StatusForbidden, "application/json"},
		{"404", http.StatusNotFound, "application/json"},
		{"html", http.StatusOK, "text/html"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", tc.ct)
				w.WriteHeader(tc.status)
			}))
			defer srv.Close()

			sec, err := secreturl.Parse(srv.URL + testProxyPath)
			if err != nil {
				t.Fatal(err)
			}
			res := runSinglePing(t, sec)
			if res.status != tc.status {
				t.Fatalf("status=%d want %d", res.status, tc.status)
			}
			if !errors.Is(res.err, keepalive.ErrSessionExpired) {
				t.Fatalf("err=%v want ErrSessionExpired", res.err)
			}
		})
	}
}

func TestKeepAliveTransportErrorIsScrubbed(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	rawURL := srv.URL + testProxyPath
	srv.Close()

	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}
	res := runSinglePing(t, sec)
	if res.status != 0 || res.err == nil {
		t.Fatalf("expected status=0 and non-nil error, got status=%d err=%v", res.status, res.err)
	}
	if errors.Is(res.err, keepalive.ErrSessionExpired) {
		t.Fatalf("transport error must not be ErrSessionExpired: %v", res.err)
	}
	msg := res.err.Error()
	if strings.Contains(msg, testJWE) || strings.Contains(msg, testProxyPath) || strings.Contains(msg, rawURL) {
		t.Fatalf("keepalive transport error leaked secret: %q", msg)
	}
}
