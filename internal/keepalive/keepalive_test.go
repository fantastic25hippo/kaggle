package keepalive_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	testJWE  = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..KA_IV_0001.KA_CT_0002.KA_TAG_0003"
	testPath = "/k/87654321/" + testJWE + "/proxy"
)

func assertNoSecretLeak(t *testing.T, msg string) {
	t.Helper()
	if strings.Contains(msg, testJWE) || strings.Contains(msg, testPath) || strings.Contains(msg, "/k/87654321/") {
		t.Fatalf("secret leaked in message: %q", msg)
	}
}

func TestKeeperTickAndTouchReset(t *testing.T) {
	t.Parallel()
	var pings atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == testPath+"/api/kernels" {
			pings.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}

	got := make(chan struct {
		status int
		err    error
	}, 4)
	k := keepalive.New(sec, nil, 50*time.Millisecond, func(st int, err error) {
		select {
		case got <- struct {
			status int
			err    error
		}{st, err}:
		default:
		}
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	// Repeated Touch() calls should prevent ticks from firing.
	for i := 0; i < 4; i++ {
		time.Sleep(20 * time.Millisecond)
		k.Touch()
	}
	if n := pings.Load(); n != 0 {
		cancel()
		<-done
		t.Fatalf("expected 0 pings while Touch() active, got %d", n)
	}

	// Let a tick fire.
	select {
	case ev := <-got:
		if ev.status != http.StatusOK || ev.err != nil {
			cancel()
			<-done
			t.Fatalf("got (%d, %v), want (200, nil)", ev.status, ev.err)
		}
	case <-time.After(time.Second):
		cancel()
		<-done
		t.Fatal("timed out waiting for keepalive tick")
	}

	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("Run did not exit after cancel")
	}
}

func TestKeeperHTTPStatusesAndExpiry(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name        string
		status      int
		contentType string
		location    string
		wantExpired bool
		wantErrSub  string
	}{
		{name: "401_expired", status: http.StatusUnauthorized, wantExpired: true},
		{name: "403_expired", status: http.StatusForbidden, wantExpired: true},
		{name: "302_expired", status: http.StatusFound, location: "https://example.invalid" + testPath + "/login", wantExpired: true},
		{name: "200_html_expired", status: http.StatusOK, contentType: "text/html; charset=utf-8", wantExpired: true},
		{name: "500_error", status: http.StatusInternalServerError, contentType: "application/json", wantErrSub: "500"},
		{name: "503_error", status: http.StatusServiceUnavailable, contentType: "application/json", wantErrSub: "503"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if tc.contentType != "" {
					w.Header().Set("Content-Type", tc.contentType)
				}
				if tc.location != "" {
					w.Header().Set("Location", tc.location)
				}
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte("body"))
			}))
			defer srv.Close()

			sec, err := secreturl.Parse(srv.URL + testPath)
			if err != nil {
				t.Fatal(err)
			}

			type result struct {
				status int
				err    error
			}
			ch := make(chan result, 1)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			k := keepalive.New(sec, nil, 15*time.Millisecond, func(st int, err error) {
				select {
				case ch <- result{st, err}:
				default:
				}
			})
			done := make(chan struct{})
			go func() {
				defer close(done)
				k.Run(ctx)
			}()

			select {
			case res := <-ch:
				cancel()
				<-done
				if res.status != tc.status {
					t.Fatalf("status=%d, want %d", res.status, tc.status)
				}
				if res.err == nil {
					t.Fatalf("expected non-nil error for %s", tc.name)
				}
				assertNoSecretLeak(t, res.err.Error())
				if tc.wantExpired {
					if !errors.Is(res.err, keepalive.ErrSessionExpired) {
						t.Fatalf("expected ErrSessionExpired, got %v", res.err)
					}
				} else {
					if errors.Is(res.err, keepalive.ErrSessionExpired) {
						t.Fatalf("did not expect ErrSessionExpired for %s", tc.name)
					}
					if !strings.Contains(res.err.Error(), tc.wantErrSub) {
						t.Fatalf("err=%q does not contain %q", res.err.Error(), tc.wantErrSub)
					}
				}
			case <-time.After(time.Second):
				cancel()
				<-done
				t.Fatal("timed out waiting for callback")
			}
		})
	}
}

func TestKeeperTransportErrorScrubbed(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
	rawURL := srv.URL + testPath
	srv.Close()

	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}
	ch := make(chan struct {
		status int
		err    error
	}, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	k := keepalive.New(sec, nil, 15*time.Millisecond, func(st int, err error) {
		select {
		case ch <- struct {
			status int
			err    error
		}{st, err}:
		default:
		}
	})
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	select {
	case res := <-ch:
		cancel()
		<-done
		if res.status != 0 || res.err == nil {
			t.Fatalf("got (%d, %v), want (0, non-nil err)", res.status, res.err)
		}
		assertNoSecretLeak(t, res.err.Error())
	case <-time.After(time.Second):
		cancel()
		<-done
		t.Fatal("timed out waiting for transport error callback")
	}
}

func TestKeeperNilSecretNoPanic(t *testing.T) {
	t.Parallel()
	ch := make(chan struct {
		status int
		err    error
	}, 1)
	k := keepalive.New(nil, nil, 15*time.Millisecond, func(st int, err error) {
		select {
		case ch <- struct {
			status int
			err    error
		}{st, err}:
		default:
		}
	})
	k.Touch()

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	select {
	case res := <-ch:
		cancel()
		<-done
		if res.status != 0 || res.err == nil || !strings.Contains(res.err.Error(), "nil SecretURL") {
			t.Fatalf("got (%d, %v), want (0, nil SecretURL)", res.status, res.err)
		}
	case <-time.After(time.Second):
		cancel()
		<-done
		t.Fatal("timed out waiting for nil secret callback")
	}
}

func TestKeeperZeroPostCancelCallbacks(t *testing.T) {
	t.Parallel()
	inFlight := make(chan struct{}, 1)
	release := make(chan struct{})
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }
	defer unblock()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case inFlight <- struct{}{}:
		default:
		}
		select {
		case <-release:
		case <-r.Context().Done():
		}
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}

	var cbCalls atomic.Int32
	k := keepalive.New(sec, nil, 15*time.Millisecond, func(st int, err error) {
		cbCalls.Add(1)
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	select {
	case <-inFlight:
	case <-time.After(time.Second):
		cancel()
		unblock()
		<-done
		t.Fatal("timed out waiting for in-flight request")
	}

	cancel()
	unblock()

	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatal("Run did not exit after cancel")
	}

	if got := cbCalls.Load(); got != 0 {
		t.Fatalf("expected 0 callbacks after cancel, got %d", got)
	}
}
