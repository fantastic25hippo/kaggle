package jws_test

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestFindKernelReadOnly(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		status    int
		body      string
		wantID    string
		wantErr   bool
		wantExpir bool
	}{
		{name: "empty_list", status: http.StatusOK, body: `[]`, wantID: ""},
		{name: "active_kernel", status: http.StatusOK, body: `[{"id":""},{"id":"kid-active"}]`, wantID: "kid-active"},
		{name: "invalid_json", status: http.StatusOK, body: `not-json`, wantErr: true},
		{name: "expired_401", status: http.StatusUnauthorized, body: ``, wantErr: true, wantExpir: true},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var postCalls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.Method == http.MethodPost {
					postCalls.Add(1)
				}
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(tc.status)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()

			sec, err := secreturl.Parse(srv.URL + testPath)
			if err != nil {
				t.Fatal(err)
			}
			client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
			kid, err := client.FindKernel(context.Background())
			if postCalls.Load() != 0 {
				t.Fatalf("FindKernel sent %d POST requests, want 0", postCalls.Load())
			}
			if tc.wantErr {
				if err == nil {
					t.Fatalf("expected error, got nil (kid=%q)", kid)
				}
				if tc.wantExpir && err != jws.ErrSessionExpired {
					t.Fatalf("err=%v, want ErrSessionExpired", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected err: %v", err)
			}
			if kid != tc.wantID {
				t.Fatalf("kid=%q, want %q", kid, tc.wantID)
			}
		})
	}
}

func TestEnsureKernelCreatesWhenEmpty(t *testing.T) {
	t.Parallel()
	var postCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodGet {
			_, _ = w.Write([]byte(`[]`))
			return
		}
		if r.Method == http.MethodPost {
			postCalls.Add(1)
			_, _ = w.Write([]byte(`{"id":"kid-new"}`))
			return
		}
		w.WriteHeader(http.StatusMethodNotAllowed)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
	kid, err := client.EnsureKernel(context.Background())
	if err != nil {
		t.Fatalf("EnsureKernel err: %v", err)
	}
	if kid != "kid-new" {
		t.Fatalf("kid=%q, want kid-new", kid)
	}
	if postCalls.Load() != 1 {
		t.Fatalf("postCalls=%d, want 1", postCalls.Load())
	}
}
