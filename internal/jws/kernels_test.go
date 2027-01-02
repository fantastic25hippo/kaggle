package jws_test

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestListKernelsDoesNotCreate(t *testing.T) {
	var postCount atomic.Int32
	var body atomic.Value
	body.Store(`[]`)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == testPath+"/api/kernels":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(body.Load().(string)))
		case r.Method == http.MethodPost && r.URL.Path == testPath+"/api/kernels":
			postCount.Add(1)
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"id":"should-not-happen"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))

	ks, err := client.ListKernels(context.Background())
	if err != nil {
		t.Fatalf("ListKernels empty err: %v", err)
	}
	if len(ks) != 0 {
		t.Fatalf("expected 0 kernels, got %+v", ks)
	}
	if postCount.Load() != 0 {
		t.Fatalf("ListKernels must never POST /api/kernels, got %d", postCount.Load())
	}

	body.Store(`[{"id":"k-1","name":"python3","execution_state":"idle"},{"id":""},{"id":"k-2"}]`)
	ks, err = client.ListKernels(context.Background())
	if err != nil {
		t.Fatalf("ListKernels populated err: %v", err)
	}
	if len(ks) != 2 || ks[0].ID != "k-1" || ks[1].ID != "k-2" {
		t.Fatalf("unexpected kernels: %+v", ks)
	}

	body.Store(`not-json`)
	if _, err := client.ListKernels(context.Background()); err == nil {
		t.Fatalf("expected invalid JSON error")
	}
}

func TestDeleteKernelAndShutdownServer(t *testing.T) {
	var deletedPath atomic.Value
	var shutdownCalls atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodDelete && strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/"):
			deletedPath.Store(r.URL.EscapedPath())
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodPost && r.URL.Path == testPath+"/api/shutdown":
			shutdownCalls.Add(1)
			w.WriteHeader(http.StatusOK)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))

	if err := client.DeleteKernel(context.Background(), "  "); err == nil {
		t.Fatalf("expected error on empty kernel id")
	}
	if err := client.DeleteKernel(context.Background(), "kid-1/sub"); err != nil {
		t.Fatalf("DeleteKernel err: %v", err)
	}
	// KNOWN FLAG for A1..A5 (impl-7, do not fix here): S3
	// secreturl.NewRequest clears RawPath (url.go:351), so the
	// PathEscape("%2F") segment is re-escaped on the wire (%252F).
	// Real kernel IDs are UUIDs without '/', so this is inert in practice;
	// a proper fix must preserve valid RawPath without weakening S3
	// strict path validation — deferred to A1..A5 review.
	if got := deletedPath.Load().(string); !strings.HasSuffix(got, "/api/kernels/kid-1%252Fsub") {
		t.Fatalf("expected escaped kernel path, got %q", got)
	}
	if err := client.ShutdownServer(context.Background()); err != nil {
		t.Fatalf("ShutdownServer err: %v", err)
	}
	if shutdownCalls.Load() != 1 {
		t.Fatalf("expected 1 shutdown call, got %d", shutdownCalls.Load())
	}
}

func TestKernelTeardownErrorsScrubbedAndSessionExpired(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case testPath + "/api/kernels":
			w.WriteHeader(http.StatusUnauthorized)
		case testPath + "/api/kernels/kid-1":
			w.WriteHeader(http.StatusInternalServerError)
		case testPath + "/api/shutdown":
			time.Sleep(250 * time.Millisecond)
			w.WriteHeader(http.StatusOK)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))

	if _, err := client.ListKernels(context.Background()); !errors.Is(err, jws.ErrSessionExpired) {
		t.Fatalf("expected ErrSessionExpired, got %v", err)
	}
	if err := client.DeleteKernel(context.Background(), "kid-1"); err == nil {
		t.Fatalf("expected error on HTTP 500")
	} else if strings.Contains(err.Error(), testJWE) || strings.Contains(err.Error(), testPath) {
		t.Fatalf("secret leaked in DeleteKernel error: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	if err := client.ShutdownServer(ctx); err == nil {
		t.Fatalf("expected timeout error on stalled shutdown")
	} else if strings.Contains(err.Error(), testJWE) || strings.Contains(err.Error(), testPath) {
		t.Fatalf("secret leaked in ShutdownServer error: %v", err)
	}
}
