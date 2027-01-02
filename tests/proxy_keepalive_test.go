package tests

import (
	"context"
	"net/http"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/keepalive"
)

func TestKeepAliveIdleOnly(t *testing.T) {
	t.Parallel()
	var pings atomic.Int32
	_, u := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == sentinelPath+"/api/kernels" {
			pings.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	})

	var pinged atomic.Int32
	const idleInterval = 250 * time.Millisecond
	k := keepalive.New(u, nil, idleInterval, func(status int, err error) {
		if status == http.StatusOK && err == nil {
			pinged.Add(1)
		}
	})

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	// Touch continuously for > idleInterval (10 * 30ms = 300ms > 250ms) with generous
	// scheduling margin so CPU contention under -race cannot cause a spurious idle ping.
	for i := 0; i < 10; i++ {
		time.Sleep(30 * time.Millisecond)
		k.Touch()
	}
	if n := pings.Load(); n != 0 {
		t.Fatalf("expected 0 pings during continuous activity, got %d", n)
	}

	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) && (pings.Load() < 1 || pinged.Load() < 1) {
		time.Sleep(10 * time.Millisecond)
	}
	if n := pings.Load(); n < 1 {
		t.Fatalf("expected >=1 ping after idle gap, got %d", n)
	}
	if pinged.Load() < 1 {
		t.Fatalf("expected onPing callback with 200/nil")
	}

	cancel()
	select {
	case <-done:
	case <-time.After(time.Second):
		t.Fatalf("keepalive.Run did not stop on ctx cancel")
	}
}
