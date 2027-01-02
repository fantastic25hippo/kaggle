package keepalive

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func TestIdleWatcherInFlightBlocksAndCompletionResetsClock(t *testing.T) {
	var mu sync.Mutex
	cur := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	nowFn := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return cur
	}
	advance := func(d time.Duration) {
		mu.Lock()
		cur = cur.Add(d)
		mu.Unlock()
	}

	var fired atomic.Int32
	firedCh := make(chan struct{}, 1)
	w := NewIdleWatcher(
		1*time.Minute,
		func(context.Context) {
			fired.Add(1)
			firedCh <- struct{}{}
		},
		WithIdleNow(nowFn),
		WithIdlePollInterval(10*time.Millisecond),
	)

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.Run(ctx)
	}()

	// Begin inference and advance well past timeout: must NOT fire.
	w.BeginInference()
	if got := w.InFlight(); got != 1 {
		t.Fatalf("InFlight = %d, want 1", got)
	}
	advance(5 * time.Minute)
	select {
	case <-firedCh:
		t.Fatal("idle triggered while inference was in flight")
	case <-time.After(50 * time.Millisecond):
	}

	// End inference: resets lastActivity to current time, so must NOT fire yet.
	w.EndInference()
	if got := w.InFlight(); got != 0 {
		t.Fatalf("InFlight after end = %d, want 0", got)
	}
	endTime := nowFn()
	if !w.LastActivity().Equal(endTime) {
		t.Fatalf("LastActivity = %v, want %v", w.LastActivity(), endTime)
	}
	select {
	case <-firedCh:
		t.Fatal("idle triggered immediately after inference ended")
	case <-time.After(50 * time.Millisecond):
	}

	// Advance past idle timeout with 0 in-flight: must fire once.
	advance(2 * time.Minute)
	select {
	case <-firedCh:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for idle trigger")
	}
	<-done
	if got := fired.Load(); got != 1 {
		t.Fatalf("onIdle fired %d times, want 1", got)
	}
}

// TestIdleWatcherBeginVsTryBeginStopRace is the a4 TOCTOU regression test:
// BeginInference and tryBeginStop are serialized under one mutex, so a
// request can never be admitted while stopping is set, and the stop
// transition can never be claimed while a request is in flight.
func TestIdleWatcherBeginVsTryBeginStopRace(t *testing.T) {
	var mu sync.Mutex
	cur := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	nowFn := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return cur
	}
	advance := func(d time.Duration) {
		mu.Lock()
		cur = cur.Add(d)
		mu.Unlock()
	}

	// Sequential determinism: in-flight blocks the claim; after End and
	// expiry the claim succeeds exactly once and rejects later begins.
	w := NewIdleWatcher(time.Minute, nil, WithIdleNow(nowFn))
	if !w.BeginInference() {
		t.Fatal("BeginInference rejected before stopping")
	}
	advance(5 * time.Minute)
	if w.tryBeginStop() {
		t.Fatal("tryBeginStop claimed stop while inference in flight")
	}
	w.EndInference()
	if w.tryBeginStop() {
		t.Fatal("tryBeginStop claimed stop before idle window expired after End")
	}
	advance(2 * time.Minute)
	if !w.tryBeginStop() {
		t.Fatal("tryBeginStop did not claim stop after expiry with zero in-flight")
	}
	if w.BeginInference() {
		t.Fatal("BeginInference admitted a request while stopping")
	}
	if w.tryBeginStop() {
		t.Fatal("tryBeginStop claimed the stop transition twice")
	}

	// Concurrent invariant over many races: with an expired clock and no
	// EndInference calls, a successful Begin and a successful claim are
	// mutually exclusive (whichever takes mu first wins, the other loses).
	for iter := 0; iter < 200; iter++ {
		w2 := NewIdleWatcher(time.Minute, nil, WithIdleNow(nowFn))
		advance(2 * time.Minute) // expire the idle window
		start := make(chan struct{})
		var begins, stops atomic.Int32
		var wg sync.WaitGroup
		for i := 0; i < 8; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				if w2.BeginInference() {
					begins.Add(1)
				}
			}()
			wg.Add(1)
			go func() {
				defer wg.Done()
				<-start
				if w2.tryBeginStop() {
					stops.Add(1)
				}
			}()
		}
		close(start)
		wg.Wait()
		if stops.Load() > 1 {
			t.Fatalf("iter %d: stop claimed %d times, want at most 1", iter, stops.Load())
		}
		if stops.Load() == 1 && begins.Load() > 0 {
			t.Fatalf("iter %d: request admitted while stopping (begins=%d stops=%d)", iter, begins.Load(), stops.Load())
		}
		if got := w2.InFlight(); got != int64(begins.Load()) {
			t.Fatalf("iter %d: InFlight=%d, want begins=%d", iter, got, begins.Load())
		}
	}
}

func TestIdleWatcherDisabledWhenZero(t *testing.T) {
	var fired atomic.Bool
	w := NewIdleWatcher(0, func(context.Context) { fired.Store(true) }, WithIdlePollInterval(5*time.Millisecond))
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	w.Run(ctx)
	if fired.Load() {
		t.Fatal("onIdle must not fire when timeout == 0")
	}
}

func TestKeeperHeartbeatsNeverResetIdleWatcher(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == testBasePath+"/api/kernels":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"kid-idle"}]`))
		case strings.HasPrefix(r.URL.Path, testBasePath+"/api/kernels/kid-idle/channels"):
			conn, rw, ok := acceptTestWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			raw, err := readTestWSFrame(rw.Reader)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID string `json:"msg_id"`
				} `json:"header"`
			}
			if err := json.Unmarshal(raw, &req); err != nil {
				return
			}
			replyWSExecOK(rw, req.Header.MsgID)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	var mu sync.Mutex
	cur := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	nowFn := func() time.Time {
		mu.Lock()
		defer mu.Unlock()
		return cur
	}
	advance := func(d time.Duration) {
		mu.Lock()
		cur = cur.Add(d)
		mu.Unlock()
	}

	idleFired := make(chan struct{}, 1)
	watcher := NewIdleWatcher(
		1*time.Minute,
		func(context.Context) { idleFired <- struct{}{} },
		WithIdleNow(nowFn),
		WithIdlePollInterval(10*time.Millisecond),
	)
	initialLastActivity := watcher.LastActivity()

	sec := mustParseSecret(t, srv.URL+testBasePath)
	wsProbes := make(chan ProbeResult, 8)
	keeper := New(sec, nil, 15*time.Millisecond, nil, WithOnProbe(func(res ProbeResult) {
		select {
		case wsProbes <- res:
		default:
		}
	}))

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	kaDone, idleDone := make(chan struct{}), make(chan struct{})
	go func() { defer close(kaDone); keeper.Run(ctx) }()
	go func() { defer close(idleDone); watcher.Run(ctx) }()

	for range 2 {
		select {
		case res := <-wsProbes:
			if res.Mode != ModeWS || res.Err != nil {
				t.Fatalf("WS heartbeat failed: %+v", res)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for WS heartbeat")
		}
	}

	if got := watcher.LastActivity(); !got.Equal(initialLastActivity) {
		t.Fatalf("Keeper heartbeats modified IdleWatcher.LastActivity(): got %v, want %v", got, initialLastActivity)
	}

	advance(2 * time.Minute)
	select {
	case <-idleFired:
	case <-time.After(2 * time.Second):
		t.Fatal("IdleWatcher did not fire after timeout while Keeper heartbeats ran")
	}

	cancel()
	<-kaDone
	<-idleDone
	if got := watcher.LastActivity(); !got.Equal(initialLastActivity) {
		t.Fatalf("IdleWatcher.LastActivity() changed to %v, want %v", got, initialLastActivity)
	}
}
