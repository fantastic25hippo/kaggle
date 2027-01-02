package keepalive

import (
	"context"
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
	var touches atomic.Int32
	w := NewIdleWatcher(
		0,
		func(context.Context) { fired.Store(true) },
		WithIdlePollInterval(5*time.Millisecond),
		WithIdleOnTouch(func(time.Time) { touches.Add(1) }),
	)
	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.Run(ctx)
	}()
	for i := 0; i < 20; i++ {
		w.BeginInference()
		w.EndInference()
	}
	<-done
	if fired.Load() {
		t.Fatal("onIdle must not fire when timeout == 0")
	}
	if got := touches.Load(); got != 0 {
		t.Fatalf("onTouch called %d times when timeout == 0, want 0", got)
	}
}

func TestIdleWatcherCoalescesTouchBurst(t *testing.T) {
	var touches atomic.Int32
	var lastMu sync.Mutex
	var lastTouch time.Time
	w := NewIdleWatcher(
		5*time.Second,
		nil,
		WithIdlePollInterval(10*time.Millisecond),
		WithIdleTouchInterval(80*time.Millisecond),
		WithIdleOnTouch(func(ts time.Time) {
			touches.Add(1)
			lastMu.Lock()
			lastTouch = ts
			lastMu.Unlock()
		}),
	)
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.Run(ctx)
	}()

	// Fire a burst of 50 concurrent begin/end pairs within ~5ms.
	var wg sync.WaitGroup
	for i := 0; i < 50; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if w.BeginInference() {
				w.EndInference()
			}
		}()
	}
	wg.Wait()
	// Wait past one touchInterval so trailing edge flushes.
	time.Sleep(150 * time.Millisecond)
	cancel()
	<-done

	got := touches.Load()
	if got < 1 || got > 3 {
		t.Fatalf("expected coalesced onTouch calls in [1..3] for 100 burst events, got %d", got)
	}
	lastMu.Lock()
	lt := lastTouch
	lastMu.Unlock()
	if lt.IsZero() {
		t.Fatal("expected non-zero lastTouch timestamp")
	}
}
