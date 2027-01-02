package keepalive

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"sync"
	"sync/atomic"
	"syscall"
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

func TestIdleWatcherBeginEndDoNotBlockOnSlowOnTouch(t *testing.T) {
	started := make(chan struct{}, 1)
	release := make(chan struct{})
	var calls atomic.Int32

	w := NewIdleWatcher(
		time.Minute,
		nil,
		WithIdleOnTouch(func(time.Time) {
			if calls.Add(1) == 1 {
				started <- struct{}{}
				<-release
			}
		}),
	)

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.Run(ctx)
	}()

	if !w.BeginInference() {
		t.Fatal("BeginInference returned false")
	}
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for slow onTouch to start")
	}

	// While onTouch is blocked, additional BeginInference and EndInference calls must not block.
	unblocked := make(chan struct{})
	go func() {
		for i := 0; i < 10; i++ {
			if !w.BeginInference() {
				return
			}
			w.EndInference()
		}
		w.EndInference()
		close(unblocked)
	}()

	select {
	case <-unblocked:
	case <-time.After(200 * time.Millisecond):
		close(release)
		cancel()
		<-done
		t.Fatal("BeginInference/EndInference blocked on slow onTouch")
	}

	close(release)
	cancel()
	<-done
}

func TestIdleWatcherOnTouchCoalescesWithinSecondAndFlushesOnCancel(t *testing.T) {
	var clockMu sync.Mutex
	cur := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	nowFn := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return cur
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		cur = cur.Add(d)
		clockMu.Unlock()
	}

	var touchMu sync.Mutex
	var touches []time.Time
	touchCh := make(chan time.Time, 8)

	w := NewIdleWatcher(
		time.Minute,
		nil,
		WithIdleNow(nowFn),
		WithIdleOnTouch(func(ts time.Time) {
			touchMu.Lock()
			touches = append(touches, ts)
			touchMu.Unlock()
			touchCh <- ts
		}),
	)

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.Run(ctx)
	}()

	// Burst 20 begin/end pairs within the same UTC second (12:00:00Z).
	for i := 0; i < 20; i++ {
		if !w.BeginInference() {
			t.Fatalf("BeginInference #%d returned false", i)
		}
		advance(20 * time.Millisecond)
		w.EndInference()
	}

	select {
	case got := <-touchCh:
		if got.UTC().Truncate(time.Second) != time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC) {
			t.Fatalf("first touch = %v, want in 12:00:00Z", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for first coalesced touch")
	}

	// Ensure no duplicate callback fires for the same UTC second.
	select {
	case extra := <-touchCh:
		t.Fatalf("unexpected duplicate touch within same UTC second: %v", extra)
	case <-time.After(50 * time.Millisecond):
	}

	// Advance into the next UTC second (12:00:01Z) and burst again.
	advance(time.Second)
	for i := 0; i < 10; i++ {
		w.BeginInference()
		advance(10 * time.Millisecond)
		w.EndInference()
	}

	select {
	case got := <-touchCh:
		if got.UTC().Truncate(time.Second) != time.Date(2027, 1, 2, 12, 0, 1, 0, time.UTC) {
			t.Fatalf("second touch = %v, want in 12:00:01Z", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for second-bucket touch")
	}

	// Advance into 12:00:02Z, touch once, and immediately cancel ctx; Run must flush before returning.
	advance(time.Second)
	w.BeginInference()
	w.EndInference()
	cancel()
	<-done

	touchMu.Lock()
	gotCount := len(touches)
	last := touches[len(touches)-1]
	touchMu.Unlock()

	if gotCount != 3 {
		t.Fatalf("onTouch called %d times, want 3 (one per UTC second)", gotCount)
	}
	if last.UTC().Truncate(time.Second) != time.Date(2027, 1, 2, 12, 0, 2, 0, time.UTC) {
		t.Fatalf("final flushed touch = %v, want in 12:00:02Z", last)
	}
}

func TestIdleWatcherOnTouchFlushesWhenTimeoutZero(t *testing.T) {
	var clockMu sync.Mutex
	cur := time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC)
	nowFn := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return cur
	}
	advance := func(d time.Duration) {
		clockMu.Lock()
		cur = cur.Add(d)
		clockMu.Unlock()
	}

	touchCh := make(chan time.Time, 4)
	w := NewIdleWatcher(
		0,
		nil,
		WithIdleNow(nowFn),
		WithIdleOnTouch(func(ts time.Time) {
			touchCh <- ts
		}),
	)

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.Run(ctx)
	}()

	w.BeginInference()
	w.EndInference()

	select {
	case got := <-touchCh:
		if got.UTC().Truncate(time.Second) != time.Date(2027, 1, 2, 12, 0, 0, 0, time.UTC) {
			t.Fatalf("first touch = %v, want in 12:00:00Z", got)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for onTouch when timeout == 0")
	}

	advance(time.Second)
	w.BeginInference()
	w.EndInference()
	cancel()
	<-done

	select {
	case got := <-touchCh:
		if got.UTC().Truncate(time.Second) != time.Date(2027, 1, 2, 12, 0, 1, 0, time.UTC) {
			t.Fatalf("cancel flush touch = %v, want in 12:00:01Z", got)
		}
	default:
		t.Fatal("expected pending touch to flush on cancel when timeout == 0")
	}
}

func TestIdleWatcherMonotonicLastActivity(t *testing.T) {
	var clockMu sync.Mutex
	cur := time.Date(2027, 1, 2, 12, 0, 10, 0, time.UTC)
	nowFn := func() time.Time {
		clockMu.Lock()
		defer clockMu.Unlock()
		return cur
	}

	w := NewIdleWatcher(time.Minute, nil, WithIdleNow(nowFn))

	// Move clock backward to simulate slightly out-of-order concurrent timestamp reads.
	clockMu.Lock()
	cur = time.Date(2027, 1, 2, 12, 0, 5, 0, time.UTC)
	clockMu.Unlock()

	if !w.BeginInference() {
		t.Fatal("BeginInference returned false")
	}
	w.EndInference()

	want := time.Date(2027, 1, 2, 12, 0, 10, 0, time.UTC)
	if got := w.LastActivity(); !got.Equal(want) {
		t.Fatalf("LastActivity moved backward: got %v, want %v", got, want)
	}
}

func BenchmarkIdleWatcherBeginEnd(b *testing.B) {
	statePath := filepath.Join(b.TempDir(), "kgrun.pid.idle.json")
	var writes atomic.Int64

	type idleState struct {
		IdleTimeout  string `json:"idle_timeout,omitempty"`
		LastActivity string `json:"last_activity,omitempty"`
	}

	writeIdleState := func(t time.Time) {
		st := idleState{
			IdleTimeout:  "15m0s",
			LastActivity: t.UTC().Format(time.RFC3339),
		}
		raw, err := json.Marshal(st)
		if err != nil {
			return
		}
		data := append(raw, '\n')
		if fi, err := os.Lstat(statePath); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
			return
		}
		f, err := os.OpenFile(statePath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC|syscall.O_NOFOLLOW, 0o600)
		if err != nil {
			return
		}
		_, _ = f.Write(data)
		_ = f.Chmod(0o600)
		_ = f.Close()
		writes.Add(1)
	}

	w := NewIdleWatcher(15*time.Minute, nil, WithIdleOnTouch(writeIdleState))
	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		w.Run(ctx)
	}()

	b.ReportAllocs()
	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		for pb.Next() {
			if w.BeginInference() {
				w.EndInference()
			}
		}
	})
	b.StopTimer()

	cancel()
	<-done

	totalWrites := writes.Load()
	b.ReportMetric(float64(totalWrites), "writes")
	b.ReportMetric(float64(totalWrites)/float64(b.N), "writes/op")
}
