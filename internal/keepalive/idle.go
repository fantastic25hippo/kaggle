package keepalive

import (
	"context"
	"sync"
	"time"
)

const defaultIdlePollInterval = time.Second

// IdleOption customizes an IdleWatcher.
type IdleOption func(*IdleWatcher)

// WithIdleNow overrides the clock used by IdleWatcher (for deterministic tests).
func WithIdleNow(fn func() time.Time) IdleOption {
	return func(w *IdleWatcher) {
		if fn != nil {
			w.now = fn
		}
	}
}

// WithIdlePollInterval overrides the polling interval used by IdleWatcher.
func WithIdlePollInterval(d time.Duration) IdleOption {
	return func(w *IdleWatcher) {
		if d > 0 {
			w.pollInterval = d
		}
	}
}

// WithIdleOnTouch registers a callback invoked asynchronously by Run when
// inference activity advances lastActivity to a newer UTC second.
func WithIdleOnTouch(fn func(time.Time)) IdleOption {
	return func(w *IdleWatcher) {
		w.onTouch = fn
	}
}

// IdleWatcher tracks in-flight inference requests and triggers onIdle once
// inactivity reaches timeout with zero requests in flight.
//
// inFlight, lastActivity, touched, and stopping are guarded by the single mutex mu:
// tryBeginStop atomically (under mu) verifies zero in-flight and an expired
// idle window and flips stopping before onIdle runs, so a request admitted
// via BeginInference can never race the fire decision and be killed
// mid-flight. Once stopping is set, BeginInference rejects new requests.
type IdleWatcher struct {
	timeout      time.Duration
	pollInterval time.Duration
	now          func() time.Time
	onIdle       func(context.Context)
	onTouch      func(time.Time)
	touchCh      chan struct{}

	mu           sync.Mutex
	inFlight     int64
	lastActivity time.Time
	touched      bool
	stopping     bool
}

// NewIdleWatcher creates an IdleWatcher initialized with the current time.
// A non-positive timeout disables idle triggering.
func NewIdleWatcher(timeout time.Duration, onIdle func(context.Context), opts ...IdleOption) *IdleWatcher {
	w := &IdleWatcher{
		timeout: timeout,
		now:     time.Now,
		onIdle:  onIdle,
		touchCh: make(chan struct{}, 1),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(w)
		}
	}
	w.lastActivity = w.now().UTC()
	return w
}

// BeginInference records the start of an inference request. It returns
// false once the watcher is stopping (idle autostop in progress), in which
// case the caller must not forward the request. A nil watcher admits.
func (w *IdleWatcher) BeginInference() bool {
	if w == nil {
		return true
	}
	t := w.now().UTC()
	w.mu.Lock()
	if w.stopping {
		w.mu.Unlock()
		return false
	}
	w.inFlight++
	if t.After(w.lastActivity) {
		w.lastActivity = t
	}
	w.touched = true
	w.mu.Unlock()
	w.signalTouch()
	return true
}

// EndInference records completion of an inference request, updating
// lastActivity before decrementing the in-flight counter. It pairs with a
// successful BeginInference; the counter never goes negative.
func (w *IdleWatcher) EndInference() {
	if w == nil {
		return
	}
	t := w.now().UTC()
	w.mu.Lock()
	if w.inFlight > 0 {
		w.inFlight--
	}
	if t.After(w.lastActivity) {
		w.lastActivity = t
	}
	w.touched = true
	w.mu.Unlock()
	w.signalTouch()
}

func (w *IdleWatcher) signalTouch() {
	if w.onTouch == nil || w.touchCh == nil {
		return
	}
	select {
	case w.touchCh <- struct{}{}:
	default:
	}
}

func (w *IdleWatcher) touchSnapshot() (time.Time, bool) {
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.lastActivity, w.touched
}

// tryBeginStop atomically claims the stop transition: under mu it verifies
// the watcher is not already stopping, no inference is in flight, and the
// idle window has expired, then sets stopping before releasing mu. At most
// one caller ever observes true.
func (w *IdleWatcher) tryBeginStop() bool {
	if w == nil || w.timeout <= 0 {
		return false
	}
	t := w.now().UTC()
	w.mu.Lock()
	defer w.mu.Unlock()
	if w.stopping || w.inFlight > 0 || t.Sub(w.lastActivity) < w.timeout {
		return false
	}
	w.stopping = true
	return true
}

// InFlight returns the number of currently active inference requests.
func (w *IdleWatcher) InFlight() int64 {
	if w == nil {
		return 0
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.inFlight
}

// LastActivity returns the timestamp of the most recent inference activity.
func (w *IdleWatcher) LastActivity() time.Time {
	if w == nil {
		return time.Time{}
	}
	w.mu.Lock()
	defer w.mu.Unlock()
	return w.lastActivity
}

// Run blocks until ctx is canceled or idle timeout fires with zero in-flight requests.
// While running, Run asynchronously drains touch signals and invokes onTouch at most
// once per UTC second, flushing any pending newer second before returning.
func (w *IdleWatcher) Run(ctx context.Context) {
	if w == nil {
		<-ctx.Done()
		return
	}
	var (
		hasFlushed     bool
		lastFlushedSec int64
	)
	flushTouch := func() {
		if w.onTouch == nil {
			return
		}
		t, touched := w.touchSnapshot()
		if !touched {
			return
		}
		sec := t.UTC().Unix()
		if hasFlushed && sec <= lastFlushedSec {
			return
		}
		hasFlushed = true
		lastFlushedSec = sec
		w.onTouch(t)
	}
	if w.timeout <= 0 {
		for {
			select {
			case <-ctx.Done():
				flushTouch()
				return
			case <-w.touchCh:
				flushTouch()
			}
		}
	}
	interval := w.pollInterval
	if interval <= 0 {
		interval = min(w.timeout/4, defaultIdlePollInterval)
	}
	if interval < 10*time.Millisecond {
		interval = 10 * time.Millisecond
	}
	t := time.NewTicker(interval)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			flushTouch()
			return
		case <-w.touchCh:
			flushTouch()
		case <-t.C:
			if w.tryBeginStop() {
				flushTouch()
				if w.onIdle != nil {
					w.onIdle(ctx)
				}
				return
			}
		}
	}
}
