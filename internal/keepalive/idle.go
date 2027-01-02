package keepalive

import (
	"context"
	"sync"
	"sync/atomic"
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

// WithIdleOnTouch registers a callback invoked whenever inference activity updates lastActivity.
func WithIdleOnTouch(fn func(time.Time)) IdleOption {
	return func(w *IdleWatcher) {
		w.onTouch = fn
	}
}

// IdleWatcher tracks in-flight inference requests and triggers onIdle once
// inactivity reaches timeout with zero requests in flight.
type IdleWatcher struct {
	timeout      time.Duration
	pollInterval time.Duration
	now          func() time.Time
	onIdle       func(context.Context)
	onTouch      func(time.Time)
	inFlight     atomic.Int64
	lastActivity atomic.Int64
	touchMu      sync.Mutex
}

// NewIdleWatcher creates an IdleWatcher initialized with the current time.
// A non-positive timeout disables idle triggering.
func NewIdleWatcher(timeout time.Duration, onIdle func(context.Context), opts ...IdleOption) *IdleWatcher {
	w := &IdleWatcher{
		timeout: timeout,
		now:     time.Now,
		onIdle:  onIdle,
	}
	for _, opt := range opts {
		if opt != nil {
			opt(w)
		}
	}
	w.lastActivity.Store(w.now().UTC().UnixNano())
	return w
}

// BeginInference records the start of an inference request.
func (w *IdleWatcher) BeginInference() {
	if w == nil {
		return
	}
	t := w.now().UTC()
	w.inFlight.Add(1)
	w.lastActivity.Store(t.UnixNano())
	w.notifyTouch(t)
}

// EndInference records completion of an inference request, updating
// lastActivity before decrementing the in-flight counter.
func (w *IdleWatcher) EndInference() {
	if w == nil {
		return
	}
	t := w.now().UTC()
	w.lastActivity.Store(t.UnixNano())
	w.inFlight.Add(-1)
	w.notifyTouch(t)
}

func (w *IdleWatcher) notifyTouch(t time.Time) {
	if w.onTouch == nil {
		return
	}
	w.touchMu.Lock()
	w.onTouch(t)
	w.touchMu.Unlock()
}

// InFlight returns the number of currently active inference requests.
func (w *IdleWatcher) InFlight() int64 {
	if w == nil {
		return 0
	}
	return w.inFlight.Load()
}

// LastActivity returns the timestamp of the most recent inference activity.
func (w *IdleWatcher) LastActivity() time.Time {
	if w == nil {
		return time.Time{}
	}
	return time.Unix(0, w.lastActivity.Load()).UTC()
}

// Timeout returns the configured idle timeout duration.
func (w *IdleWatcher) Timeout() time.Duration {
	if w == nil {
		return 0
	}
	return w.timeout
}

// Run blocks until ctx is canceled or idle timeout fires with zero in-flight requests.
func (w *IdleWatcher) Run(ctx context.Context) {
	if w == nil || w.timeout <= 0 {
		<-ctx.Done()
		return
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
			return
		case <-t.C:
			if w.inFlight.Load() > 0 {
				continue
			}
			if w.now().UTC().Sub(w.LastActivity()) >= w.timeout {
				if w.onIdle != nil {
					w.onIdle(ctx)
				}
				return
			}
		}
	}
}
