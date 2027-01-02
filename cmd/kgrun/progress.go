package main

import (
	"context"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const defaultProgressHeartbeatInterval = 15 * time.Second

func resolveHeartbeatInterval() time.Duration {
	if raw := strings.TrimSpace(os.Getenv("KGRUN_HEARTBEAT_INTERVAL")); raw != "" {
		if d, err := time.ParseDuration(raw); err == nil && d > 0 {
			return d
		}
	}
	return defaultProgressHeartbeatInterval
}

// progressReporter writes scrubbed, timestamped progress updates, streamed
// remote chunks, and periodic heartbeats to stderr without polluting stdout.
type progressReporter struct {
	w                 io.Writer
	sec               *secreturl.SecretURL
	prefix            string
	heartbeatInterval time.Duration

	mu          sync.Mutex
	needNewline bool
}

func newProgressReporter(w io.Writer, sec *secreturl.SecretURL, prefix string) *progressReporter {
	if w == nil {
		w = os.Stderr
	}
	if prefix == "" {
		prefix = "kgrun"
	}
	return &progressReporter{
		w:                 w,
		sec:               sec,
		prefix:            prefix,
		heartbeatInterval: resolveHeartbeatInterval(),
	}
}

func (p *progressReporter) scrub(s string) string {
	if p == nil || p.sec == nil {
		return s
	}
	return p.sec.Scrub(s)
}

func (p *progressReporter) logf(format string, args ...any) {
	if p == nil || p.w == nil {
		return
	}
	msg := p.scrub(fmt.Sprintf(format, args...))
	ts := time.Now().UTC().Format(time.RFC3339)
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.needNewline {
		_, _ = io.WriteString(p.w, "\n")
		p.needNewline = false
	}
	_, _ = fmt.Fprintf(p.w, "%s %s: %s\n", ts, p.prefix, msg)
}

func (p *progressReporter) writeChunk(chunk string) {
	if p == nil || p.w == nil || chunk == "" {
		return
	}
	clean := p.scrub(chunk)
	if clean == "" {
		return
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	_, _ = io.WriteString(p.w, clean)
	p.needNewline = !strings.HasSuffix(clean, "\n")
}

func (p *progressReporter) phaseStart(phase string) time.Time {
	p.logf("phase=%s status=start", phase)
	return time.Now()
}

func (p *progressReporter) phaseDone(phase string, started time.Time, detail string) {
	ms := time.Since(started).Milliseconds()
	if detail != "" {
		p.logf("phase=%s status=done duration_ms=%d %s", phase, ms, detail)
		return
	}
	p.logf("phase=%s status=done duration_ms=%d", phase, ms)
}

func (p *progressReporter) phaseFail(phase string, started time.Time, err error) {
	p.phaseFailDetail(phase, started, "", err)
}

func (p *progressReporter) phaseFailDetail(phase string, started time.Time, detail string, err error) {
	ms := time.Since(started).Milliseconds()
	switch {
	case detail != "" && err != nil:
		p.logf("phase=%s status=failed duration_ms=%d %s err=%s", phase, ms, detail, err.Error())
	case detail != "":
		p.logf("phase=%s status=failed duration_ms=%d %s", phase, ms, detail)
	case err != nil:
		p.logf("phase=%s status=failed duration_ms=%d err=%s", phase, ms, err.Error())
	default:
		p.logf("phase=%s status=failed duration_ms=%d", phase, ms)
	}
}

// startPhaseHeartbeat emits periodic elapsed-time heartbeats while a blocking
// multi-phase operation (such as supervisor.StageAndStart) runs. The returned
// setPhase callback logs phase transitions and updates the active phase label.
func (p *progressReporter) startPhaseHeartbeat(ctx context.Context, initialPhase string) (setPhase func(string), stop func()) {
	started := time.Now()
	var (
		pmu       sync.Mutex
		curPhase  = initialPhase
		curStart  = started
		havePhase = initialPhase != ""
	)
	if havePhase {
		p.logf("phase=%s status=start", curPhase)
	}
	setPhase = func(next string) {
		if next == "" {
			return
		}
		now := time.Now()
		pmu.Lock()
		prev, prevStart, had := curPhase, curStart, havePhase
		curPhase, curStart, havePhase = next, now, true
		pmu.Unlock()
		if had && prev != next {
			p.phaseDone(prev, prevStart, "")
		}
		if !had || prev != next {
			p.logf("phase=%s status=start", next)
		}
	}

	stopCh := make(chan struct{})
	doneCh := make(chan struct{})
	interval := p.heartbeatInterval
	if interval <= 0 {
		interval = defaultProgressHeartbeatInterval
	}
	go func() {
		defer close(doneCh)
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-stopCh:
				return
			case <-ctx.Done():
				return
			case <-t.C:
				pmu.Lock()
				ph := curPhase
				pmu.Unlock()
				if ph == "" {
					ph = "working"
				}
				p.logf("phase=%s status=running elapsed=%s", ph, time.Since(started).Truncate(time.Millisecond))
			}
		}
	}()

	var once sync.Once
	stop = func() {
		once.Do(func() {
			close(stopCh)
			<-doneCh
			pmu.Lock()
			prev, prevStart, had := curPhase, curStart, havePhase
			havePhase = false
			pmu.Unlock()
			if had {
				p.phaseDone(prev, prevStart, "")
			}
		})
	}
	return setPhase, stop
}
