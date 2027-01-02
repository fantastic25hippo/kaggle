package keepalive

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	DefaultInterval     = 5 * time.Minute
	DefaultProbeTimeout = 15 * time.Second
)

// Mode controls how Keeper probes the remote Kaggle session.
type Mode string

const (
	ModeWS   Mode = "ws"
	ModeREST Mode = "rest"
)

// ParseMode validates and normalizes a keepalive probe mode ("ws" or "rest").
func ParseMode(raw string) (Mode, error) {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case string(ModeWS):
		return ModeWS, nil
	case string(ModeREST):
		return ModeREST, nil
	default:
		return "", fmt.Errorf("invalid keepalive mode %q (want %q or %q)", raw, ModeWS, ModeREST)
	}
}

// ProbeResult describes the outcome of a single keepalive probe.
type ProbeResult struct {
	Mode      Mode
	Status    int
	Err       error
	Timestamp time.Time
}

// Option customizes a Keeper.
type Option func(*Keeper)

// WithMode configures the keepalive probe mode (defaults to ModeWS).
func WithMode(m Mode) Option {
	return func(k *Keeper) {
		if m == ModeWS || m == ModeREST {
			k.mode = m
		}
	}
}

// WithOnProbe registers a callback invoked with structured probe results.
func WithOnProbe(fn func(ProbeResult)) Option {
	return func(k *Keeper) {
		k.onProbe = fn
	}
}

// WithProbeTimeout overrides the WebSocket heartbeat timeout (capped at DefaultProbeTimeout).
func WithProbeTimeout(d time.Duration) Option {
	return func(k *Keeper) {
		if d > 0 {
			k.probeTimeout = min(d, DefaultProbeTimeout)
		}
	}
}

// ErrSessionExpired is the shared dual-sentinel for an expired Kaggle
// session; it aliases jws.ErrSessionExpired so errors.Is matches either
// package's sentinel (no import cycle: jws does not import keepalive).
var ErrSessionExpired = jws.ErrSessionExpired

type Keeper struct {
	s            *secreturl.SecretURL
	c            *http.Client
	iv           time.Duration
	mode         Mode
	probeTimeout time.Duration
	cb           func(int, error)
	onProbe      func(ProbeResult)
	ch           chan struct{}
}

func New(s *secreturl.SecretURL, c *http.Client, iv time.Duration, cb func(int, error), opts ...Option) *Keeper {
	if c == nil && s != nil {
		c = s.HTTPClient(nil, DefaultProbeTimeout)
	}
	k := &Keeper{
		s:            s,
		c:            c,
		iv:           cmp.Or(max(0, iv), DefaultInterval),
		mode:         ModeWS,
		probeTimeout: DefaultProbeTimeout,
		cb:           cb,
		ch:           make(chan struct{}, 1),
	}
	for _, opt := range opts {
		if opt != nil {
			opt(k)
		}
	}
	return k
}
func (k *Keeper) Touch() {
	select {
	case k.ch <- struct{}{}:
	default:
	}
}
func (k *Keeper) Run(ctx context.Context) {
	t := time.NewTimer(k.iv)
	defer t.Stop()
	for {
		select {
		case <-ctx.Done():
			return
		case <-k.ch:
			if !t.Stop() && len(t.C) > 0 {
				<-t.C
			}
		case <-t.C:
			if ctx.Err() != nil {
				return
			}
			res := k.probe(ctx)
			if ctx.Err() != nil {
				return
			}
			if k.onProbe != nil {
				k.onProbe(res)
			}
			if k.cb != nil {
				k.cb(res.Status, res.Err)
			}
		}
		t.Reset(k.iv)
	}
}

func (k *Keeper) probe(ctx context.Context) ProbeResult {
	if k.mode == ModeREST {
		st, err := k.pingREST(ctx)
		return ProbeResult{Mode: ModeREST, Status: st, Err: err, Timestamp: time.Now().UTC()}
	}
	return k.pingWS(ctx)
}

func (k *Keeper) pingWS(ctx context.Context) ProbeResult {
	if k.s == nil {
		return ProbeResult{Mode: ModeWS, Status: 0, Err: errors.New("nil SecretURL"), Timestamp: time.Now().UTC()}
	}
	c := k.c
	if c == nil {
		c = k.s.HTTPClient(nil, DefaultProbeTimeout)
	}
	jc := jws.New(k.s, c)
	kid, status, err := jc.FindKernelStatus(ctx)
	if err != nil {
		if errors.Is(err, ErrSessionExpired) {
			return ProbeResult{Mode: ModeREST, Status: status, Err: ErrSessionExpired, Timestamp: time.Now().UTC()}
		}
		return ProbeResult{Mode: ModeREST, Status: status, Err: k.s.ScrubError(err), Timestamp: time.Now().UTC()}
	}
	if kid == "" {
		// No active kernel: GET /api/kernels already succeeded as REST fallback
		// without spawning a new kernel.
		return ProbeResult{Mode: ModeREST, Status: status, Err: nil, Timestamp: time.Now().UTC()}
	}
	to := k.probeTimeout
	if to <= 0 || to > DefaultProbeTimeout {
		to = DefaultProbeTimeout
	}
	if _, err := jc.ExecPythonNoInterrupt(ctx, kid, "pass", to); err != nil {
		if errors.Is(err, ErrSessionExpired) {
			return ProbeResult{Mode: ModeWS, Status: 0, Err: ErrSessionExpired, Timestamp: time.Now().UTC()}
		}
		return ProbeResult{Mode: ModeWS, Status: 0, Err: k.s.ScrubError(err), Timestamp: time.Now().UTC()}
	}
	return ProbeResult{Mode: ModeWS, Status: http.StatusOK, Err: nil, Timestamp: time.Now().UTC()}
}

func (k *Keeper) pingREST(ctx context.Context) (int, error) {
	if k.s == nil {
		return 0, errors.New("nil SecretURL")
	}
	req, err := k.s.NewRequest(ctx, http.MethodGet, "/api/kernels", "", nil)
	if err != nil {
		return 0, err
	}
	c := k.c
	if c == nil {
		c = k.s.HTTPClient(nil, DefaultProbeTimeout)
	}
	resp, re := c.Do(req)
	if resp == nil {
		return 0, k.s.ScrubError(re)
	}
	st := resp.StatusCode
	httpbody.DrainAndClose(resp.Body)
	if re != nil {
		return st, k.s.ScrubError(re)
	}
	if secreturl.IsSessionExpired(resp) {
		return st, ErrSessionExpired
	}
	if st != http.StatusOK {
		return st, fmt.Errorf("keepalive GET /api/kernels returned %d", st)
	}
	return st, nil
}
