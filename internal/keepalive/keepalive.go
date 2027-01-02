package keepalive

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const DefaultInterval = 5 * time.Minute

// ErrSessionExpired is the shared dual-sentinel for an expired Kaggle
// session; it aliases jws.ErrSessionExpired so errors.Is matches either
// package's sentinel (no import cycle: jws does not import keepalive).
var ErrSessionExpired = jws.ErrSessionExpired

type Keeper struct {
	s  *secreturl.SecretURL
	c  *http.Client
	iv time.Duration
	cb func(int, error)
	ch chan struct{}
}

func New(s *secreturl.SecretURL, c *http.Client, iv time.Duration, cb func(int, error)) *Keeper {
	if c == nil && s != nil {
		c = s.HTTPClient(nil, 15*time.Second)
	}
	return &Keeper{
		s:  s,
		c:  c,
		iv: cmp.Or(max(0, iv), DefaultInterval),
		cb: cb,
		ch: make(chan struct{}, 1),
	}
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
			st, err := k.ping(ctx)
			if ctx.Err() != nil {
				return
			}
			if k.cb != nil {
				k.cb(st, err)
			}
		}
		t.Reset(k.iv)
	}
}

func (k *Keeper) ping(ctx context.Context) (int, error) {
	if k.s == nil {
		return 0, errors.New("nil SecretURL")
	}
	req, err := k.s.NewRequest(ctx, http.MethodGet, "/api/kernels", "", nil)
	if err != nil {
		return 0, err
	}
	c := k.c
	if c == nil {
		c = k.s.HTTPClient(nil, 15*time.Second)
	}
	resp, re := c.Do(req) //nolint:bodyclose // closed by httpbody.DrainAndClose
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
