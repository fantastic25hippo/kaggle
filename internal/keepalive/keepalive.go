package keepalive

import (
	"cmp"
	"context"
	"errors"
	"net/http"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const DefaultInterval = 5 * time.Minute

var ErrSessionExpired = errors.New("kaggle session expired")

type Keeper struct {
	s  *secreturl.SecretURL
	c  *http.Client
	iv time.Duration
	cb func(int, error)
	ch chan struct{}
}

func New(s *secreturl.SecretURL, c *http.Client, iv time.Duration, cb func(int, error)) *Keeper {
	return &Keeper{s, cmp.Or(c, s.HTTPClient(nil, 15*time.Second)), cmp.Or(max(0, iv), DefaultInterval), cb, make(chan struct{}, 1)}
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
			st, req, err := 0, (*http.Request)(nil), error(nil)
			if req, err = k.s.NewRequest(ctx, "GET", "/api/kernels", "", nil); err == nil {
				if resp, re := k.c.Do(req); resp != nil {
					st = resp.StatusCode
					httpbody.DrainAndClose(resp.Body)
					if re != nil {
						err = k.s.ScrubError(re)
					} else if secreturl.IsSessionExpired(resp) {
						err = ErrSessionExpired
					}
				} else {
					err = k.s.ScrubError(re)
				}
			}
			if k.cb != nil {
				k.cb(st, err)
			}
		}
		t.Reset(k.iv)
	}
}
