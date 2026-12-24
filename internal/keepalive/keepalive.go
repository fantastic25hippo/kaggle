package keepalive

import (
	"context"
	"errors"
	"io"
	"net/http"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const DefaultInterval = 5 * time.Minute

type Keeper struct {
	s  *secreturl.SecretURL
	c  *http.Client
	iv time.Duration
	cb func(int, error)
	ch chan struct{}
}

func New(secret *secreturl.SecretURL, client *http.Client, interval time.Duration, onPing func(int, error)) *Keeper {
	if interval <= 0 {
		interval = DefaultInterval
	}
	if client == nil {
		client = secret.HTTPClient(nil, 15*time.Second)
	}
	return &Keeper{secret, client, interval, onPing, make(chan struct{}, 1)}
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
			if !t.Stop() {
				select {
				case <-t.C:
				default:
				}
			}
			t.Reset(k.iv)
		case <-t.C:
			st, req, err := 0, (*http.Request)(nil), error(nil)
			if req, err = k.s.NewRequest(ctx, http.MethodGet, "/api/kernels", "", nil); err == nil {
				resp, re := k.c.Do(req)
				if err = k.s.ScrubError(re); resp != nil {
					st = resp.StatusCode
					_, _ = io.Copy(io.Discard, resp.Body)
					_ = resp.Body.Close()
					if err == nil && secreturl.IsSessionExpired(resp) {
						err = errors.New("kaggle session expired")
					}
				}
			}
			if k.cb != nil {
				k.cb(st, err)
			}
			t.Reset(k.iv)
		}
	}
}
