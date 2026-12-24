package keepalive

import (
	"context"
	"net/http"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const DefaultInterval = 5 * time.Minute

type Keeper struct{}

func New(secret *secreturl.SecretURL, client *http.Client, interval time.Duration, onPing func(status int, err error)) *Keeper {
	return &Keeper{}
}

func (k *Keeper) Touch() {}

func (k *Keeper) Run(ctx context.Context) { <-ctx.Done() }
