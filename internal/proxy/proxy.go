package proxy

import (
	"log/slog"
	"net/http"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	DefaultKeepAliveCommentInterval = 5 * time.Second
	DefaultUpstreamTimeout          = 5 * time.Minute
)

type Config struct {
	Secret                   *secreturl.SecretURL
	Client                   *http.Client
	KeepAliveCommentInterval time.Duration
	UpstreamTimeout          time.Duration
	OnActivity               func()
	Logger                   *slog.Logger
}

type Handler struct{}

func New(cfg Config) (*Handler, error) { return &Handler{}, nil }

func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	http.Error(w, "not implemented", http.StatusNotImplemented)
}
