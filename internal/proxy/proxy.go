package proxy

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net/http"
	"strings"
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

type Handler struct {
	s   *secreturl.SecretURL
	c   *http.Client
	iv  time.Duration
	act func()
	log *slog.Logger
}

type upRes struct {
	st   int
	ct   string
	body []byte
	exp  bool
	err  error
}

type compJSON struct {
	ID, Model         string
	SystemFingerprint string `json:"system_fingerprint"`
	Created           any
	Usage             any
	Choices           []struct {
		Index        int
		FinishReason any `json:"finish_reason"`
		Message      struct {
			Role             string
			ReasoningContent *string          `json:"reasoning_content"`
			Content          any              `json:"content"`
			ToolCalls        []map[string]any `json:"tool_calls"`
		}
	}
}

func New(cfg Config) (*Handler, error) {
	if cfg.Secret == nil {
		return nil, errors.New("proxy requires non-nil SecretURL")
	}
	if cfg.KeepAliveCommentInterval <= 0 {
		cfg.KeepAliveCommentInterval = DefaultKeepAliveCommentInterval
	}
	if cfg.UpstreamTimeout <= 0 {
		cfg.UpstreamTimeout = DefaultUpstreamTimeout
	}
	if cfg.Client == nil {
		cfg.Client = cfg.Secret.HTTPClient(nil, cfg.UpstreamTimeout)
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.Default()
	}
	return &Handler{cfg.Secret, cfg.Client, cfg.KeepAliveCommentInterval, cfg.OnActivity, cfg.Logger}, nil
}

func writeJSON(w http.ResponseWriter, code int, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_, _ = io.WriteString(w, body)
}

func writeSSE(w http.ResponseWriter, fl http.Flusher, payload string) {
	_, _ = io.WriteString(w, payload)
	if fl != nil {
		fl.Flush()
	}
}

func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	wrote := false
	defer func() {
		if rec := recover(); rec != nil {
			h.log.Error("proxy panic", "err", h.s.Scrub(fmt.Sprint(rec)))
			if !wrote {
				writeJSON(w, http.StatusInternalServerError, `{"error":{"code":"internal_error","message":"internal proxy error"}}`)
			}
		}
	}()
	if h.act != nil {
		h.act()
		defer h.act()
	}
	if strings.Contains(r.URL.Path, "..") || (r.URL.Path != "/health" && !strings.HasPrefix(r.URL.Path, "/v1/")) {
		writeJSON(w, http.StatusNotFound, `{"error":{"code":"not_found","message":"route not allowed"}}`)
		return
	}
	body, _ := io.ReadAll(r.Body)
	if r.Method == http.MethodPost && r.URL.Path == "/v1/chat/completions" {
		var p map[string]any
		if json.Unmarshal(body, &p) == nil && p["stream"] == true {
			p["stream"] = false
			delete(p, "stream_options")
			rw, _ := json.Marshal(p)
			h.serveSSE(w, r, rw, &wrote)
			return
		}
	}
	res := h.doUpstream(r.Context(), r.Method, "/proxy/8080"+r.URL.Path, r.URL.RawQuery, body, r.Header)
	if res.err != nil || res.exp {
		writeJSON(w, http.StatusServiceUnavailable, secreturl.SessionExpiredJSON)
		return
	}
	h.writeRes(w, res, &wrote)
}

func (h *Handler) writeRes(w http.ResponseWriter, res upRes, wrote *bool) {
	if res.ct != "" {
		w.Header().Set("Content-Type", res.ct)
	}
	*wrote = true
	w.WriteHeader(res.st)
	_, _ = io.WriteString(w, h.s.Scrub(string(res.body)))
}

func (h *Handler) doUpstream(ctx context.Context, method, relPath, rawQuery string, body []byte, srcHdr http.Header) upRes {
	req, err := h.s.NewRequest(ctx, method, relPath, rawQuery, bytes.NewReader(body))
	if err != nil {
		return upRes{err: err}
	}
	for _, k := range []string{"Content-Type", "Accept"} {
		if v := srcHdr.Get(k); v != "" {
			req.Header.Set(k, v)
		}
	}
	resp, err := h.c.Do(req)
	if err != nil {
		return upRes{err: h.s.ScrubError(err)}
	}
	defer resp.Body.Close()
	b, re := io.ReadAll(resp.Body)
	return upRes{resp.StatusCode, resp.Header.Get("Content-Type"), b, secreturl.IsSessionExpired(resp), h.s.ScrubError(re)}
}

func (h *Handler) serveSSE(w http.ResponseWriter, r *http.Request, body []byte, wrote *bool) {
	ch := make(chan upRes, 1)
	go func() {
		ch <- h.doUpstream(r.Context(), r.Method, "/proxy/8080"+r.URL.Path, r.URL.RawQuery, body, r.Header)
	}()
	fl, _ := w.(http.Flusher)
	start := func() {
		if !*wrote {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(http.StatusOK)
			*wrote = true
		}
	}
	fail := func() {
		if !*wrote {
			writeJSON(w, http.StatusServiceUnavailable, secreturl.SessionExpiredJSON)
			return
		}
		writeSSE(w, fl, "data: "+secreturl.SessionExpiredJSON+"\n\n")
	}
	tk := time.NewTicker(h.iv)
	defer tk.Stop()
	for {
		select {
		case res := <-ch:
			if res.err != nil || res.exp {
				fail()
				return
			}
			if res.st != http.StatusOK && !*wrote {
				h.writeRes(w, res, wrote)
				return
			}
			db, fb, err := buildChunks(res.body)
			if res.st != http.StatusOK || err != nil {
				fail()
				return
			}
			start()
			writeSSE(w, fl, fmt.Sprintf("data: %s\n\ndata: %s\n\ndata: [DONE]\n\n", h.s.Scrub(string(db)), h.s.Scrub(string(fb))))
			return
		case <-tk.C:
			start()
			writeSSE(w, fl, ": keep-alive\n\n")
		case <-r.Context().Done():
			return
		}
	}
}

func buildChunks(raw []byte) ([]byte, []byte, error) {
	var c compJSON
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, nil, err
	}
	dcs, fcs := make([]any, 0, len(c.Choices)), make([]any, 0, len(c.Choices))
	for _, ch := range c.Choices {
		d := map[string]any{"role": ch.Message.Role}
		if ch.Message.ReasoningContent != nil {
			d["reasoning_content"] = *ch.Message.ReasoningContent
		}
		if ch.Message.Content != nil {
			d["content"] = ch.Message.Content
		}
		if len(ch.Message.ToolCalls) > 0 {
			for i := range ch.Message.ToolCalls {
				ch.Message.ToolCalls[i]["index"] = i
			}
			d["tool_calls"] = ch.Message.ToolCalls
		}
		dcs = append(dcs, map[string]any{"index": ch.Index, "delta": d, "finish_reason": nil})
		fcs = append(fcs, map[string]any{"index": ch.Index, "delta": map[string]any{}, "finish_reason": ch.FinishReason})
	}
	dc := map[string]any{"object": "chat.completion.chunk", "id": c.ID, "created": c.Created, "model": c.Model, "system_fingerprint": c.SystemFingerprint, "choices": dcs}
	fc := map[string]any{"object": "chat.completion.chunk", "id": c.ID, "created": c.Created, "model": c.Model, "system_fingerprint": c.SystemFingerprint, "choices": fcs}
	if c.Usage != nil {
		fc["usage"] = c.Usage
	}
	db, e1 := json.Marshal(dc)
	fb, e2 := json.Marshal(fc)
	return db, fb, errors.Join(e1, e2)
}
