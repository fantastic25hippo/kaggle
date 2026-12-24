package proxy

import (
	"bytes"
	"cmp"
	"encoding/json"
	"fmt"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"io"
	"log/slog"
	"net/http"
	"strings"
	"time"
)

const DefaultKeepAliveCommentInterval, DefaultUpstreamTimeout = 5 * time.Second, 5 * time.Minute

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

func New(cfg Config) (*Handler, error) {
	if cfg.Secret == nil {
		return nil, fmt.Errorf("nil SecretURL")
	}
	return &Handler{cfg.Secret, cmp.Or(cfg.Client, cfg.Secret.HTTPClient(nil, cmp.Or(max(0, cfg.UpstreamTimeout), DefaultUpstreamTimeout))), cmp.Or(max(0, cfg.KeepAliveCommentInterval), DefaultKeepAliveCommentInterval), cfg.OnActivity, cmp.Or(cfg.Logger, slog.Default())}, nil
}
func writeJSON(w http.ResponseWriter, code int, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_, _ = io.WriteString(w, body)
}
func (h *Handler) doUpstream(r *http.Request, body []byte) (int, string, []byte, bool, error) {
	var resp *http.Response
	req, err := h.s.NewRequest(r.Context(), r.Method, "/proxy/8080"+r.URL.Path, r.URL.RawQuery, bytes.NewReader(body))
	if err == nil {
		req.Header.Set("Content-Type", r.Header.Get("Content-Type"))
		req.Header.Set("Accept", r.Header.Get("Accept"))
		resp, err = h.c.Do(req)
	}
	if err != nil {
		return 0, "", nil, false, h.s.ScrubError(err)
	}
	defer resp.Body.Close()
	b, re := io.ReadAll(resp.Body)
	return resp.StatusCode, resp.Header.Get("Content-Type"), b, secreturl.IsSessionExpired(resp), h.s.ScrubError(re)
}
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	wrote := false
	defer func() {
		if rec := recover(); rec != nil {
			h.log.Error("proxy panic", "err", h.s.Scrub(fmt.Sprint(rec)))
			if !wrote {
				writeJSON(w, 500, `{"error":{"code":"internal_error","message":"internal proxy error"}}`)
			}
		}
	}()
	if h.act != nil {
		h.act()
		defer h.act()
	}
	if strings.Contains(r.URL.Path, "..") || (r.URL.Path != "/health" && !strings.HasPrefix(r.URL.Path, "/v1/")) {
		writeJSON(w, 404, `{"error":{"code":"not_found","message":"route not allowed"}}`)
		return
	}
	body, _ := io.ReadAll(r.Body)
	var p map[string]any
	if r.Method == "POST" && r.URL.Path == "/v1/chat/completions" && json.Unmarshal(body, &p) == nil && p["stream"] == true {
		p["stream"] = false
		delete(p, "stream_options")
		rw, _ := json.Marshal(p)
		h.serveSSE(w, r, rw, &wrote)
		return
	}
	st, ct, b, exp, err := h.doUpstream(r, body)
	if err != nil || exp {
		errStr := ""
		if err != nil {
			errStr = h.s.Scrub(err.Error())
		}
		h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "kaggle_session_expired", "stream", false, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", exp, "err", errStr)
		writeJSON(w, 503, secreturl.SessionExpiredJSON)
	} else {
		if st >= 400 {
			h.log.Warn("upstream_error", "status", st, "stream", false, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false)
		}
		w.Header().Set("Content-Type", ct)
		wrote = true
		w.WriteHeader(st)
		_, _ = io.WriteString(w, h.s.Scrub(string(b)))
	}
}
func (h *Handler) serveSSE(w http.ResponseWriter, r *http.Request, body []byte, wrote *bool) {
	done, tk := make(chan struct{}), time.NewTicker(h.iv)
	st, ct, b, exp, err, msg := 0, "", []byte(nil), false, error(nil), ""
	defer tk.Stop()
	go func() { st, ct, b, exp, err = h.doUpstream(r, body); close(done) }()
	for {
		select {
		case <-done:
			if st != 200 && !exp && err == nil && !*wrote {
				h.log.Warn("upstream_error", "status", st, "code", "", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", exp, "headers_sent", *wrote, "err", "")
				w.Header().Set("Content-Type", ct)
				*wrote = true
				w.WriteHeader(st)
				_, _ = io.WriteString(w, h.s.Scrub(string(b)))
				return
			}
			db, fb, ce := buildChunks(b)
			msg = fmt.Sprintf("data: %s\n\ndata: %s\n\ndata: [DONE]\n\n", h.s.Scrub(string(db)), h.s.Scrub(string(fb)))
			if err != nil || exp || st != 200 || ce != nil {
				errStr := ""
				if err != nil {
					errStr = h.s.Scrub(err.Error())
				} else if ce != nil {
					errStr = h.s.Scrub(ce.Error())
				}
				h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "kaggle_session_expired", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", exp, "headers_sent", *wrote, "err", errStr)
				if !*wrote {
					writeJSON(w, 503, secreturl.SessionExpiredJSON)
					return
				}
				msg = "data: " + secreturl.SessionExpiredJSON + "\n\n"
			}
		case <-tk.C:
			msg = ": keep-alive\n\n"
		case <-r.Context().Done():
			return
		}
		if !*wrote {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(200)
			*wrote = true
		}
		_, _ = io.WriteString(w, msg)
		_ = http.NewResponseController(w).Flush()
		if msg != ": keep-alive\n\n" {
			return
		}
	}
}
func buildChunks(raw []byte) ([]byte, []byte, error) {
	var c map[string]any
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, nil, err
	}
	choices, _ := c["choices"].([]any)
	dcs, fcs := make([]any, 0, len(choices)), make([]any, 0, len(choices))
	for _, rc := range choices {
		ch, _ := rc.(map[string]any)
		msg, _ := ch["message"].(map[string]any)
		d := map[string]any{"role": msg["role"]}
		for _, k := range []string{"reasoning_content", "content"} {
			if msg[k] != nil {
				d[k] = msg[k]
			}
		}
		if tcs, _ := msg["tool_calls"].([]any); len(tcs) > 0 {
			for i, rt := range tcs {
				rt.(map[string]any)["index"] = i
			}
			d["tool_calls"] = tcs
		}
		dcs, fcs = append(dcs, map[string]any{"index": ch["index"], "delta": d, "finish_reason": nil}), append(fcs, map[string]any{"index": ch["index"], "delta": map[string]any{}, "finish_reason": ch["finish_reason"]})
	}
	c["object"], c["choices"] = "chat.completion.chunk", dcs
	usage := c["usage"]
	delete(c, "usage")
	db, e1 := json.Marshal(c)
	c["choices"] = fcs
	if usage != nil {
		c["usage"] = usage
	}
	fb, e2 := json.Marshal(c)
	return db, fb, cmp.Or(e1, e2)
}
