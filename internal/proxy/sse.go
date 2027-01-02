package proxy

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func (h *Handler) serveSSE(w http.ResponseWriter, r *http.Request, body []byte, wrote *bool) {
	done := make(chan struct{})
	tk := time.NewTicker(h.iv)
	defer tk.Stop()

	var (
		st  int
		ct  string
		b   []byte
		exp bool
		dur time.Duration
		err error
		msg string
	)
	go func() {
		st, ct, b, exp, dur, err = h.doUpstream(r, body)
		close(done)
	}()

	for {
		select {
		case <-done:
			if errors.Is(err, errUpstreamTooLarge) {
				h.log.Warn("upstream_error", "status", http.StatusBadGateway, "code", "upstream_response_too_large", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "headers_sent", *wrote, "err", err.Error())
				if !*wrote {
					writeJSON(w, http.StatusBadGateway, ResponseTooLargeJSON)
					return
				}
				msg = "data: " + ResponseTooLargeJSON + "\n\n"
				break
			}
			if exp {
				h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "kaggle_session_expired", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", true, "headers_sent", *wrote, "err", "")
				if !*wrote {
					writeJSON(w, http.StatusServiceUnavailable, secreturl.SessionExpiredJSON)
					return
				}
				msg = "data: " + secreturl.SessionExpiredJSON + "\n\n"
				break
			}
			if err != nil || st == http.StatusBadGateway {
				errStr := ""
				if err != nil {
					errStr = h.s.Scrub(err.Error())
				}
				h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "upstream_unavailable", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "headers_sent", *wrote, "err", errStr)
				if !*wrote {
					writeJSON(w, http.StatusServiceUnavailable, UpstreamUnavailableJSON)
					return
				}
				msg = "data: " + UpstreamUnavailableJSON + "\n\n"
				break
			}
			if st != http.StatusOK {
				scrubbed := h.s.Scrub(string(b))
				h.log.Warn("upstream_error", "status", st, "code", "upstream_http_error", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "headers_sent", *wrote, "err", "")
				if !*wrote {
					w.Header().Set("Content-Type", ct)
					*wrote = true
					w.WriteHeader(st)
					_, _ = io.WriteString(w, scrubbed)
					return
				}
				msg = "data: " + formatSSEErrorJSON(st, scrubbed) + "\n\n"
				break
			}
			var (
				db, fb []byte
				ce     error
			)
			if r.URL.Path == "/v1/completions" {
				db, fb, ce = buildCompletionChunks(b)
			} else {
				db, fb, ce = buildChunks(b)
			}
			if ce != nil {
				h.log.Warn("upstream_error", "status", http.StatusBadGateway, "code", "invalid_upstream_json", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "headers_sent", *wrote, "err", h.s.Scrub(ce.Error()))
				if !*wrote {
					writeJSON(w, http.StatusBadGateway, `{"error":{"code":"invalid_upstream_json","message":"Invalid JSON response from upstream engine"}}`)
					return
				}
				msg = `data: {"error":{"code":"invalid_upstream_json","message":"Invalid JSON response from upstream engine"}}` + "\n\n"
				break
			}
			h.logTimings(r.URL.Path, st, len(b), dur, true)
			msg = fmt.Sprintf("data: %s\n\ndata: %s\n\ndata: [DONE]\n\n", h.s.Scrub(string(db)), h.s.Scrub(string(fb)))
		case <-tk.C:
			msg = ": keep-alive\n\n"
		case <-r.Context().Done():
			return
		}
		if !*wrote {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(http.StatusOK)
			*wrote = true
		}
		_, _ = io.WriteString(w, msg)
		_ = http.NewResponseController(w).Flush()
		if msg != ": keep-alive\n\n" {
			return
		}
	}
}

func formatSSEErrorJSON(status int, scrubbed string) string {
	var obj map[string]any
	if json.Unmarshal([]byte(scrubbed), &obj) == nil && obj["error"] != nil {
		var compact bytes.Buffer
		if json.Compact(&compact, []byte(scrubbed)) == nil {
			return compact.String()
		}
	}
	msg := strings.TrimSpace(scrubbed)
	if msg == "" {
		msg = http.StatusText(status)
	}
	b, _ := json.Marshal(struct {
		Error struct {
			Code    string `json:"code"`
			Status  int    `json:"status"`
			Message string `json:"message"`
		} `json:"error"`
	}{
		Error: struct {
			Code    string `json:"code"`
			Status  int    `json:"status"`
			Message string `json:"message"`
		}{
			Code:    "upstream_http_error",
			Status:  status,
			Message: msg,
		},
	})
	return string(b)
}
