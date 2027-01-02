package proxy

import (
	"bufio"
	"bytes"
	"encoding/json"
	"io"
	"mime"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const sseReadBufSize = 32 << 10

var (
	sseReaderPool = sync.Pool{
		New: func() any { return bufio.NewReaderSize(nil, sseReadBufSize) },
	}
	sseKeepAliveFrame   = []byte(": keep-alive\n\n")
	sseKeepAliveComment = []byte(": keep-alive\n")
	sseDataPrefix       = []byte("data: ")
	sseEventSep         = []byte("\n\n")
	sseEventSepData     = []byte("\n\ndata: ")
	sseDoneSuffix       = []byte("\n\ndata: [DONE]\n\n")
)

func isSSEContentType(ct string) bool {
	mediaType, _, err := mime.ParseMediaType(ct)
	return err == nil && mediaType == "text/event-stream"
}

func (h *Handler) serveSSE(w http.ResponseWriter, r *http.Request, body []byte, wrote *bool) {
	start := time.Now()
	rc := http.NewResponseController(w)

	var (
		writeMu        sync.Mutex
		inEvent        bool
		wroteSinceTick atomic.Bool
		stopKA         = make(chan struct{})
		kaDone         = make(chan struct{})
		stopOnce       sync.Once
	)

	writeSSEHeadersLocked := func() {
		if !*wrote {
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.WriteHeader(http.StatusOK)
			*wrote = true
		}
	}

	go func() {
		defer close(kaDone)
		tk := time.NewTicker(h.iv)
		defer tk.Stop()
		for {
			select {
			case <-stopKA:
				return
			case <-r.Context().Done():
				return
			case <-tk.C:
				if wroteSinceTick.Swap(false) {
					continue
				}
				writeMu.Lock()
				select {
				case <-stopKA:
					writeMu.Unlock()
					return
				case <-r.Context().Done():
					writeMu.Unlock()
					return
				default:
				}
				if !wroteSinceTick.Load() {
					writeSSEHeadersLocked()
					if inEvent {
						_, _ = w.Write(sseKeepAliveComment)
					} else {
						_, _ = w.Write(sseKeepAliveFrame)
					}
					_ = rc.Flush()
				}
				writeMu.Unlock()
			}
		}
	}()

	stopKeepAlive := func() {
		stopOnce.Do(func() {
			close(stopKA)
			<-kaDone
		})
	}
	defer stopKeepAlive()

	writeSSEError := func(payload string) {
		writeSSEHeadersLocked()
		if inEvent {
			_, _ = w.Write([]byte("\n"))
			inEvent = false
		}
		_, _ = w.Write(sseDataPrefix)
		_, _ = io.WriteString(w, payload)
		_, _ = w.Write(sseEventSep)
		_ = rc.Flush()
	}

	resp, err := h.openUpstream(r, body)
	if err != nil {
		stopKeepAlive()
		if r.Context().Err() != nil {
			return
		}
		h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "upstream_unavailable", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", 0, "session_expired", false, "headers_sent", *wrote, "err", h.s.Scrub(err.Error()))
		if !*wrote {
			writeJSON(w, http.StatusServiceUnavailable, UpstreamUnavailableJSON)
			return
		}
		writeSSEError(UpstreamUnavailableJSON)
		return
	}
	defer resp.Body.Close()

	st := resp.StatusCode
	ct := resp.Header.Get("Content-Type")

	if secreturl.IsSessionExpired(resp) {
		stopKeepAlive()
		h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "kaggle_session_expired", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", true, "headers_sent", *wrote, "err", "")
		if !*wrote {
			writeJSON(w, http.StatusServiceUnavailable, secreturl.SessionExpiredJSON)
			return
		}
		writeSSEError(secreturl.SessionExpiredJSON)
		return
	}

	if st == http.StatusBadGateway {
		stopKeepAlive()
		h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "upstream_unavailable", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "headers_sent", *wrote, "err", "")
		if !*wrote {
			writeJSON(w, http.StatusServiceUnavailable, UpstreamUnavailableJSON)
			return
		}
		writeSSEError(UpstreamUnavailableJSON)
		return
	}

	if st != http.StatusOK {
		b, re := io.ReadAll(io.LimitReader(resp.Body, MaxBodyBytes+1))
		stopKeepAlive()
		if r.Context().Err() != nil {
			return
		}
		if len(b) > MaxBodyBytes {
			h.log.Warn("upstream_error", "status", http.StatusBadGateway, "code", "upstream_response_too_large", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "headers_sent", *wrote, "err", errUpstreamTooLarge.Error())
			if !*wrote {
				writeJSON(w, http.StatusBadGateway, ResponseTooLargeJSON)
				return
			}
			writeSSEError(ResponseTooLargeJSON)
			return
		}
		if re != nil {
			scrubbedErr := h.s.ScrubError(re)
			h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "upstream_unavailable", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "headers_sent", *wrote, "err", scrubbedErr.Error())
			if !*wrote {
				writeJSON(w, http.StatusServiceUnavailable, UpstreamUnavailableJSON)
				return
			}
			writeSSEError(UpstreamUnavailableJSON)
			return
		}
		scrubbed := h.s.ScrubBytes(b)
		h.log.Warn("upstream_error", "status", st, "code", "upstream_http_error", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "headers_sent", *wrote, "err", "")
		if !*wrote {
			w.Header().Set("Content-Type", ct)
			*wrote = true
			w.WriteHeader(st)
			_, _ = w.Write(scrubbed)
			return
		}
		writeSSEError(formatSSEErrorJSON(st, string(scrubbed)))
		return
	}

	if isSSEContentType(ct) {
		h.streamUpstreamSSE(w, r, rc, resp.Body, st, start, wrote, &writeMu, &inEvent, &wroteSinceTick, writeSSEHeadersLocked, stopKeepAlive, writeSSEError)
		return
	}

	// Fallback: upstream returned non-SSE (e.g. application/json) on a streaming request.
	b, re := io.ReadAll(io.LimitReader(resp.Body, MaxBodyBytes+1))
	stopKeepAlive()
	if r.Context().Err() != nil {
		return
	}
	if len(b) > MaxBodyBytes {
		h.log.Warn("upstream_error", "status", http.StatusBadGateway, "code", "upstream_response_too_large", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "headers_sent", *wrote, "err", errUpstreamTooLarge.Error())
		if !*wrote {
			writeJSON(w, http.StatusBadGateway, ResponseTooLargeJSON)
			return
		}
		writeSSEError(ResponseTooLargeJSON)
		return
	}
	if re != nil {
		scrubbedErr := h.s.ScrubError(re)
		h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "upstream_unavailable", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "headers_sent", *wrote, "err", scrubbedErr.Error())
		if !*wrote {
			writeJSON(w, http.StatusServiceUnavailable, UpstreamUnavailableJSON)
			return
		}
		writeSSEError(UpstreamUnavailableJSON)
		return
	}
	db, fb, ce := buildChunks(b)
	if ce != nil {
		h.log.Warn("upstream_error", "status", http.StatusBadGateway, "code", "invalid_upstream_json", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "headers_sent", *wrote, "err", h.s.Scrub(ce.Error()))
		if !*wrote {
			writeJSON(w, http.StatusBadGateway, `{"error":{"code":"invalid_upstream_json","message":"Invalid JSON response from upstream engine"}}`)
			return
		}
		writeSSEError(`{"error":{"code":"invalid_upstream_json","message":"Invalid JSON response from upstream engine"}}`)
		return
	}
	h.logTimings(r.URL.Path, st, len(b), time.Since(start), true)
	writeSSEHeadersLocked()
	_, _ = w.Write(sseDataPrefix)
	_, _ = w.Write(h.s.ScrubBytes(db))
	_, _ = w.Write(sseEventSepData)
	_, _ = w.Write(h.s.ScrubBytes(fb))
	_, _ = w.Write(sseDoneSuffix)
	_ = rc.Flush()
}

// streamUpstreamSSE forwards an upstream text/event-stream response line by
// line, scrubbing each complete newline-bounded line with ScrubBytes so no
// secret pattern can straddle a read boundary and leak.
func (h *Handler) streamUpstreamSSE(
	w http.ResponseWriter,
	r *http.Request,
	rc *http.ResponseController,
	body io.Reader,
	st int,
	start time.Time,
	wrote *bool,
	writeMu *sync.Mutex,
	inEvent *bool,
	wroteSinceTick *atomic.Bool,
	writeSSEHeadersLocked func(),
	stopKeepAlive func(),
	writeSSEError func(string),
) {
	br := sseReaderPool.Get().(*bufio.Reader)
	br.Reset(body)
	defer func() {
		br.Reset(nil)
		sseReaderPool.Put(br)
	}()

	var (
		totalBytes int
		lineBuf    []byte
	)

	for {
		frag, err := br.ReadSlice('\n')
		if len(frag) > 0 {
			if totalBytes+len(frag) > MaxBodyBytes {
				stopKeepAlive()
				h.log.Warn("upstream_error", "status", http.StatusBadGateway, "code", "upstream_response_too_large", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "headers_sent", *wrote, "err", errUpstreamTooLarge.Error())
				if !*wrote {
					writeJSON(w, http.StatusBadGateway, ResponseTooLargeJSON)
					return
				}
				writeSSEError(ResponseTooLargeJSON)
				return
			}
			totalBytes += len(frag)
		}

		if err == bufio.ErrBufferFull {
			// Accumulate fragments of a line longer than sseReadBufSize so
			// secret scrubbing always runs on a complete newline-bounded line.
			lineBuf = append(lineBuf, frag...)
			continue
		}

		var line []byte
		if len(lineBuf) > 0 {
			lineBuf = append(lineBuf, frag...)
			line = lineBuf
		} else {
			line = frag
		}

		if len(line) > 0 {
			scrubbed := h.s.ScrubBytes(line)
			isBlank := (len(line) == 1 && line[0] == '\n') || (len(line) == 2 && line[0] == '\r' && line[1] == '\n')
			shouldFlush := isBlank || br.Buffered() == 0

			writeMu.Lock()
			writeSSEHeadersLocked()
			_, _ = w.Write(scrubbed)
			*inEvent = !isBlank
			wroteSinceTick.Store(true)
			if shouldFlush {
				_ = rc.Flush()
			}
			writeMu.Unlock()
		}

		if len(lineBuf) > 0 {
			lineBuf = lineBuf[:0]
		}

		if err == io.EOF {
			stopKeepAlive()
			h.logTimings(r.URL.Path, st, totalBytes, time.Since(start), true)
			if !*wrote {
				writeSSEHeadersLocked()
			}
			_ = rc.Flush()
			return
		}
		if err != nil {
			stopKeepAlive()
			if r.Context().Err() != nil {
				return
			}
			scrubbedErr := h.s.ScrubError(err)
			h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "upstream_unavailable", "stream", true, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "headers_sent", *wrote, "err", scrubbedErr.Error())
			if !*wrote {
				writeJSON(w, http.StatusServiceUnavailable, UpstreamUnavailableJSON)
				return
			}
			writeSSEError(UpstreamUnavailableJSON)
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
