package proxy

import (
	"bytes"
	"cmp"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"mime"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	DefaultKeepAliveCommentInterval = 5 * time.Second
	DefaultUpstreamTimeout          = 5 * time.Minute
	MaxBodyBytes                    = 16 << 20

	UpstreamUnavailableJSON  = `{"error":{"code":"upstream_unavailable","message":"Upstream engine unavailable. Run 'kgrun status' to inspect or restart with 'kgrun up'."}}`
	RequestTooLargeJSON      = `{"error":{"code":"request_too_large","message":"Request body exceeds 16 MiB limit"}}`
	ResponseTooLargeJSON     = `{"error":{"code":"upstream_response_too_large","message":"Upstream response body exceeds 16 MiB limit"}}`
	ForbiddenHostJSON        = `{"error":{"code":"forbidden_host","message":"Host header must be a loopback address"}}`
	ForbiddenOriginJSON      = `{"error":{"code":"forbidden_origin","message":"Cross-origin browser requests are not allowed"}}`
	UnsupportedMediaTypeJSON = `{"error":{"code":"unsupported_media_type","message":"Content-Type must be application/json"}}`
	UnauthorizedJSON         = `{"error":{"code":"unauthorized","message":"Missing or invalid bearer token"}}`
)

var errUpstreamTooLarge = errors.New("upstream response exceeds 16 MiB limit")

type Config struct {
	Secret                   *secreturl.SecretURL
	Client                   *http.Client
	KeepAliveCommentInterval time.Duration
	UpstreamTimeout          time.Duration
	OnActivity               func()
	OnInferenceStart         func()
	OnInferenceEnd           func()
	Logger                   *slog.Logger
	ServedModelID            string
	ModelAliasMap            map[string]string
	BearerToken              string
}

type Handler struct {
	s             *secreturl.SecretURL
	c             *http.Client
	iv            time.Duration
	act           func()
	onInfStart    func()
	onInfEnd      func()
	log           *slog.Logger
	servedModelID string
	aliasMap      map[string]string
	bearerToken   string
}

func New(cfg Config) (*Handler, error) {
	if cfg.Secret == nil {
		return nil, fmt.Errorf("nil SecretURL")
	}
	client := cmp.Or(cfg.Client, cfg.Secret.HTTPClient(nil, cmp.Or(max(0, cfg.UpstreamTimeout), DefaultUpstreamTimeout)))
	iv := cmp.Or(max(0, cfg.KeepAliveCommentInterval), DefaultKeepAliveCommentInterval)
	return &Handler{
		s:             cfg.Secret,
		c:             client,
		iv:            iv,
		act:           cfg.OnActivity,
		onInfStart:    cfg.OnInferenceStart,
		onInfEnd:      cfg.OnInferenceEnd,
		log:           cmp.Or(cfg.Logger, slog.Default()),
		servedModelID: cfg.ServedModelID,
		aliasMap:      cfg.ModelAliasMap,
		bearerToken:   cfg.BearerToken,
	}, nil
}

func isAllowedOrigin(origins []string) bool {
	for _, raw := range origins {
		u, err := url.Parse(raw)
		if err != nil || (u.Scheme != "http" && u.Scheme != "https") {
			return false
		}
		if u.User != nil || u.Path != "" || u.RawQuery != "" || u.Fragment != "" {
			return false
		}
		if !secreturl.IsLoopbackHost(u.Host) {
			return false
		}
	}
	return true
}

func isAllowedFetchSite(values []string) bool {
	for _, raw := range values {
		switch strings.ToLower(strings.TrimSpace(raw)) {
		case "same-origin", "none":
		default:
			return false
		}
	}
	return true
}

func requiresJSONContentType(method string) bool {
	switch method {
	case http.MethodPost, http.MethodPut, http.MethodPatch:
		return true
	default:
		return false
	}
}

func hasJSONContentType(ct string) bool {
	mediaType, _, err := mime.ParseMediaType(ct)
	return err == nil && mediaType == "application/json"
}

func isValidBearerAuth(authHeader, expected string) bool {
	scheme, token, ok := strings.Cut(authHeader, " ")
	if !ok || !strings.EqualFold(scheme, "Bearer") {
		return false
	}
	return subtle.ConstantTimeCompare([]byte(token), []byte(expected)) == 1
}

func writeJSON(w http.ResponseWriter, code int, body string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_, _ = io.WriteString(w, body)
}

func (h *Handler) rewriteRequest(method, path string, body []byte) ([]byte, bool) {
	if path != "/v1/chat/completions" && path != "/v1/completions" {
		return body, false
	}
	var p map[string]json.RawMessage
	if json.Unmarshal(body, &p) != nil || p == nil {
		return body, false
	}
	changed := false
	if _, ok := p["cache_prompt"]; !ok {
		p["cache_prompt"], changed = json.RawMessage("true"), true
	}
	var rawModel string
	if raw, ok := p["model"]; ok {
		if err := json.Unmarshal(raw, &rawModel); err != nil {
			rawModel = ""
		}
	}
	target := ""
	if rawModel != "" && len(h.aliasMap) > 0 {
		target = h.aliasMap[rawModel]
	}
	if target == "" {
		target = h.servedModelID
	}
	if target != "" && target != rawModel {
		if encoded, err := json.Marshal(target); err == nil {
			p["model"], changed = encoded, true
		}
	}
	stream := false
	if method == http.MethodPost && path == "/v1/chat/completions" {
		if raw, ok := p["stream"]; ok {
			var isStream bool
			if json.Unmarshal(raw, &isStream) == nil && isStream {
				stream = true
				p["stream"] = json.RawMessage("false")
				delete(p, "stream_options")
				changed = true
			}
		}
	}
	if !changed {
		return body, stream
	}
	out, err := json.Marshal(p)
	if err != nil {
		return body, stream
	}
	return out, stream
}

func (h *Handler) doUpstream(r *http.Request, body []byte) (st int, ct string, data []byte, exp bool, dur time.Duration, err error) {
	start := time.Now()
	req, err := h.s.NewRequest(r.Context(), r.Method, "/proxy/8080"+r.URL.Path, r.URL.RawQuery, bytes.NewReader(body))
	var resp *http.Response
	if err == nil {
		req.Header.Set("Content-Type", r.Header.Get("Content-Type"))
		req.Header.Set("Accept", r.Header.Get("Accept"))
		resp, err = h.c.Do(req)
	}
	if err != nil {
		return 0, "", nil, false, time.Since(start), h.s.ScrubError(err)
	}
	defer resp.Body.Close()
	data, re := io.ReadAll(io.LimitReader(resp.Body, MaxBodyBytes+1))
	dur = time.Since(start)
	if len(data) > MaxBodyBytes {
		return resp.StatusCode, resp.Header.Get("Content-Type"), nil, false, dur, errUpstreamTooLarge
	}
	return resp.StatusCode, resp.Header.Get("Content-Type"), data, secreturl.IsSessionExpired(resp), dur, h.s.ScrubError(re)
}

func (h *Handler) logTimings(path string, status int, bytesLen int, dur time.Duration, stream bool) {
	h.log.Info("upstream_timings",
		"event", "upstream_timings",
		"path", h.s.Scrub(path),
		"status", status,
		"bytes", bytesLen,
		"upstream_ms", dur.Milliseconds(),
		"stream", stream,
	)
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
	if !secreturl.IsLoopbackHost(r.Host) {
		writeJSON(w, http.StatusForbidden, ForbiddenHostJSON)
		return
	}
	if !isAllowedOrigin(r.Header.Values("Origin")) || !isAllowedFetchSite(r.Header.Values("Sec-Fetch-Site")) {
		writeJSON(w, http.StatusForbidden, ForbiddenOriginJSON)
		return
	}
	if !isAllowedProxyPath(r) {
		writeJSON(w, http.StatusNotFound, `{"error":{"code":"not_found","message":"route not allowed"}}`)
		return
	}
	if h.bearerToken != "" && strings.HasPrefix(r.URL.Path, "/v1/") {
		if !isValidBearerAuth(r.Header.Get("Authorization"), h.bearerToken) {
			w.Header().Set("WWW-Authenticate", `Bearer realm="kgrun"`)
			writeJSON(w, http.StatusUnauthorized, UnauthorizedJSON)
			return
		}
	}
	if strings.HasPrefix(r.URL.Path, "/v1/") && requiresJSONContentType(r.Method) && !hasJSONContentType(r.Header.Get("Content-Type")) {
		writeJSON(w, http.StatusUnsupportedMediaType, UnsupportedMediaTypeJSON)
		return
	}
	if h.act != nil {
		h.act()
		defer h.act()
	}
	if strings.HasPrefix(r.URL.Path, "/v1/") {
		if h.onInfStart != nil {
			h.onInfStart()
		}
		if h.onInfEnd != nil {
			defer h.onInfEnd()
		}
	}

	r.Body = http.MaxBytesReader(w, r.Body, MaxBodyBytes)
	body, err := io.ReadAll(r.Body)
	if err != nil {
		var maxErr *http.MaxBytesError
		if errors.As(err, &maxErr) {
			writeJSON(w, http.StatusRequestEntityTooLarge, RequestTooLargeJSON)
			return
		}
		writeJSON(w, http.StatusBadRequest, `{"error":{"code":"bad_request","message":"failed to read request body"}}`)
		return
	}
	body, stream := h.rewriteRequest(r.Method, r.URL.Path, body)
	if stream {
		h.serveSSE(w, r, body, &wrote)
		return
	}

	st, ct, b, exp, dur, err := h.doUpstream(r, body)
	if errors.Is(err, errUpstreamTooLarge) {
		h.log.Warn("upstream_error", "status", http.StatusBadGateway, "code", "upstream_response_too_large", "stream", false, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "err", err.Error())
		writeJSON(w, http.StatusBadGateway, ResponseTooLargeJSON)
		return
	}
	if exp {
		h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "kaggle_session_expired", "stream", false, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", true, "err", "")
		writeJSON(w, http.StatusServiceUnavailable, secreturl.SessionExpiredJSON)
		return
	}
	if err != nil || st == http.StatusBadGateway {
		errStr := ""
		if err != nil {
			errStr = h.s.Scrub(err.Error())
		}
		h.log.Warn("upstream_error", "status", http.StatusServiceUnavailable, "code", "upstream_unavailable", "stream", false, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false, "err", errStr)
		writeJSON(w, http.StatusServiceUnavailable, UpstreamUnavailableJSON)
		return
	}
	if st >= 400 {
		h.log.Warn("upstream_error", "status", st, "stream", false, "path", h.s.Scrub(r.URL.Path), "upstream_status", st, "session_expired", false)
	}
	h.logTimings(r.URL.Path, st, len(b), dur, false)
	w.Header().Set("Content-Type", ct)
	wrote = true
	w.WriteHeader(st)
	_, _ = io.WriteString(w, h.s.Scrub(string(b)))
}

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
			db, fb, ce := buildChunks(b)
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

func buildChunks(raw []byte) ([]byte, []byte, error) {
	var c map[string]any
	if err := json.Unmarshal(raw, &c); err != nil {
		return nil, nil, err
	}
	choices, _ := c["choices"].([]any)
	dcs := make([]any, 0, len(choices))
	fcs := make([]any, 0, len(choices))
	for _, rc := range choices {
		ch, ok := rc.(map[string]any)
		if !ok {
			return nil, nil, errors.New("malformed choice entry")
		}
		msg, _ := ch["message"].(map[string]any)
		d := map[string]any{}
		if msg != nil {
			d["role"] = msg["role"]
			for _, k := range []string{"reasoning_content", "content"} {
				if msg[k] != nil {
					d[k] = msg[k]
				}
			}
			if rawTCs, hasTC := msg["tool_calls"]; hasTC && rawTCs != nil {
				tcs, ok := rawTCs.([]any)
				if !ok {
					return nil, nil, errors.New("malformed tool_calls array")
				}
				if len(tcs) > 0 {
					cleanTCs := make([]any, 0, len(tcs))
					for i, rt := range tcs {
						tcMap, ok := rt.(map[string]any)
						if !ok {
							return nil, nil, errors.New("malformed tool_call entry")
						}
						tcMap["index"] = i
						cleanTCs = append(cleanTCs, tcMap)
					}
					d["tool_calls"] = cleanTCs
				}
			}
		}
		dcs = append(dcs, map[string]any{"index": ch["index"], "delta": d, "finish_reason": nil})
		fcs = append(fcs, map[string]any{"index": ch["index"], "delta": map[string]any{}, "finish_reason": ch["finish_reason"]})
	}
	c["object"] = "chat.completion.chunk"
	c["choices"] = dcs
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
