package remoteboot

import (
	"bufio"
	"cmp"
	"context"
	"crypto/rand"
	"crypto/sha1"
	"crypto/tls"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const (
	DefaultBootstrapTimeout = 3 * time.Minute
	DefaultBootstrapCmd     = "!curl -fsSL https://raw.githubusercontent.com/fantastic25hippo/kaggle/main/kaggle/bootstrap.sh | bash"
	maxWSFrameBytes         = 4 << 20
)

type Options struct {
	Client                *http.Client
	Timeout, PollInterval time.Duration
	BootstrapCmd          string
}
type Result struct {
	Bootstrapped bool
	KernelID     string
}

func EnsureHealthy(ctx context.Context, s *secreturl.SecretURL, opts Options) (Result, error) {
	c := cmp.Or(opts.Client, s.HTTPClient(nil, 30*time.Second))
	ctx, cancel := context.WithTimeout(ctx, cmp.Or(opts.Timeout, DefaultBootstrapTimeout))
	defer cancel()
	poll, cmd := cmp.Or(opts.PollInterval, 2*time.Second), cmp.Or(opts.BootstrapCmd, DefaultBootstrapCmd)
	healthy := func() bool { _, err := doAPI(ctx, s, c, http.MethodGet, "/proxy/8080/health", ""); return err == nil }
	if healthy() {
		return Result{}, nil
	}
	kid, err := ensureKernel(ctx, s, c)
	if err == nil {
		err = execKernel(ctx, s, kid, cmd)
	}
	if err != nil {
		return Result{}, s.ScrubError(err)
	}
	for {
		if healthy() {
			return Result{Bootstrapped: true, KernelID: kid}, nil
		}
		t := time.NewTimer(poll)
		select {
		case <-ctx.Done():
			t.Stop()
			return Result{}, s.ScrubError(ctx.Err())
		case <-t.C:
		}
	}
}
func doAPI(ctx context.Context, s *secreturl.SecretURL, c *http.Client, method, path, body string) ([]byte, error) {
	req, err := s.NewRequest(ctx, method, path, "", strings.NewReader(body))
	if err != nil {
		return nil, err
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.Do(req)
	if err != nil {
		return nil, s.ScrubError(err)
	}
	data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	_ = resp.Body.Close()
	if secreturl.IsSessionExpired(resp) {
		return nil, fmt.Errorf("kaggle session expired")
	}
	if resp.StatusCode != 200 && resp.StatusCode != 201 {
		return nil, fmt.Errorf("%s %s returned %d", method, path, resp.StatusCode)
	}
	return data, nil
}
func ensureKernel(ctx context.Context, s *secreturl.SecretURL, c *http.Client) (string, error) {
	body, err := doAPI(ctx, s, c, http.MethodGet, "/api/kernels", "")
	if err != nil {
		return "", err
	}
	var ks []struct{ ID string }
	if json.Unmarshal(body, &ks) != nil {
		return "", fmt.Errorf("invalid /api/kernels JSON")
	}
	for _, k := range ks {
		if k.ID != "" {
			return k.ID, nil
		}
	}
	body, err = doAPI(ctx, s, c, http.MethodPost, "/api/kernels", `{"name":"python3"}`)
	var created struct{ ID string }
	if err != nil || json.Unmarshal(body, &created) != nil || created.ID == "" {
		return "", cmp.Or(err, fmt.Errorf("missing kernel ID"))
	}
	return created.ID, nil
}
func execKernel(ctx context.Context, s *secreturl.SecretURL, kid, cmd string) error {
	rb := func(n int) []byte { b := make([]byte, n); _, _ = rand.Read(b); return b }
	sessID, msgID := fmt.Sprintf("%x", rb(8)), fmt.Sprintf("%x", rb(16))
	return s.WithTarget("/api/kernels/"+url.PathEscape(kid)+"/channels?session_id="+sessID, func(scheme, host, uri string) error {
		hn, _, err := net.SplitHostPort(host)
		addr, tlsOn := host, scheme == "https" || scheme == "wss"
		if err != nil {
			hn, addr = host, net.JoinHostPort(host, map[bool]string{true: "443", false: "80"}[tlsOn])
		}
		var d interface {
			DialContext(context.Context, string, string) (net.Conn, error)
		} = &net.Dialer{}
		if tlsOn {
			d = &tls.Dialer{Config: &tls.Config{ServerName: hn}}
		}
		conn, err := d.DialContext(ctx, "tcp", addr)
		if err != nil {
			return err
		}
		defer conn.Close()
		defer context.AfterFunc(ctx, func() { _ = conn.Close() })()
		if dl, ok := ctx.Deadline(); ok {
			_ = conn.SetDeadline(dl)
		}
		wsKey := base64.StdEncoding.EncodeToString(rb(16))
		if _, err = fmt.Fprintf(conn, "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: %s\r\nOrigin: %s://%s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n", uri, host, secreturl.UserAgent, scheme, host, wsKey); err != nil {
			return err
		}
		br := bufio.NewReader(conn)
		resp, err := http.ReadResponse(br, &http.Request{Method: http.MethodGet})
		if err != nil {
			return err
		}
		_ = resp.Body.Close()
		sum := sha1.Sum([]byte(wsKey + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
		if resp.StatusCode != 101 || !strings.EqualFold(resp.Header.Get("Upgrade"), "websocket") || resp.Header.Get("Sec-WebSocket-Accept") != base64.StdEncoding.EncodeToString(sum[:]) {
			return fmt.Errorf("websocket upgrade failed: %d", resp.StatusCode)
		}
		payload, _ := json.Marshal(map[string]any{"header": map[string]any{"msg_id": msgID, "username": "kgrun", "session": sessID, "msg_type": "execute_request", "version": "5.3"}, "parent_header": map[string]any{}, "metadata": map[string]any{}, "content": map[string]any{"code": cmd, "silent": false, "store_history": false, "user_expressions": map[string]any{}, "allow_stdin": false, "stop_on_error": true}, "channel": "shell"})
		if err = wsWrite(conn, 0x1, payload); err != nil {
			return err
		}
		var frag []byte
		for {
			fin, op, data, err := wsRead(br)
			if err != nil {
				return err
			}
			if op == 0x9 && wsWrite(conn, 0xA, data) != nil {
				return fmt.Errorf("pong write failed")
			} else if op == 0x8 {
				return fmt.Errorf("websocket closed before execute_reply")
			} else if op <= 0x2 {
				if len(frag)+len(data) > maxWSFrameBytes {
					return fmt.Errorf("websocket message too large")
				}
				if frag = append(frag, data...); !fin {
					continue
				}
				var m struct {
					Header struct {
						MsgType string `json:"msg_type"`
					} `json:"header"`
					ParentHeader struct {
						MsgID string `json:"msg_id"`
					} `json:"parent_header"`
					Content struct{ Status, EName, EValue string }
				}
				if json.Unmarshal(frag, &m) == nil && m.Header.MsgType == "execute_reply" && m.ParentHeader.MsgID == msgID {
					_ = wsWrite(conn, 0x8, nil)
					return map[bool]error{false: fmt.Errorf("bootstrap failed: %s %s: %s", m.Content.Status, m.Content.EName, m.Content.EValue)}[m.Content.Status == "ok"]
				}
				frag = frag[:0]
			}
		}
	})
}
func wsWrite(w io.Writer, op byte, p []byte) error {
	var h [14]byte
	var m [4]byte
	_, _ = rand.Read(m[:])
	h[0] = 0x80 | op
	n, hl := len(p), 2
	switch {
	case n < 126:
		h[1] = 0x80 | byte(n)
	case n <= 0xffff:
		h[1], hl = 0x80|126, 4
		binary.BigEndian.PutUint16(h[2:4], uint16(n))
	default:
		h[1], hl = 0x80|127, 10
		binary.BigEndian.PutUint64(h[2:10], uint64(n))
	}
	copy(h[hl:hl+4], m[:])
	out := append(make([]byte, 0, hl+4+n), h[:hl+4]...)
	for i, b := range p {
		out = append(out, b^m[i%4])
	}
	_, err := w.Write(out)
	return err
}
func wsRead(r *bufio.Reader) (bool, byte, []byte, error) {
	var h [2]byte
	var m [4]byte
	if _, err := io.ReadFull(r, h[:]); err != nil {
		return false, 0, nil, err
	}
	fin, op, masked, ln := h[0]&0x80 != 0, h[0]&0x0f, h[1]&0x80 != 0, uint64(h[1]&0x7f)
	if ln == 126 || ln == 127 {
		ext := make([]byte, map[bool]int{true: 2, false: 8}[ln == 126])
		if _, err := io.ReadFull(r, ext); err != nil {
			return false, 0, nil, err
		}
		ln = map[bool]uint64{true: uint64(binary.BigEndian.Uint16(append(ext, 0, 0, 0, 0, 0, 0)[:2])), false: binary.BigEndian.Uint64(append(ext, 0, 0, 0, 0, 0, 0)[:8])}[ln == 126]
	}
	if ln > maxWSFrameBytes || (masked && func() error { _, e := io.ReadFull(r, m[:]); return e }() != nil) {
		return false, 0, nil, fmt.Errorf("invalid websocket frame")
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(r, d); err != nil {
		return false, 0, nil, err
	}
	for i := range d {
		if masked {
			d[i] ^= m[i%4]
		}
	}
	return fin, op, d, nil
}
