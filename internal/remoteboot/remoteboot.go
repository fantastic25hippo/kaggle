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

// DefaultBootstrapCmd intentionally carries no hardcoded raw GitHub URL;
// v1 uses the //go:embed supervisor in internal/supervisor.
const DefaultBootstrapTimeout, DefaultBootstrapCmd = 3 * time.Minute, "!true"

type Options struct {
	Client                *http.Client
	Timeout, PollInterval time.Duration
	BootstrapCmd          string
	Model, KVType         string
	Ctx                   int
	Reconfigure           bool
}
type Result struct {
	Bootstrapped bool
	KernelID     string
}

func EnsureHealthy(ctx context.Context, s *secreturl.SecretURL, opts Options) (Result, error) {
	if opts.Model != "" && strings.IndexFunc(opts.Model, func(r rune) bool { return !strings.ContainsRune("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-", r) }) >= 0 {
		return Result{}, fmt.Errorf("invalid model id")
	}
	if opts.Ctx < 0 || (opts.Ctx > 0 && opts.Ctx < 512) {
		return Result{}, fmt.Errorf("invalid context size")
	}
	if opts.KVType != "" && opts.KVType != "f16" {
		return Result{}, fmt.Errorf("unsupported kv_type: only f16 is supported on T4 sm_75")
	}
	reconf := opts.Reconfigure || opts.Model != "" || opts.Ctx > 0 || opts.KVType != ""
	c, poll, cmd := cmp.Or(opts.Client, s.HTTPClient(nil, 30*time.Second)), cmp.Or(opts.PollInterval, 2*time.Second), cmp.Or(opts.BootstrapCmd, DefaultBootstrapCmd)
	var envs []string
	for _, kv := range [][2]string{{"KGRUN_MODEL", opts.Model}, {"KGRUN_CTX", map[bool]string{true: fmt.Sprintf("%d", opts.Ctx)}[opts.Ctx > 0]}, {"KGRUN_KV_TYPE", opts.KVType}} {
		if kv[1] != "" { envs = append(envs, kv[0]+"="+kv[1]) }
	}
	if len(envs) > 0 {
		j := strings.Join(envs, " ")
		if strings.HasSuffix(cmd, "| bash") {
			cmd = strings.TrimSuffix(cmd, "| bash") + "| env " + j + " bash"
		} else if strings.HasPrefix(cmd, "!") {
			cmd = "!env " + j + " " + cmd[1:]
		}
	}
	ctx, cancel := context.WithTimeout(ctx, cmp.Or(opts.Timeout, DefaultBootstrapTimeout))
	defer cancel()
	api := func(method, path, body string) ([]byte, error) {
		req, err := s.NewRequest(ctx, method, path, "", strings.NewReader(body))
		var resp *http.Response
		if err == nil {
			if body != "" { req.Header.Set("Content-Type", "application/json") }
			resp, err = c.Do(req)
		}
		if err != nil { return nil, s.ScrubError(err) }
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		_ = resp.Body.Close()
		if secreturl.IsSessionExpired(resp) { return nil, fmt.Errorf("kaggle session expired") }
		return data, map[bool]error{false: fmt.Errorf("%s %s returned %d", method, path, resp.StatusCode)}[resp.StatusCode == 200 || resp.StatusCode == 201]
	}
	if !reconf {
		if _, err := api("GET", "/proxy/8080/health", ""); err == nil {
			return Result{}, nil
		}
	}
	body, err := api("GET", "/api/kernels", "")
	var ks []struct{ ID string }
	var cr struct{ ID string }
	if err != nil || json.Unmarshal(body, &ks) != nil { return Result{}, s.ScrubError(cmp.Or(err, fmt.Errorf("invalid /api/kernels JSON"))) }
	kid := ""
	for _, k := range ks {
		kid = cmp.Or(kid, k.ID)
	}
	if kid == "" {
		if body, err = api("POST", "/api/kernels", `{"name":"python3"}`); err != nil || json.Unmarshal(body, &cr) != nil || cr.ID == "" {
			return Result{}, s.ScrubError(cmp.Or(err, fmt.Errorf("missing kernel ID")))
		}
		kid = cr.ID
	}
	if err = execWS(ctx, s, kid, cmd); err != nil { return Result{}, s.ScrubError(err) }
	for {
		if _, err = api("GET", "/proxy/8080/health", ""); err == nil { return Result{true, kid}, nil }
		select {
		case <-ctx.Done():
			return Result{}, s.ScrubError(ctx.Err())
		case <-time.After(poll):
		}
	}
}
func execWS(ctx context.Context, s *secreturl.SecretURL, kid, cmd string) error {
	rb := func(n int) []byte { b := make([]byte, n); _, _ = rand.Read(b); return b }
	sid, mid, wk := fmt.Sprintf("%x", rb(8)), fmt.Sprintf("%x", rb(16)), base64.StdEncoding.EncodeToString(rb(16))
	return s.WithTarget("/api/kernels/"+url.PathEscape(kid)+"/channels?session_id="+sid, func(scheme, host, uri string) error {
		hn, _, err := net.SplitHostPort(host)
		addr, tlsOn := host, scheme == "https" || scheme == "wss"
		if err != nil {
			hn, addr = host, net.JoinHostPort(host, map[bool]string{true: "443", false: "80"}[tlsOn])
		}
		conn, err := map[bool]func(context.Context, string, string) (net.Conn, error){true: (&tls.Dialer{Config: &tls.Config{ServerName: hn}}).DialContext, false: (&net.Dialer{}).DialContext}[tlsOn](ctx, "tcp", addr)
		if err != nil {
			return err
		}
		defer conn.Close()
		defer context.AfterFunc(ctx, func() { _ = conn.Close() })()
		if dl, ok := ctx.Deadline(); ok { _ = conn.SetDeadline(dl) }
		_, err = fmt.Fprintf(conn, "GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: %s\r\nOrigin: %s://%s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n", uri, host, secreturl.UserAgent, scheme, host, wk)
		br, sum := bufio.NewReader(conn), sha1.Sum([]byte(wk+"258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
		resp, rerr := http.ReadResponse(br, &http.Request{Method: "GET"})
		if err != nil || rerr != nil || resp == nil { return cmp.Or(err, rerr, fmt.Errorf("websocket upgrade failed")) }
		_ = resp.Body.Close()
		if resp.StatusCode != 101 || !strings.EqualFold(resp.Header.Get("Upgrade"), "websocket") || resp.Header.Get("Sec-WebSocket-Accept") != base64.StdEncoding.EncodeToString(sum[:]) {
			return fmt.Errorf("websocket upgrade failed: %d", resp.StatusCode)
		}
		pl, _ := json.Marshal(map[string]any{"header": map[string]any{"msg_id": mid, "username": "kgrun", "session": sid, "msg_type": "execute_request", "version": "5.3"}, "parent_header": map[string]any{}, "metadata": map[string]any{}, "content": map[string]any{"code": cmd, "silent": false, "store_history": false, "user_expressions": map[string]any{}, "allow_stdin": false, "stop_on_error": true}, "channel": "shell"})
		wsWrite := func(op byte, p []byte) error {
			var h [14]byte
			h[0], h[1] = 0x80|op, 0x80|byte(len(p))
			hl := 2
			if len(p) >= 126 && len(p) <= 0xffff {
				h[1], hl = 0x80|126, 4
				binary.BigEndian.PutUint16(h[2:4], uint16(len(p)))
			} else if len(p) > 0xffff {
				h[1], hl = 0x80|127, 10
				binary.BigEndian.PutUint64(h[2:10], uint64(len(p)))
			}
			_, _ = rand.Read(h[hl : hl+4])
			out := append(make([]byte, 0, hl+4+len(p)), h[:hl+4]...)
			for i, b := range p {
				out = append(out, b^h[hl+i%4])
			}
			_, e := conn.Write(out)
			return e
		}
		if err = wsWrite(0x1, pl); err != nil { return err }
		for frag := []byte(nil); ; {
			var h [14]byte
			if _, err = io.ReadFull(br, h[:2]); err != nil { return err }
			fin, op, masked, ln := h[0]&0x80 != 0, h[0]&0x0f, h[1]&0x80 != 0, uint64(h[1]&0x7f)
			if ln == 126 || ln == 127 {
				if _, err = io.ReadFull(br, h[2:2+map[bool]int{true: 2, false: 8}[ln == 126]]); err != nil { return err }
				ln = map[bool]uint64{true: uint64(binary.BigEndian.Uint16(h[2:4])), false: binary.BigEndian.Uint64(h[2:10])}[ln == 126]
			}
			if ln > 4<<20 || (masked && func() error { _, e := io.ReadFull(br, h[10:14]); return e }() != nil) { return fmt.Errorf("invalid websocket frame") }
			d := make([]byte, ln)
			if _, err = io.ReadFull(br, d); err != nil || op == 0x8 { return cmp.Or(err, fmt.Errorf("websocket closed before execute_reply")) }
			if masked { for i := range d { d[i] ^= h[10+i%4] } }
			if op == 0x9 && wsWrite(0xA, d) != nil { return fmt.Errorf("pong write failed") }
			if op <= 0x2 {
				if frag = append(frag, d...); len(frag) > 4<<20 { return fmt.Errorf("websocket message too large") }
				if !fin { continue }
				var m map[string]any
				_ = json.Unmarshal(frag, &m)
				hd, _ := m["header"].(map[string]any)
				ph, _ := m["parent_header"].(map[string]any)
				ct, _ := m["content"].(map[string]any)
				if hd["msg_type"] == "execute_reply" && ph["msg_id"] == mid {
					_ = wsWrite(0x8, nil)
					return map[bool]error{false: fmt.Errorf("bootstrap failed: %v %v: %v", ct["status"], ct["ename"], ct["evalue"])}[ct["status"] == "ok"]
				}
				frag = frag[:0]
			}
		}
	})
}
