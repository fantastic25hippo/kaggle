package jws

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
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	maxWSFrameBytes   = 4 << 20
	maxAPIBodyBytes   = 1 << 20
	interruptGrace    = 3 * time.Second
	defaultAPITimeout = 30 * time.Second
)

var ErrSessionExpired = errors.New("kaggle session expired")

type Client struct {
	Base       *secreturl.SecretURL
	HTTPClient *http.Client
}

type ExecResult struct {
	Stdout   string `json:"stdout"`
	Stderr   string `json:"stderr"`
	ExitCode int    `json:"exit_code"`
	TimedOut bool   `json:"timed_out"`
	KernelID string `json:"kernel_id"`
}

func New(base *secreturl.SecretURL, hc *http.Client) *Client {
	return &Client{
		Base:       base,
		HTTPClient: hc,
	}
}

func (c *Client) httpClient() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	return c.Base.HTTPClient(nil, defaultAPITimeout)
}

func (c *Client) apiCall(ctx context.Context, method, path, body string) ([]byte, int, error) {
	if c.Base == nil {
		return nil, 0, errors.New("nil SecretURL")
	}
	var bodyReader io.Reader
	if body != "" {
		bodyReader = strings.NewReader(body)
	}
	req, err := c.Base.NewRequest(ctx, method, path, "", bodyReader)
	if err != nil {
		return nil, 0, c.Base.ScrubError(err)
	}
	if body != "" {
		req.Header.Set("Content-Type", "application/json")
	}
	resp, err := c.httpClient().Do(req)
	if err != nil {
		return nil, 0, c.Base.ScrubError(err)
	}
	defer resp.Body.Close()
	data, _ := io.ReadAll(io.LimitReader(resp.Body, maxAPIBodyBytes))
	if secreturl.IsSessionExpired(resp) {
		return data, resp.StatusCode, ErrSessionExpired
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return data, resp.StatusCode, fmt.Errorf("%s %s returned %d", method, path, resp.StatusCode)
	}
	return data, resp.StatusCode, nil
}

// EnsureKernel returns the first active kernel ID, or starts a new python3 kernel.
func (c *Client) EnsureKernel(ctx context.Context) (string, error) {
	body, _, err := c.apiCall(ctx, http.MethodGet, "/api/kernels", "")
	if err != nil {
		return "", err
	}
	var kernels []struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(body, &kernels); err != nil {
		return "", errors.New("invalid /api/kernels JSON")
	}
	for _, k := range kernels {
		if k.ID != "" {
			return k.ID, nil
		}
	}
	createdBody, _, err := c.apiCall(ctx, http.MethodPost, "/api/kernels", `{"name":"python3"}`)
	if err != nil {
		return "", err
	}
	var created struct {
		ID string `json:"id"`
	}
	if err := json.Unmarshal(createdBody, &created); err != nil || created.ID == "" {
		return "", errors.New("missing kernel ID in /api/kernels response")
	}
	return created.ID, nil
}

// InterruptKernel sends POST /api/kernels/{id}/interrupt.
func (c *Client) InterruptKernel(ctx context.Context, kernelID string) error {
	if strings.TrimSpace(kernelID) == "" {
		return errors.New("empty kernel id")
	}
	path := "/api/kernels/" + url.PathEscape(kernelID) + "/interrupt"
	_, _, err := c.apiCall(ctx, http.MethodPost, path, "")
	return err
}

// ExecShell runs a bash script inside the Jupyter kernel via a nonce-delimited
// subprocess wrapper so exit codes propagate reliably and never collide with stdout.
func (c *Client) ExecShell(ctx context.Context, kernelID, script string, timeout time.Duration) (*ExecResult, error) {
	nonce := randHex(8)
	marker := "__KGRUN_EXIT_" + nonce + ":"
	encoded := base64.StdEncoding.EncodeToString([]byte(script))
	py := fmt.Sprintf(
		"import base64, subprocess, sys\n"+
			"r = subprocess.run(['bash', '-c', base64.b64decode('%s').decode('utf-8')])\n"+
			"sys.stdout.write('\\n%s' + str(r.returncode) + '\\n')\n"+
			"sys.stdout.flush()\n",
		encoded, marker,
	)
	res, err := c.ExecPython(ctx, kernelID, py, timeout)
	if res == nil {
		return nil, err
	}
	if code, cleaned, found := extractExitMarker(res.Stdout, marker); found {
		res.Stdout = cleaned
		res.ExitCode = code
	}
	return res, err
}

// ExecPython executes Python code over the Jupyter channels WebSocket,
// demuxing iopub stream/error and shell execute_reply strictly by parent_header.msg_id and channel.
func (c *Client) ExecPython(ctx context.Context, kernelID, code string, timeout time.Duration) (*ExecResult, error) {
	if c.Base == nil {
		return nil, errors.New("nil SecretURL")
	}
	if strings.TrimSpace(kernelID) == "" {
		return nil, errors.New("empty kernel id")
	}
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}

	sid := randHex(8)
	mid := randHex(16)
	wsKey := base64.StdEncoding.EncodeToString(randBytes(16))
	res := &ExecResult{KernelID: kernelID}

	var stdoutBuf, stderrBuf strings.Builder
	subPath := "/api/kernels/" + url.PathEscape(kernelID) + "/channels?session_id=" + sid

	err := c.Base.WithTarget(subPath, func(scheme, host, reqURI string) error {
		conn, err := dialWSConn(ctx, scheme, host, reqURI, wsKey)
		if err != nil {
			return err
		}
		defer conn.Close()
		stopClose := context.AfterFunc(ctx, func() { _ = conn.Close() })
		defer stopClose()

		var writeMu sync.Mutex
		wsWrite := func(op byte, payload []byte) error {
			writeMu.Lock()
			defer writeMu.Unlock()
			return writeMaskedFrame(conn, op, payload)
		}

		reqMsg := map[string]any{
			"header": map[string]any{
				"msg_id":   mid,
				"username": "kgrun",
				"session":  sid,
				"msg_type": "execute_request",
				"version":  "5.3",
			},
			"parent_header": map[string]any{},
			"metadata":      map[string]any{},
			"content": map[string]any{
				"code":             code,
				"silent":           false,
				"store_history":    false,
				"user_expressions": map[string]any{},
				"allow_stdin":      false,
				"stop_on_error":    true,
			},
			"channel": "shell",
		}
		pl, err := json.Marshal(reqMsg)
		if err != nil {
			return err
		}
		if err := wsWrite(0x1, pl); err != nil {
			return err
		}

		br := bufio.NewReader(conn)
		var frag []byte
		for {
			op, fin, data, err := readFrame(br)
			if err != nil {
				var ne net.Error
				if ctx.Err() != nil {
					return ctx.Err()
				}
				if errors.As(err, &ne) && ne.Timeout() {
					return context.DeadlineExceeded
				}
				return err
			}
			switch op {
			case 0x8:
				if errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(ctx.Err(), context.Canceled) {
					return ctx.Err()
				}
				return errors.New("websocket closed before execute_reply")
			case 0x9:
				if err := wsWrite(0xA, data); err != nil {
					return fmt.Errorf("pong write failed: %w", err)
				}
			case 0x0, 0x1, 0x2:
				frag = append(frag, data...)
				if len(frag) > maxWSFrameBytes {
					return errors.New("websocket message too large")
				}
				if !fin {
					continue
				}
				done, replyErr := handleWSMessage(frag, mid, &stdoutBuf, &stderrBuf, res)
				frag = frag[:0]
				if done {
					_ = wsWrite(0x8, nil)
					return replyErr
				}
			}
		}
	})

	res.Stdout = c.Base.Scrub(stdoutBuf.String())
	res.Stderr = c.Base.Scrub(stderrBuf.String())

	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) || ctx.Err() != nil {
		res.TimedOut = true
		if res.ExitCode == 0 {
			res.ExitCode = -1
		}
		intCtx, intCancel := context.WithTimeout(context.WithoutCancel(ctx), interruptGrace)
		defer intCancel()
		_ = c.InterruptKernel(intCtx, kernelID)
		return res, c.Base.ScrubError(cmp.Or(err, ctx.Err()))
	}
	if err != nil {
		return res, c.Base.ScrubError(err)
	}
	return res, nil
}

func handleWSMessage(raw []byte, reqMsgID string, stdoutBuf, stderrBuf *strings.Builder, res *ExecResult) (bool, error) {
	var msg struct {
		Channel string `json:"channel"`
		Header  struct {
			MsgType string `json:"msg_type"`
		} `json:"header"`
		ParentHeader struct {
			MsgID string `json:"msg_id"`
		} `json:"parent_header"`
		Content struct {
			Name      string   `json:"name"`
			Text      string   `json:"text"`
			Status    string   `json:"status"`
			Ename     string   `json:"ename"`
			Evalue    string   `json:"evalue"`
			Traceback []string `json:"traceback"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &msg); err != nil {
		return false, nil
	}
	if msg.ParentHeader.MsgID != reqMsgID {
		return false, nil
	}
	switch msg.Channel {
	case "iopub":
		switch msg.Header.MsgType {
		case "stream":
			if msg.Content.Name == "stderr" {
				stderrBuf.WriteString(msg.Content.Text)
			} else {
				stdoutBuf.WriteString(msg.Content.Text)
			}
		case "error":
			if len(msg.Content.Traceback) > 0 {
				stderrBuf.WriteString(strings.Join(msg.Content.Traceback, "\n"))
				stderrBuf.WriteByte('\n')
			} else if msg.Content.Ename != "" || msg.Content.Evalue != "" {
				fmt.Fprintf(stderrBuf, "%s: %s\n", msg.Content.Ename, msg.Content.Evalue)
			}
			res.ExitCode = 1
		}
	case "shell":
		if msg.Header.MsgType == "execute_reply" {
			if msg.Content.Status != "ok" {
				if res.ExitCode == 0 {
					res.ExitCode = 1
				}
				return true, fmt.Errorf("execute_reply %s: %s: %s", msg.Content.Status, msg.Content.Ename, msg.Content.Evalue)
			}
			return true, nil
		}
	}
	return false, nil
}

func extractExitMarker(stdout, marker string) (int, string, bool) {
	idx := strings.LastIndex(stdout, marker)
	if idx < 0 {
		return 0, stdout, false
	}
	rest := stdout[idx+len(marker):]
	end := strings.IndexByte(rest, '\n')
	codeStr := rest
	tail := ""
	if end >= 0 {
		codeStr = rest[:end]
		tail = rest[end+1:]
	}
	code, err := strconv.Atoi(strings.TrimSpace(codeStr))
	if err != nil {
		return 0, stdout, false
	}
	prefix := stdout[:idx]
	prefix = strings.TrimSuffix(prefix, "\n")
	if tail != "" {
		return code, prefix + tail, true
	}
	return code, prefix, true
}

func dialWSConn(ctx context.Context, scheme, host, reqURI, wsKey string) (net.Conn, error) {
	hn, _, err := net.SplitHostPort(host)
	tlsOn := scheme == "https" || scheme == "wss"
	addr := host
	if err != nil {
		hn = host
		port := "80"
		if tlsOn {
			port = "443"
		}
		addr = net.JoinHostPort(host, port)
	}
	var conn net.Conn
	if tlsOn {
		d := &tls.Dialer{Config: &tls.Config{ServerName: hn}}
		conn, err = d.DialContext(ctx, "tcp", addr)
	} else {
		conn, err = (&net.Dialer{}).DialContext(ctx, "tcp", addr)
	}
	if err != nil {
		return nil, err
	}
	if dl, ok := ctx.Deadline(); ok {
		_ = conn.SetDeadline(dl)
	}
	_, err = fmt.Fprintf(
		conn,
		"GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: %s\r\nOrigin: %s://%s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n",
		reqURI, host, secreturl.UserAgent, scheme, host, wsKey,
	)
	if err != nil {
		_ = conn.Close()
		return nil, err
	}
	br := bufio.NewReader(conn)
	resp, rerr := http.ReadResponse(br, &http.Request{Method: http.MethodGet})
	if rerr != nil || resp == nil {
		_ = conn.Close()
		return nil, cmp.Or(rerr, errors.New("websocket upgrade failed"))
	}
	_ = resp.Body.Close()
	if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden || resp.StatusCode == http.StatusNotFound {
		_ = conn.Close()
		return nil, ErrSessionExpired
	}
	sum := sha1.Sum([]byte(wsKey + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	wantAccept := base64.StdEncoding.EncodeToString(sum[:])
	if resp.StatusCode != http.StatusSwitchingProtocols || !strings.EqualFold(resp.Header.Get("Upgrade"), "websocket") || resp.Header.Get("Sec-WebSocket-Accept") != wantAccept {
		_ = conn.Close()
		return nil, fmt.Errorf("websocket upgrade failed: %d", resp.StatusCode)
	}
	return conn, nil
}

func writeMaskedFrame(w io.Writer, op byte, p []byte) error {
	var h [14]byte
	h[0] = 0x80 | op
	hl := 2
	switch {
	case len(p) < 126:
		h[1] = 0x80 | byte(len(p))
	case len(p) <= 0xffff:
		h[1] = 0x80 | 126
		binary.BigEndian.PutUint16(h[2:4], uint16(len(p)))
		hl = 4
	default:
		h[1] = 0x80 | 127
		binary.BigEndian.PutUint64(h[2:10], uint64(len(p)))
		hl = 10
	}
	mask := h[hl : hl+4]
	_, _ = rand.Read(mask)
	out := make([]byte, hl+4+len(p))
	copy(out, h[:hl+4])
	for i, b := range p {
		out[hl+4+i] = b ^ mask[i%4]
	}
	_, err := w.Write(out)
	return err
}

func readFrame(br *bufio.Reader) (op byte, fin bool, data []byte, err error) {
	var h [14]byte
	if _, err = io.ReadFull(br, h[:2]); err != nil {
		return 0, false, nil, err
	}
	fin = h[0]&0x80 != 0
	op = h[0] & 0x0f
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	switch ln {
	case 126:
		if _, err = io.ReadFull(br, h[2:4]); err != nil {
			return 0, false, nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	case 127:
		if _, err = io.ReadFull(br, h[2:10]); err != nil {
			return 0, false, nil, err
		}
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	if ln > maxWSFrameBytes {
		return 0, false, nil, errors.New("websocket frame too large")
	}
	if masked {
		if _, err = io.ReadFull(br, h[10:14]); err != nil {
			return 0, false, nil, err
		}
	}
	data = make([]byte, ln)
	if _, err = io.ReadFull(br, data); err != nil {
		return 0, false, nil, err
	}
	if masked {
		for i := range data {
			data[i] ^= h[10+i%4]
		}
	}
	return op, fin, data, nil
}

func randBytes(n int) []byte {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return b
}

func randHex(n int) string {
	return fmt.Sprintf("%x", randBytes(n))
}
