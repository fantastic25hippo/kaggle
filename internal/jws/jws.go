package jws

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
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
	return &Client{Base: base, HTTPClient: hc}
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

// PutContents uploads content as a Jupyter contents file named name in
// the kernel working directory via PUT /api/contents/<name> (base64
// JSON). Live-verified on T4x2 (PR-3 gate): HTTP 201 in ~2s for a
// ~2 MiB gzip, versus ~90 sequential JWS chunk round-trips at 32 KiB.
func (c *Client) PutContents(ctx context.Context, name string, content []byte) error {
	body := `{"type":"file","format":"base64","content":"` + base64.StdEncoding.EncodeToString(content) + `"}`
	_, _, err := c.apiCall(ctx, http.MethodPut, "/api/contents/"+name, body)
	return err
}

type Kernel struct {
	ID             string `json:"id"`
	Name           string `json:"name,omitempty"`
	ExecutionState string `json:"execution_state,omitempty"`
}

// ListKernels returns active Jupyter kernels via GET /api/kernels without spawning one.
func (c *Client) ListKernels(ctx context.Context) ([]Kernel, error) {
	body, _, err := c.apiCall(ctx, http.MethodGet, "/api/kernels", "")
	if err != nil {
		return nil, err
	}
	var raw []Kernel
	if err := json.Unmarshal(body, &raw); err != nil {
		return nil, errors.New("invalid /api/kernels JSON")
	}
	kernels := make([]Kernel, 0, len(raw))
	for _, k := range raw {
		if strings.TrimSpace(k.ID) != "" {
			kernels = append(kernels, k)
		}
	}
	return kernels, nil
}

// FindKernel returns the first active kernel ID without creating a new kernel.
// When no kernel is running, it returns ("", nil).
func (c *Client) FindKernel(ctx context.Context) (string, error) {
	kernels, err := c.ListKernels(ctx)
	if err != nil || len(kernels) == 0 {
		return "", err
	}
	return kernels[0].ID, nil
}

// FindKernelStatus returns the first active kernel ID along with the HTTP
// status code from GET /api/kernels without creating a new kernel.
// When no kernel is running (including an empty 200 OK body), it returns ("", status, nil).
func (c *Client) FindKernelStatus(ctx context.Context) (string, int, error) {
	body, status, err := c.apiCall(ctx, http.MethodGet, "/api/kernels", "")
	if err != nil {
		return "", status, err
	}
	if len(bytes.TrimSpace(body)) == 0 {
		return "", status, nil
	}
	var raw []Kernel
	if err := json.Unmarshal(body, &raw); err != nil {
		return "", status, errors.New("invalid /api/kernels JSON")
	}
	for _, k := range raw {
		if id := strings.TrimSpace(k.ID); id != "" {
			return id, status, nil
		}
	}
	return "", status, nil
}

// EnsureKernel returns the first active kernel ID, or starts a new python3 kernel.
func (c *Client) EnsureKernel(ctx context.Context) (string, error) {
	kid, err := c.FindKernel(ctx)
	if err != nil || kid != "" {
		return kid, err
	}
	createdBody, _, err := c.apiCall(ctx, http.MethodPost, "/api/kernels", `{"name":"python3"}`)
	if err != nil {
		return "", err
	}
	var created Kernel
	if err := json.Unmarshal(createdBody, &created); err != nil || created.ID == "" {
		return "", errors.New("missing kernel ID in /api/kernels response")
	}
	return created.ID, nil
}

// DeleteKernel sends DELETE /api/kernels/{id}.
func (c *Client) DeleteKernel(ctx context.Context, kernelID string) error {
	if strings.TrimSpace(kernelID) == "" {
		return errors.New("empty kernel id")
	}
	path := "/api/kernels/" + url.PathEscape(kernelID)
	_, _, err := c.apiCall(ctx, http.MethodDelete, path, "")
	return err
}

// ShutdownServer sends POST /api/shutdown to terminate the Jupyter server.
func (c *Client) ShutdownServer(ctx context.Context) error {
	_, _, err := c.apiCall(ctx, http.MethodPost, "/api/shutdown", "")
	return err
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
	return c.execPython(ctx, kernelID, code, timeout, true)
}

// ExecPythonNoInterrupt executes Python code over the Jupyter channels WebSocket
// without sending POST /api/kernels/{id}/interrupt on timeout or cancellation.
// Intended for non-disruptive probes such as keepalive heartbeats.
func (c *Client) ExecPythonNoInterrupt(ctx context.Context, kernelID, code string, timeout time.Duration) (*ExecResult, error) {
	return c.execPython(ctx, kernelID, code, timeout, false)
}

func (c *Client) execPython(ctx context.Context, kernelID, code string, timeout time.Duration, interruptOnTimeout bool) (*ExecResult, error) {
	if c.Base == nil {
		return nil, errors.New("nil SecretURL")
	}
	if strings.TrimSpace(kernelID) == "" {
		return nil, errors.New("empty kernel id")
	}
	if err := ctx.Err(); err != nil {
		return nil, c.Base.ScrubError(err)
	}
	callerCtx := ctx
	if timeout <= 0 {
		if _, ok := ctx.Deadline(); !ok {
			timeout = defaultAPITimeout
		}
	}
	if timeout > 0 {
		var cancel context.CancelFunc
		ctx, cancel = context.WithTimeout(ctx, timeout)
		defer cancel()
	}

	sid, mid := randHex(8), randHex(16)
	wsKey := base64.StdEncoding.EncodeToString(randBytes(16))
	res := &ExecResult{KernelID: kernelID}
	var st wsExecState
	var stdoutBuf, stderrBuf strings.Builder
	subPath := "/api/kernels/" + url.PathEscape(kernelID) + "/channels?session_id=" + sid

	var sessionExpired bool
	err := c.Base.WithTarget(subPath, func(scheme, host, reqURI string) error {
		conn, br, err := dialWSConn(ctx, scheme, host, reqURI, wsKey)
		if err != nil {
			if errors.Is(err, ErrSessionExpired) {
				sessionExpired = true
			}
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
			"header":        map[string]any{"msg_id": mid, "username": "kgrun", "session": sid, "msg_type": "execute_request", "version": "5.3"},
			"parent_header": map[string]any{},
			"metadata":      map[string]any{},
			"content": map[string]any{
				"code": code, "silent": false, "store_history": false,
				"user_expressions": map[string]any{}, "allow_stdin": false, "stop_on_error": true,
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
				if st.gotReply && (errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF)) {
					return st.replyErr
				}
				return err
			}
			switch op {
			case 0x8:
				if errors.Is(ctx.Err(), context.DeadlineExceeded) || errors.Is(ctx.Err(), context.Canceled) {
					return ctx.Err()
				}
				if st.gotReply {
					return st.replyErr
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
				done := handleWSMessage(frag, mid, &stdoutBuf, &stderrBuf, res, &st)
				frag = frag[:0]
				if done {
					_ = wsWrite(0x8, nil)
					return st.replyErr
				}
			}
		}
	})

	res.Stdout = c.Base.Scrub(stdoutBuf.String())
	res.Stderr = c.Base.Scrub(stderrBuf.String())

	if sessionExpired {
		return res, ErrSessionExpired
	}

	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) || ctx.Err() != nil {
		res.TimedOut = true
		if res.ExitCode == 0 {
			res.ExitCode = -1
		}
		if interruptOnTimeout {
			intTO := interruptGrace
			if dl, ok := callerCtx.Deadline(); ok {
				intTO = min(intTO, time.Until(dl))
			}
			if intTO > 0 {
				intCtx, intCancel := context.WithTimeout(context.WithoutCancel(ctx), intTO)
				defer intCancel()
				_ = c.InterruptKernel(intCtx, kernelID)
			}
		}
		return res, c.Base.ScrubError(cmp.Or(err, ctx.Err()))
	}
	if err != nil {
		return res, c.Base.ScrubError(err)
	}
	return res, nil
}

type wsExecState struct {
	gotReply bool
	replyErr error
	gotIdle  bool
}

func (s *wsExecState) done() bool {
	return s.gotReply && s.gotIdle
}

// handleWSMessage demuxes one WebSocket message addressed to reqMsgID and
// reports whether both execute_reply and matching iopub status idle arrived.
func handleWSMessage(raw []byte, reqMsgID string, stdoutBuf, stderrBuf *strings.Builder, res *ExecResult, st *wsExecState) bool {
	var msg struct {
		Channel string `json:"channel"`
		Header  struct {
			MsgType string `json:"msg_type"`
		} `json:"header"`
		ParentHeader struct {
			MsgID string `json:"msg_id"`
		} `json:"parent_header"`
		Content struct {
			Name           string   `json:"name"`
			Text           string   `json:"text"`
			Status         string   `json:"status"`
			ExecutionState string   `json:"execution_state"`
			Ename          string   `json:"ename"`
			Evalue         string   `json:"evalue"`
			Traceback      []string `json:"traceback"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &msg); err != nil || msg.ParentHeader.MsgID != reqMsgID {
		return st.done()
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
		case "status":
			if msg.Content.ExecutionState == "idle" {
				st.gotIdle = true
			}
		}
	case "shell":
		if msg.Header.MsgType == "execute_reply" {
			if msg.Content.Status != "ok" {
				if res.ExitCode == 0 {
					res.ExitCode = 1
				}
				if st.replyErr == nil {
					st.replyErr = fmt.Errorf("execute_reply %s: %s: %s", msg.Content.Status, msg.Content.Ename, msg.Content.Evalue)
				}
			}
			st.gotReply = true
		}
	}
	return st.done()
}

func extractExitMarker(stdout, marker string) (int, string, bool) {
	idx := strings.LastIndex(stdout, marker)
	if idx < 0 {
		return 0, stdout, false
	}
	rest := stdout[idx+len(marker):]
	end := strings.IndexByte(rest, '\n')
	codeStr, tail := rest, ""
	if end >= 0 {
		codeStr, tail = rest[:end], rest[end+1:]
	}
	code, err := strconv.Atoi(strings.TrimSpace(codeStr))
	if err != nil {
		return 0, stdout, false
	}
	prefix := strings.TrimSuffix(stdout[:idx], "\n")
	if tail != "" {
		return code, prefix + tail, true
	}
	return code, prefix, true
}
