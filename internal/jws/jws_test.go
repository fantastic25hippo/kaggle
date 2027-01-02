package jws_test

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	testJWE  = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
	testPath = "/k/12345678/" + testJWE + "/proxy"
)

func wsAccept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func readClientFrame(br *bufio.Reader) ([]byte, error) {
	var h [14]byte
	if _, err := io.ReadFull(br, h[:2]); err != nil {
		return nil, err
	}
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	switch ln {
	case 126:
		if _, err := io.ReadFull(br, h[2:4]); err != nil {
			return nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	case 127:
		if _, err := io.ReadFull(br, h[2:10]); err != nil {
			return nil, err
		}
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	if masked {
		if _, err := io.ReadFull(br, h[10:14]); err != nil {
			return nil, err
		}
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= h[10+i%4]
		}
	}
	return d, nil
}

func writeServerTextFrame(w io.Writer, msg any) error {
	p, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	var h [10]byte
	h[0] = 0x81
	hl := 2
	switch {
	case len(p) < 126:
		h[1] = byte(len(p))
	case len(p) <= 0xffff:
		h[1] = 126
		binary.BigEndian.PutUint16(h[2:4], uint16(len(p)))
		hl = 4
	default:
		h[1] = 127
		binary.BigEndian.PutUint64(h[2:10], uint64(len(p)))
		hl = 10
	}
	if _, err := w.Write(h[:hl]); err != nil {
		return err
	}
	_, err = w.Write(p)
	return err
}

func acceptWS(w http.ResponseWriter, r *http.Request) (net.Conn, *bufio.ReadWriter, bool) {
	hj, ok := w.(http.Hijacker)
	if !ok {
		return nil, nil, false
	}
	conn, rw, err := hj.Hijack()
	if err != nil {
		return nil, nil, false
	}
	_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + wsAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
	_ = rw.Flush()
	return conn, rw, true
}

func readExecRequestMsgID(rw *bufio.ReadWriter) (string, error) {
	raw, err := readClientFrame(rw.Reader)
	if err != nil {
		return "", err
	}
	var req struct {
		Header struct {
			MsgID string `json:"msg_id"`
		} `json:"header"`
	}
	if err := json.Unmarshal(raw, &req); err != nil {
		return "", err
	}
	return req.Header.MsgID, nil
}

func jupyterMsg(channel, msgType, parent string, content map[string]any) map[string]any {
	return map[string]any{
		"channel":       channel,
		"header":        map[string]any{"msg_type": msgType},
		"parent_header": map[string]any{"msg_id": parent},
		"content":       content,
	}
}

func TestExecShellDemuxScrubAndExitCode(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == testPath+"/api/kernels" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"kid-1"}]`))
			return
		}
		if strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			hj, ok := w.(http.Hijacker)
			if !ok {
				t.Error("no hijack")
				return
			}
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + wsAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
			_ = rw.Flush()
			rawReq, err := readClientFrame(rw.Reader)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID string `json:"msg_id"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
			}
			_ = json.Unmarshal(rawReq, &req)
			markerIdx := strings.Index(req.Content.Code, "__KGRUN_EXIT_")
			markerEnd := strings.Index(req.Content.Code[markerIdx:], ":")
			marker := req.Content.Code[markerIdx : markerIdx+markerEnd+1]

			// Send stale/foreign message that MUST be ignored
			_ = writeServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": "stale-other-msg"},
				"content":       map[string]any{"name": "stdout", "text": "STALE_NOISE"},
			})
			// Send matching stdout containing secret that MUST be scrubbed
			_ = writeServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"name": "stdout", "text": "hello " + testJWE + "\n" + marker + "7\n"},
			})
			// Send matching stderr
			_ = writeServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"name": "stderr", "text": "warn " + testPath + "\n"},
			})
			// Send execute_reply
			_ = writeServerTextFrame(conn, map[string]any{
				"channel":       "shell",
				"header":        map[string]any{"msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"status": "ok"},
			})
			// Send matching iopub status idle
			_ = writeServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "status"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	kid, err := client.EnsureKernel(context.Background())
	if err != nil || kid != "kid-1" {
		t.Fatalf("EnsureKernel=(%q,%v)", kid, err)
	}
	res, err := client.ExecShell(context.Background(), kid, "echo hello; exit 7", 5*time.Second)
	if err != nil {
		t.Fatalf("ExecShell err: %v", err)
	}
	if res.ExitCode != 7 {
		t.Fatalf("ExitCode=%d, want 7", res.ExitCode)
	}
	if strings.Contains(res.Stdout, "STALE_NOISE") {
		t.Fatalf("stale message leaked into stdout: %q", res.Stdout)
	}
	if strings.Contains(res.Stdout, testJWE) || strings.Contains(res.Stderr, testPath) {
		t.Fatalf("secret leaked: stdout=%q stderr=%q", res.Stdout, res.Stderr)
	}
	if strings.Contains(res.Stdout, "__KGRUN_EXIT_") {
		t.Fatalf("exit marker not stripped: %q", res.Stdout)
	}
}

func TestExecPythonTimeoutCallsInterrupt(t *testing.T) {
	var interrupted atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && r.URL.Path == testPath+"/api/kernels/kid-1/interrupt":
			interrupted.Store(true)
			w.WriteHeader(http.StatusNoContent)
		case strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels"):
			hj := w.(http.Hijacker)
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + wsAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
			_ = rw.Flush()
			_, _ = readClientFrame(rw.Reader)
			time.Sleep(150 * time.Millisecond)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testPath)
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	res, err := client.ExecPython(context.Background(), "kid-1", "import time; time.sleep(10)", 50*time.Millisecond)
	if err == nil {
		t.Fatalf("expected timeout error")
	}
	if res == nil || !res.TimedOut {
		t.Fatalf("expected TimedOut=true, got %+v", res)
	}
	if !interrupted.Load() {
		t.Fatalf("expected InterruptKernel to be called on timeout")
	}
}

func TestExecPythonCollectsLargeStdoutAfterExecuteReply(t *testing.T) {
	const (
		chunks    = 9
		chunkSize = 60 * 1024 // 540 KiB total, each frame under 64 KiB
	)
	wantChunks := make([]string, chunks)
	for i := range wantChunks {
		wantChunks[i] = strings.Repeat(string(rune('a'+i)), chunkSize)
	}
	want := strings.Join(wantChunks, "")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		conn, rw, ok := acceptWS(w, r)
		if !ok {
			return
		}
		defer func() { _ = conn.Close() }()
		mid, err := readExecRequestMsgID(rw)
		if err != nil {
			return
		}
		// Separate shell/iopub sockets: execute_reply can beat the stream frames.
		if err := writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"})); err != nil {
			return
		}
		for _, chunk := range wantChunks {
			if err := writeServerTextFrame(conn, jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": chunk})); err != nil {
				return
			}
		}
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	res, err := client.ExecPython(context.Background(), "kid-1", "print('big')", 5*time.Second)
	if err != nil {
		t.Fatalf("ExecPython err: %v", err)
	}
	if res.Stdout != want {
		t.Fatalf("stdout length=%d, want %d", len(res.Stdout), len(want))
	}
}

func TestExecPythonIgnoresForeignIdleStatus(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		conn, rw, ok := acceptWS(w, r)
		if !ok {
			return
		}
		defer func() { _ = conn.Close() }()
		mid, err := readExecRequestMsgID(rw)
		if err != nil {
			return
		}
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": "first\n"}))
		_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"}))
		// Foreign idle status must NOT complete the wait.
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", "other-execution", map[string]any{"execution_state": "idle"}))
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": "second\n"}))
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	res, err := client.ExecPython(context.Background(), "kid-1", "print('two')", 5*time.Second)
	if err != nil {
		t.Fatalf("ExecPython err: %v", err)
	}
	if res.Stdout != "first\nsecond\n" {
		t.Fatalf("stdout=%q, want %q", res.Stdout, "first\nsecond\n")
	}
}

func TestExecPythonPeerCloseAfterExecuteReply(t *testing.T) {
	cases := []struct {
		name      string
		status    string
		closeWS   bool
		wantError bool
	}{
		{name: "ws_close_ok_reply", status: "ok", closeWS: true},
		{name: "tcp_eof_error_reply", status: "error", closeWS: false, wantError: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
					w.WriteHeader(http.StatusNotFound)
					return
				}
				conn, rw, ok := acceptWS(w, r)
				if !ok {
					return
				}
				defer func() { _ = conn.Close() }()
				mid, err := readExecRequestMsgID(rw)
				if err != nil {
					return
				}
				content := map[string]any{"status": tc.status}
				if tc.status != "ok" {
					content["ename"] = "Boom"
					content["evalue"] = "kaboom"
				}
				_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, content))
				if tc.closeWS {
					_, _ = conn.Write([]byte{0x88, 0x00})
				}
			}))
			defer srv.Close()

			sec, err := secreturl.Parse(srv.URL + testPath)
			if err != nil {
				t.Fatal(err)
			}
			client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
			_, err = client.ExecPython(context.Background(), "kid-1", "boom()", 2*time.Second)
			if tc.wantError != (err != nil) {
				t.Fatalf("err=%v, wantError=%v", err, tc.wantError)
			}
			if err != nil && !strings.Contains(err.Error(), "execute_reply error") {
				t.Fatalf("unexpected error: %v", err)
			}
		})
	}
}

func TestEnsureKernelClassifies401AsExpired(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusUnauthorized)
	}))
	defer srv.Close()
	sec, _ := secreturl.Parse(srv.URL + testPath)
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	_, err := client.EnsureKernel(context.Background())
	if err != jws.ErrSessionExpired {
		t.Fatalf("expected ErrSessionExpired, got %v", err)
	}
}

func TestExecPythonCancelUnblocksStalledUpgradeHandshake(t *testing.T) {
	release := make(chan struct{})
	defer close(release)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/interrupt") {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		if hj, ok := w.(http.Hijacker); ok {
			if conn, _, err := hj.Hijack(); err == nil {
				defer func() { _ = conn.Close() }()
				<-release
			}
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))

	ctx, cancel := context.WithCancel(context.Background())
	time.AfterFunc(60*time.Millisecond, cancel)
	start := time.Now()
	res, err := client.ExecPython(ctx, "kid-1", "print(1)", 0)
	if elapsed := time.Since(start); elapsed > time.Second {
		t.Fatalf("ExecPython stalled on upgrade cancel: %v", elapsed)
	}
	if err == nil || res == nil || !res.TimedOut {
		t.Fatalf("expected TimedOut error on canceled handshake, got res=%+v err=%v", res, err)
	}
	if strings.Contains(err.Error(), testJWE) || strings.Contains(err.Error(), testPath) {
		t.Fatalf("secret leaked in error: %v", err)
	}

	// Pre-canceled context returns early without dialing.
	preCtx, preCancel := context.WithCancel(context.Background())
	preCancel()
	if res, err := client.ExecPython(preCtx, "kid-1", "print(1)", 0); err == nil || res != nil {
		t.Fatalf("expected early nil,err for canceled ctx, got res=%+v err=%v", res, err)
	}
}
