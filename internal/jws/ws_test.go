package jws_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func readClientFrameWithOp(br *bufio.Reader) (byte, []byte, error) {
	var h [14]byte
	if _, err := io.ReadFull(br, h[:2]); err != nil {
		return 0, nil, err
	}
	op := h[0] & 0x0f
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	switch ln {
	case 126:
		if _, err := io.ReadFull(br, h[2:4]); err != nil {
			return 0, nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	case 127:
		if _, err := io.ReadFull(br, h[2:10]); err != nil {
			return 0, nil, err
		}
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	if masked {
		if _, err := io.ReadFull(br, h[10:14]); err != nil {
			return 0, nil, err
		}
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return 0, nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= h[10+i%4]
		}
	}
	return op, d, nil
}

func TestExecPythonCoalesced101AndWSFrame(t *testing.T) {
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = ln.Close() }()

	const pingPayload = "coalesced-101-ping"
	srvErrCh := make(chan error, 1)
	go func() {
		conn, err := ln.Accept()
		if err != nil {
			srvErrCh <- err
			return
		}
		defer func() { _ = conn.Close() }()
		_ = conn.SetDeadline(time.Now().Add(2 * time.Second))

		br := bufio.NewReader(conn)
		req, err := http.ReadRequest(br)
		if err != nil {
			srvErrCh <- fmt.Errorf("read upgrade request: %w", err)
			return
		}

		// Write HTTP 101 headers AND a WebSocket Ping frame in one conn.Write call.
		var coalesced bytes.Buffer
		coalesced.WriteString("HTTP/1.1 101 Switching Protocols\r\n" +
			"Upgrade: websocket\r\n" +
			"Connection: Upgrade\r\n" +
			"Sec-WebSocket-Accept: " + wsAccept(req.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
		coalesced.Write([]byte{0x89, byte(len(pingPayload))})
		coalesced.WriteString(pingPayload)
		if _, err := conn.Write(coalesced.Bytes()); err != nil {
			srvErrCh <- fmt.Errorf("write coalesced 101+ping: %w", err)
			return
		}

		// Client first sends execute_request (op 0x1).
		op, rawReq, err := readClientFrameWithOp(br)
		if err != nil {
			srvErrCh <- fmt.Errorf("read execute_request: %w", err)
			return
		}
		if op != 0x1 {
			srvErrCh <- fmt.Errorf("expected text frame (0x1), got 0x%x", op)
			return
		}
		var execReq struct {
			Header struct {
				MsgID string `json:"msg_id"`
			} `json:"header"`
		}
		if err := json.Unmarshal(rawReq, &execReq); err != nil {
			srvErrCh <- fmt.Errorf("unmarshal execute_request: %w", err)
			return
		}

		// Client must have drained the coalesced Ping from the upgrade bufio.Reader and replied with Pong (0xA).
		_ = conn.SetReadDeadline(time.Now().Add(500 * time.Millisecond))
		op, pong, err := readClientFrameWithOp(br)
		if err != nil {
			srvErrCh <- fmt.Errorf("expected Pong for coalesced Ping frame: %w", err)
			return
		}
		if op != 0xA || string(pong) != pingPayload {
			srvErrCh <- fmt.Errorf("got op=0x%x payload=%q, want Pong %q", op, string(pong), pingPayload)
			return
		}

		// Complete execution normally.
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", execReq.Header.MsgID, map[string]any{"name": "stdout", "text": "ok\n"}))
		_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", execReq.Header.MsgID, map[string]any{"status": "ok"}))
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", execReq.Header.MsgID, map[string]any{"execution_state": "idle"}))
		srvErrCh <- nil
	}()

	sec, err := secreturl.Parse("http://" + ln.Addr().String() + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
	res, err := client.ExecPython(context.Background(), "kid-1", "print('ok')", 2*time.Second)
	if srvErr := <-srvErrCh; srvErr != nil {
		t.Fatalf("server error: %v (client err=%v)", srvErr, err)
	}
	if err != nil {
		t.Fatalf("ExecPython err: %v", err)
	}
	if res.Stdout != "ok\n" {
		t.Fatalf("stdout=%q, want %q", res.Stdout, "ok\n")
	}
}

func TestExecPythonUpgradeSessionExpired(t *testing.T) {
	cases := []struct {
		name     string
		response string
	}{
		{
			name: "302_redirect",
			response: "HTTP/1.1 302 Found\r\n" +
				"Location: https://www.kaggle.com/account/login?next=" + testPath + "\r\n" +
				"Content-Length: 0\r\n\r\n",
		},
		{
			name: "html_login_page",
			response: "HTTP/1.1 200 OK\r\n" +
				"Content-Type: text/html; charset=utf-8\r\n" +
				"Content-Length: 19\r\n\r\n" +
				"<html>login</html>\n",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer func() { _ = ln.Close() }()

			go func() {
				conn, err := ln.Accept()
				if err != nil {
					return
				}
				defer func() { _ = conn.Close() }()
				_, _ = http.ReadRequest(bufio.NewReader(conn))
				_, _ = io.WriteString(conn, tc.response)
			}()

			sec, err := secreturl.Parse("http://" + ln.Addr().String() + testPath)
			if err != nil {
				t.Fatal(err)
			}
			client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
			_, err = client.ExecPython(context.Background(), "kid-1", "print(1)", 2*time.Second)
			if !errors.Is(err, jws.ErrSessionExpired) {
				t.Fatalf("err=%v, want ErrSessionExpired", err)
			}
			if strings.Contains(err.Error(), testJWE) || strings.Contains(err.Error(), testPath) {
				t.Fatalf("secret leaked in error: %v", err)
			}
		})
	}
}
