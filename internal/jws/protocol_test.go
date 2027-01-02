package jws_test

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func writeRawWSFrame(w io.Writer, fin bool, op byte, masked bool, maskKey [4]byte, payload []byte, force64 bool) error {
	var b0 byte
	if fin {
		b0 = 0x80
	}
	b0 |= op & 0x0f

	var hdr [14]byte
	hdr[0] = b0
	hl := 2
	switch {
	case force64 || len(payload) > 0xffff:
		hdr[1] = 127
		binary.BigEndian.PutUint64(hdr[2:10], uint64(len(payload)))
		hl = 10
	case len(payload) >= 126:
		hdr[1] = 126
		binary.BigEndian.PutUint16(hdr[2:4], uint16(len(payload)))
		hl = 4
	default:
		hdr[1] = byte(len(payload))
	}
	if masked {
		hdr[1] |= 0x80
		copy(hdr[hl:hl+4], maskKey[:])
		hl += 4
	}
	if _, err := w.Write(hdr[:hl]); err != nil {
		return err
	}
	if len(payload) == 0 {
		return nil
	}
	if !masked {
		_, err := w.Write(payload)
		return err
	}
	out := make([]byte, len(payload))
	for i, b := range payload {
		out[i] = b ^ maskKey[i%4]
	}
	_, err := w.Write(out)
	return err
}

func TestPutContentsHTTPProtocol(t *testing.T) {
	t.Parallel()

	var (
		mu         sync.Mutex
		gotMethod  string
		gotPath    string
		gotCT      string
		gotPayload []byte
		returnCode = http.StatusCreated
	)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		mu.Lock()
		code := returnCode
		mu.Unlock()

		if code != http.StatusCreated {
			w.WriteHeader(code)
			return
		}
		var env struct {
			Type    string `json:"type"`
			Format  string `json:"format"`
			Content string `json:"content"`
		}
		if err := json.NewDecoder(r.Body).Decode(&env); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if env.Type != "file" || env.Format != "base64" {
			http.Error(w, "bad envelope", http.StatusBadRequest)
			return
		}
		decoded, err := base64.StdEncoding.DecodeString(env.Content)
		if err != nil {
			http.Error(w, "bad base64", http.StatusBadRequest)
			return
		}
		mu.Lock()
		gotMethod = r.Method
		gotPath = r.URL.Path
		gotCT = r.Header.Get("Content-Type")
		gotPayload = decoded
		mu.Unlock()
		w.WriteHeader(http.StatusCreated)
		_, _ = io.WriteString(w, `{"name":"payload.bin"}`)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))

	wantBytes := []byte{0x00, 0x1f, 0x8b, 0x08, 'k', 'g', 'r', 'u', 'n', 0xff}
	if err := client.PutContents(context.Background(), "payload.bin", wantBytes); err != nil {
		t.Fatalf("PutContents happy path failed: %v", err)
	}
	mu.Lock()
	if gotMethod != http.MethodPut || gotPath != testPath+"/api/contents/payload.bin" || gotCT != "application/json" {
		mu.Unlock()
		t.Fatalf("unexpected request: method=%q path=%q ct=%q", gotMethod, gotPath, gotCT)
	}
	if !bytes.Equal(gotPayload, wantBytes) {
		mu.Unlock()
		t.Fatalf("decoded payload mismatch: got=%x want=%x", gotPayload, wantBytes)
	}

	// Non-2xx status returns error with scrubbed secret.
	returnCode = http.StatusInternalServerError
	mu.Unlock()
	if err := client.PutContents(context.Background(), "fail.bin", []byte("x")); err == nil {
		t.Fatal("expected error on HTTP 500")
	} else if strings.Contains(err.Error(), testJWE) || strings.Contains(err.Error(), testPath) {
		t.Fatalf("secret leaked in error: %v", err)
	}

	// 401 classifies as ErrSessionExpired.
	mu.Lock()
	returnCode = http.StatusUnauthorized
	mu.Unlock()
	if err := client.PutContents(context.Background(), "expired.bin", []byte("x")); !errors.Is(err, jws.ErrSessionExpired) {
		t.Fatalf("expected ErrSessionExpired on 401, got %v", err)
	}

	// Nil SecretURL fails cleanly.
	nilClient := jws.New(nil, nil)
	if err := nilClient.PutContents(context.Background(), "nil.bin", []byte("x")); err == nil {
		t.Fatal("expected error for nil SecretURL")
	}
}

func TestDialWSConnHeaderValidationAndErrors(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name      string
		respFn    func(wsKey string) string
		wantErr   string
		wantIsExp bool
	}{
		{
			name: "non_101_500",
			respFn: func(string) string {
				return "HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n"
			},
			wantErr: "websocket upgrade failed: 500",
		},
		{
			name: "non_101_401_expired",
			respFn: func(string) string {
				return "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n"
			},
			wantIsExp: true,
		},
		{
			name: "101_bad_upgrade_header",
			respFn: func(wsKey string) string {
				return "HTTP/1.1 101 Switching Protocols\r\n" +
					"Upgrade: h2c\r\n" +
					"Connection: Upgrade\r\n" +
					"Sec-WebSocket-Accept: " + wsAccept(wsKey) + "\r\n\r\n"
			},
			wantErr: "websocket upgrade failed: 101",
		},
		{
			name: "101_bad_accept_header",
			respFn: func(string) string {
				return "HTTP/1.1 101 Switching Protocols\r\n" +
					"Upgrade: websocket\r\n" +
					"Connection: Upgrade\r\n" +
					"Sec-WebSocket-Accept: wrong-accept-value\r\n\r\n"
			},
			wantErr: "websocket upgrade failed: 101",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			ln, err := net.Listen("tcp", "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer ln.Close()

			done := make(chan struct{})
			go func() {
				defer close(done)
				conn, err := ln.Accept()
				if err != nil {
					return
				}
				defer conn.Close()
				_ = conn.SetDeadline(time.Now().Add(2 * time.Second))
				req, err := http.ReadRequest(bufio.NewReader(conn))
				if err != nil {
					return
				}
				_, _ = io.WriteString(conn, tc.respFn(req.Header.Get("Sec-WebSocket-Key")))
			}()

			sec, err := secreturl.Parse("http://" + ln.Addr().String() + testPath)
			if err != nil {
				t.Fatal(err)
			}
			client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
			_, err = client.ExecPython(context.Background(), "kid-1", "print(1)", 2*time.Second)
			<-done
			if err == nil {
				t.Fatal("expected error, got nil")
			}
			if tc.wantIsExp {
				if !errors.Is(err, jws.ErrSessionExpired) {
					t.Fatalf("got %v, want ErrSessionExpired", err)
				}
			} else if !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("got %q, want substring %q", err.Error(), tc.wantErr)
			}
		})
	}
}

func TestReadFrame64BitMaskedAndSizeCap(t *testing.T) {
	t.Parallel()

	t.Run("64bit_length_and_masked_server_frames", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			mid, err := readExecRequestMsgID(rw)
			if err != nil {
				return
			}

			// 64-bit length frame (ln==127) with stdout message.
			m1, _ := json.Marshal(jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": "from64\n"}))
			_ = writeRawWSFrame(conn, true, 0x1, false, [4]byte{}, m1, true)

			// Masked server frame with stdout message.
			m2, _ := json.Marshal(jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": "masked\n"}))
			_ = writeRawWSFrame(conn, true, 0x1, true, [4]byte{0x12, 0x34, 0x56, 0x78}, m2, false)

			_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"}))
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
		res, err := client.ExecPython(context.Background(), "kid-1", "print(1)", 2*time.Second)
		if err != nil {
			t.Fatalf("ExecPython failed: %v", err)
		}
		if res.Stdout != "from64\nmasked\n" {
			t.Fatalf("stdout=%q, want %q", res.Stdout, "from64\nmasked\n")
		}
	})

	t.Run("frame_exceeds_maxWSFrameBytes", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			if _, err := readExecRequestMsgID(rw); err != nil {
				return
			}
			// Advertise 4 MiB + 1 byte in 64-bit length header; readFrame must reject immediately.
			var hdr [10]byte
			hdr[0] = 0x81
			hdr[1] = 127
			binary.BigEndian.PutUint64(hdr[2:10], (4<<20)+1)
			_, _ = conn.Write(hdr[:])
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
		_, err := client.ExecPython(context.Background(), "kid-1", "print(1)", 2*time.Second)
		if err == nil || !strings.Contains(err.Error(), "websocket frame too large") {
			t.Fatalf("expected websocket frame too large error, got %v", err)
		}
	})
}

func TestExecPythonFragmentationPrematureCloseAndIopubErrors(t *testing.T) {
	t.Parallel()

	t.Run("continuation_fragmentation_reassembly", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			mid, err := readExecRequestMsgID(rw)
			if err != nil {
				return
			}
			full, _ := json.Marshal(jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": "fragmented-ok\n"}))
			c1 := len(full) / 3
			c2 := (2 * len(full)) / 3
			_ = writeRawWSFrame(conn, false, 0x1, false, [4]byte{}, full[:c1], false)
			_ = writeRawWSFrame(conn, false, 0x0, false, [4]byte{}, full[c1:c2], false)
			_ = writeRawWSFrame(conn, true, 0x0, false, [4]byte{}, full[c2:], false)

			_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"}))
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
		res, err := client.ExecPython(context.Background(), "kid-1", "print(1)", 2*time.Second)
		if err != nil {
			t.Fatalf("ExecPython failed: %v", err)
		}
		if res.Stdout != "fragmented-ok\n" {
			t.Fatalf("stdout=%q, want %q", res.Stdout, "fragmented-ok\n")
		}
	})

	t.Run("fragmented_message_too_large", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			if _, err := readExecRequestMsgID(rw); err != nil {
				return
			}
			half := bytes.Repeat([]byte("a"), (2<<20)+1024)
			_ = writeRawWSFrame(conn, false, 0x1, false, [4]byte{}, half, false)
			_ = writeRawWSFrame(conn, true, 0x0, false, [4]byte{}, half, false)
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
		_, err := client.ExecPython(context.Background(), "kid-1", "print(1)", 5*time.Second)
		if err == nil || !strings.Contains(err.Error(), "websocket message too large") {
			t.Fatalf("expected websocket message too large error, got %v", err)
		}
	})

	t.Run("premature_ws_close_before_execute_reply", func(t *testing.T) {
		t.Parallel()
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			if _, err := readExecRequestMsgID(rw); err != nil {
				return
			}
			// Send close frame (0x88, 0x00) before execute_reply.
			_, _ = conn.Write([]byte{0x88, 0x00})
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
		_, err := client.ExecPython(context.Background(), "kid-1", "print(1)", 2*time.Second)
		if err == nil || !strings.Contains(err.Error(), "websocket closed before execute_reply") {
			t.Fatalf("expected premature close error, got %v", err)
		}
	})

	t.Run("iopub_error_traceback_and_ename_evalue", func(t *testing.T) {
		t.Parallel()
		cases := []struct {
			name       string
			content    map[string]any
			wantStderr string
		}{
			{
				name: "with_traceback",
				content: map[string]any{
					"ename":     "ValueError",
					"evalue":    "bad arg",
					"traceback": []string{"Traceback (most recent call last):", "ValueError: bad arg"},
				},
				wantStderr: "Traceback (most recent call last):\nValueError: bad arg\n",
			},
			{
				name: "ename_evalue_only",
				content: map[string]any{
					"ename":  "RuntimeError",
					"evalue": "boom",
				},
				wantStderr: "RuntimeError: boom\n",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					conn, rw, ok := acceptWS(w, r)
					if !ok {
						return
					}
					defer conn.Close()
					mid, err := readExecRequestMsgID(rw)
					if err != nil {
						return
					}
					_ = writeServerTextFrame(conn, jupyterMsg("iopub", "error", mid, tc.content))
					_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{
						"status": "error",
						"ename":  tc.content["ename"],
						"evalue": tc.content["evalue"],
					}))
					_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
				}))
				defer srv.Close()

				sec, _ := secreturl.Parse(srv.URL + testPath)
				client := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
				res, err := client.ExecPython(context.Background(), "kid-1", "raise Exception()", 2*time.Second)
				if err == nil || !strings.Contains(err.Error(), "execute_reply error") {
					t.Fatalf("expected execute_reply error, got %v", err)
				}
				if res == nil || res.ExitCode != 1 || res.Stderr != tc.wantStderr {
					t.Fatalf("got res=%+v, want ExitCode=1 Stderr=%q", res, tc.wantStderr)
				}
			})
		}
	})
}
