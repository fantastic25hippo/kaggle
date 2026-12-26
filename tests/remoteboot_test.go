package tests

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

	"github.com/fantastic25hippo/kaggle/internal/remoteboot"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const rbSentinelJWE = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..RB_IV_0001.RB_CT_0002.RB_TAG_0003"
const rbSentinelPath = "/k/77777/" + rbSentinelJWE + "/proxy"

func rbNoLeak(t *testing.T, rawURL string, err error) {
	t.Helper()
	if err == nil {
		return
	}
	s := err.Error()
	for _, needle := range []string{rbSentinelJWE, rbSentinelPath, rawURL, "RB_CT_0002", "RB_TAG_0003"} {
		if needle != "" && strings.Contains(s, needle) {
			t.Fatalf("error leaked %q: %s", needle, s)
		}
	}
}

func wsAcceptKey(key string) string {
	h := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(h[:])
}

func srvWriteFrame(w io.Writer, fin bool, opcode byte, payload []byte) error {
	b0 := opcode
	if fin {
		b0 |= 0x80
	}
	if _, err := w.Write([]byte{b0}); err != nil {
		return err
	}
	n := len(payload)
	switch {
	case n < 126:
		if _, err := w.Write([]byte{byte(n)}); err != nil {
			return err
		}
	case n <= 0xffff:
		var ext [3]byte
		ext[0] = 126
		binary.BigEndian.PutUint16(ext[1:], uint16(n))
		if _, err := w.Write(ext[:]); err != nil {
			return err
		}
	default:
		var ext [9]byte
		ext[0] = 127
		binary.BigEndian.PutUint64(ext[1:], uint64(n))
		if _, err := w.Write(ext[:]); err != nil {
			return err
		}
	}
	if n > 0 {
		_, err := w.Write(payload)
		return err
	}
	return nil
}

func srvReadMaskedFrame(r *bufio.Reader) (byte, []byte, error) {
	var hdr [2]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return 0, nil, err
	}
	opcode := hdr[0] & 0x0f
	masked := hdr[1]&0x80 != 0
	if !masked {
		return 0, nil, io.ErrUnexpectedEOF
	}
	ln := uint64(hdr[1] & 0x7f)
	if ln == 126 {
		var ext [2]byte
		if _, err := io.ReadFull(r, ext[:]); err != nil {
			return 0, nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(ext[:]))
	} else if ln == 127 {
		var ext [8]byte
		if _, err := io.ReadFull(r, ext[:]); err != nil {
			return 0, nil, err
		}
		ln = binary.BigEndian.Uint64(ext[:])
	}
	var mask [4]byte
	if _, err := io.ReadFull(r, mask[:]); err != nil {
		return 0, nil, err
	}
	payload := make([]byte, ln)
	if _, err := io.ReadFull(r, payload); err != nil {
		return 0, nil, err
	}
	for i := range payload {
		payload[i] ^= mask[i%4]
	}
	return opcode, payload, nil
}

func hijackUpgrade(t *testing.T, w http.ResponseWriter, r *http.Request) (net.Conn, *bufio.ReadWriter) {
	t.Helper()
	if !strings.EqualFold(r.Header.Get("Upgrade"), "websocket") {
		http.Error(w, "missing upgrade", http.StatusBadRequest)
		return nil, nil
	}
	hj, ok := w.(http.Hijacker)
	if !ok {
		t.Error("hijack unsupported")
		return nil, nil
	}
	conn, rw, err := hj.Hijack()
	if err != nil {
		t.Errorf("hijack failed: %v", err)
		return nil, nil
	}
	accept := wsAcceptKey(r.Header.Get("Sec-WebSocket-Key"))
	_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + accept + "\r\n\r\n")
	_ = rw.Flush()
	return conn, rw
}

func TestEnsureHealthyShortCircuit(t *testing.T) {
	t.Parallel()
	var kernelsCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/api/kernels") {
			kernelsCalls.Add(1)
		}
		if strings.HasSuffix(r.URL.Path, "/proxy/8080/health") {
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()
	sec, err := secreturl.Parse(srv.URL + rbSentinelPath)
	if err != nil {
		t.Fatal(err)
	}
	res, err := remoteboot.EnsureHealthy(context.Background(), sec, remoteboot.Options{
		Timeout:      5 * time.Second,
		PollInterval: 10 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("EnsureHealthy error: %v", err)
	}
	if res.Bootstrapped {
		t.Fatalf("expected Bootstrapped=false, got %+v", res)
	}
	if kernelsCalls.Load() != 0 {
		t.Fatalf("expected 0 /api/kernels calls, got %d", kernelsCalls.Load())
	}
}

func TestEnsureHealthyFullBootstrapWS(t *testing.T) {
	t.Parallel()
	var healthCalls atomic.Int32
	var created atomic.Int32
	var gotPong atomic.Bool
	var gotCmd atomic.Value

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/proxy/8080/health"):
			n := healthCalls.Add(1)
			if n <= 3 {
				w.WriteHeader(http.StatusBadGateway)
				return
			}
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case strings.HasSuffix(r.URL.Path, "/api/kernels") && r.Method == http.MethodGet:
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
		case strings.HasSuffix(r.URL.Path, "/api/kernels") && r.Method == http.MethodPost:
			created.Add(1)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"id":"k-test-1"}`))
		case strings.Contains(r.URL.Path, "/api/kernels/k-test-1/channels"):
			conn, rw := hijackUpgrade(t, w, r)
			if conn == nil {
				return
			}
			defer conn.Close()
			op, reqPayload, err := srvReadMaskedFrame(rw.Reader)
			if err != nil || op != 0x1 {
				t.Errorf("read execute_request failed: op=%d err=%v", op, err)
				return
			}
			var msg struct {
				Header struct {
					MsgID   string `json:"msg_id"`
					MsgType string `json:"msg_type"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
				Channel string `json:"channel"`
			}
			if err := json.Unmarshal(reqPayload, &msg); err != nil {
				t.Errorf("unmarshal request: %v", err)
				return
			}
			if msg.Header.MsgType != "execute_request" || msg.Channel != "shell" {
				t.Errorf("unexpected execute_request: %+v", msg)
				return
			}
			gotCmd.Store(msg.Content.Code)

			_ = srvWriteFrame(rw.Writer, true, 0x9, []byte("ping-42"))
			_ = rw.Flush()
			pongOp, pongData, err := srvReadMaskedFrame(rw.Reader)
			if err == nil && pongOp == 0xA && string(pongData) == "ping-42" {
				gotPong.Store(true)
			} else {
				t.Errorf("expected masked pong echo, got op=%d data=%q err=%v", pongOp, pongData, err)
			}

			iopub, _ := json.Marshal(map[string]any{
				"header":        map[string]any{"msg_id": "io1", "msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": msg.Header.MsgID},
				"content":       map[string]any{"text": strings.Repeat("x", 240)},
			})
			half := len(iopub) / 2
			_ = srvWriteFrame(rw.Writer, false, 0x1, iopub[:half])
			_ = srvWriteFrame(rw.Writer, true, 0x0, iopub[half:])

			reply, _ := json.Marshal(map[string]any{
				"header":        map[string]any{"msg_id": "r1", "msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": msg.Header.MsgID},
				"content":       map[string]any{"status": "ok", "pad": strings.Repeat("p", 180)},
			})
			rhalf := len(reply) / 2
			_ = srvWriteFrame(rw.Writer, false, 0x1, reply[:rhalf])
			_ = srvWriteFrame(rw.Writer, true, 0x0, reply[rhalf:])
			idle, _ := json.Marshal(map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_id": "io-idle", "msg_type": "status"},
				"parent_header": map[string]any{"msg_id": msg.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
			_ = srvWriteFrame(rw.Writer, true, 0x1, idle)
			_ = rw.Flush()
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	rawURL := srv.URL + rbSentinelPath
	sec, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatal(err)
	}
	res, err := remoteboot.EnsureHealthy(context.Background(), sec, remoteboot.Options{
		Timeout:      10 * time.Second,
		PollInterval: 15 * time.Millisecond,
	})
	if err != nil {
		rbNoLeak(t, rawURL, err)
		t.Fatalf("EnsureHealthy failed: %v", err)
	}
	if !res.Bootstrapped || res.KernelID != "k-test-1" {
		t.Fatalf("unexpected result: %+v", res)
	}
	if created.Load() != 1 {
		t.Fatalf("expected 1 POST /api/kernels, got %d", created.Load())
	}
	if !gotPong.Load() {
		t.Fatalf("server did not receive valid masked Pong echo")
	}
	if gotCmd.Load() != remoteboot.DefaultBootstrapCmd {
		t.Fatalf("unexpected bootstrap cmd: %v", gotCmd.Load())
	}
}

func TestEnsureHealthyReconfigureBypassesHealthAndForwardsEnv(t *testing.T) {
	t.Parallel()
	wantEnvCmd := "!env KGRUN_MODEL=mellum KGRUN_CTX=131072 KGRUN_KV_TYPE=f16 true"
	cases := []struct {
		name    string
		opts    remoteboot.Options
		wantCmd string
	}{
		{"model_ctx_kv_env_forwarded", remoteboot.Options{Model: "mellum", Ctx: 131072, KVType: "f16"}, wantEnvCmd},
		{"reconfigure_only", remoteboot.Options{Reconfigure: true}, remoteboot.DefaultBootstrapCmd},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var wsCalls atomic.Int32
			cmdCh := make(chan string, 1)
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case strings.HasSuffix(r.URL.Path, "/proxy/8080/health"):
					w.Header().Set("Content-Type", "application/json")
					w.WriteHeader(http.StatusOK)
					_, _ = w.Write([]byte(`{"status":"ok"}`))
				case strings.HasSuffix(r.URL.Path, "/api/kernels"):
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`[{"id":"k-reconf"}]`))
				case strings.Contains(r.URL.Path, "/api/kernels/k-reconf/channels"):
					wsCalls.Add(1)
					conn, rw := hijackUpgrade(t, w, r)
					if conn == nil {
						return
					}
					defer conn.Close()
					_, reqPayload, err := srvReadMaskedFrame(rw.Reader)
					if err != nil {
						return
					}
					var msg struct {
						Header struct {
							MsgID string `json:"msg_id"`
						} `json:"header"`
						Content struct {
							Code string `json:"code"`
						} `json:"content"`
					}
					if err := json.Unmarshal(reqPayload, &msg); err != nil {
						return
					}
					cmdCh <- msg.Content.Code
					reply, _ := json.Marshal(map[string]any{
						"header":        map[string]any{"msg_id": "r-reconf", "msg_type": "execute_reply"},
						"parent_header": map[string]any{"msg_id": msg.Header.MsgID},
						"content":       map[string]any{"status": "ok"},
					})
					_ = srvWriteFrame(rw.Writer, true, 0x1, reply)
					idle, _ := json.Marshal(map[string]any{
						"channel":       "iopub",
						"header":        map[string]any{"msg_id": "io-reconf", "msg_type": "status"},
						"parent_header": map[string]any{"msg_id": msg.Header.MsgID},
						"content":       map[string]any{"execution_state": "idle"},
					})
					_ = srvWriteFrame(rw.Writer, true, 0x1, idle)
					_ = rw.Flush()
				default:
					http.NotFound(w, r)
				}
			}))
			defer srv.Close()
			rawURL := srv.URL + rbSentinelPath
			sec, err := secreturl.Parse(rawURL)
			if err != nil {
				t.Fatal(err)
			}
			opts := tc.opts
			opts.Timeout = 5 * time.Second
			opts.PollInterval = 10 * time.Millisecond
			res, err := remoteboot.EnsureHealthy(context.Background(), sec, opts)
			if err != nil {
				rbNoLeak(t, rawURL, err)
				t.Fatalf("EnsureHealthy error: %v", err)
			}
			if !res.Bootstrapped || res.KernelID != "k-reconf" {
				t.Fatalf("expected Bootstrapped=true KernelID=k-reconf, got %+v (wsCalls=%d)", res, wsCalls.Load())
			}
			if wsCalls.Load() == 0 {
				t.Fatalf("expected websocket bootstrap even though /proxy/8080/health was 200")
			}
			select {
			case got := <-cmdCh:
				if got != tc.wantCmd {
					t.Fatalf("bootstrap cmd = %q, want %q", got, tc.wantCmd)
				}
				if strings.Contains(got, rbSentinelJWE) || strings.Contains(got, rbSentinelPath) {
					t.Fatalf("secret leaked into bootstrap cmd: %q", got)
				}
			case <-time.After(time.Second):
				t.Fatalf("bootstrap command was not captured")
			}
		})
	}
}

func TestEnsureHealthyRejectsInvalidOptions(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		opts remoteboot.Options
		want string
	}{
		{"kv_type_q8_0", remoteboot.Options{KVType: "q8_0"}, "unsupported kv_type: only f16 is supported on T4 sm_75"},
		{"ctx_negative", remoteboot.Options{Ctx: -1}, "invalid context size"},
		{"ctx_too_small", remoteboot.Options{Ctx: 128}, "invalid context size"},
		{"model_bad_chars", remoteboot.Options{Model: "bad;rm -rf /"}, "invalid model id"},
		{"model_parent_traversal", remoteboot.Options{Model: "../evil"}, "invalid model id"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			var calls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				w.WriteHeader(http.StatusOK)
			}))
			defer srv.Close()
			rawURL := srv.URL + rbSentinelPath
			sec, err := secreturl.Parse(rawURL)
			if err != nil {
				t.Fatal(err)
			}
			opts := tc.opts
			opts.Timeout = time.Second
			_, err = remoteboot.EnsureHealthy(context.Background(), sec, opts)
			if err == nil {
				t.Fatalf("expected error containing %q", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %q, want contains %q", err, tc.want)
			}
			rbNoLeak(t, rawURL, err)
			if calls.Load() != 0 {
				t.Fatalf("expected 0 HTTP calls for invalid options, got %d", calls.Load())
			}
		})
	}
}

func TestEnsureHealthyExecuteReplyError(t *testing.T) {
	t.Parallel()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/proxy/8080/health"):
			w.WriteHeader(http.StatusBadGateway)
		case strings.HasSuffix(r.URL.Path, "/api/kernels"):
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"k-err"}]`))
		case strings.Contains(r.URL.Path, "/api/kernels/k-err/channels"):
			conn, rw := hijackUpgrade(t, w, r)
			if conn == nil {
				return
			}
			defer conn.Close()
			_, reqPayload, err := srvReadMaskedFrame(rw.Reader)
			if err != nil {
				return
			}
			var msg struct {
				Header struct {
					MsgID string `json:"msg_id"`
				} `json:"header"`
			}
			_ = json.Unmarshal(reqPayload, &msg)
			reply, _ := json.Marshal(map[string]any{
				"header":        map[string]any{"msg_id": "r2", "msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": msg.Header.MsgID},
				"content":       map[string]any{"status": "error", "ename": "RuntimeError", "evalue": "boom " + rbSentinelJWE},
			})
			_ = srvWriteFrame(rw.Writer, true, 0x1, reply)
			idle, _ := json.Marshal(map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_id": "io-err", "msg_type": "status"},
				"parent_header": map[string]any{"msg_id": msg.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
			_ = srvWriteFrame(rw.Writer, true, 0x1, idle)
			_ = rw.Flush()
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	rawURL := srv.URL + rbSentinelPath
	sec, _ := secreturl.Parse(rawURL)
	_, err := remoteboot.EnsureHealthy(context.Background(), sec, remoteboot.Options{
		Timeout:      5 * time.Second,
		PollInterval: 10 * time.Millisecond,
	})
	if err == nil {
		t.Fatalf("expected error for execute_reply status=error")
	}
	rbNoLeak(t, rawURL, err)
	if !strings.Contains(err.Error(), "RuntimeError") {
		t.Fatalf("expected RuntimeError in error message, got: %v", err)
	}
}

func TestEnsureHealthyExpiredSession(t *testing.T) {
	t.Parallel()
	for _, code := range []int{http.StatusNotFound, http.StatusFound} {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasSuffix(r.URL.Path, "/api/kernels") {
				if code == http.StatusFound {
					w.Header().Set("Location", "https://example.invalid"+rbSentinelPath+"/login")
				}
				w.WriteHeader(code)
				return
			}
			w.WriteHeader(http.StatusBadGateway)
		}))
		rawURL := srv.URL + rbSentinelPath
		sec, _ := secreturl.Parse(rawURL)
		_, err := remoteboot.EnsureHealthy(context.Background(), sec, remoteboot.Options{
			Timeout:      5 * time.Second,
			PollInterval: 10 * time.Millisecond,
		})
		srv.Close()
		if err == nil {
			t.Fatalf("status %d: expected session expired error", code)
		}
		rbNoLeak(t, rawURL, err)
	}
}

func TestSecretURLLoadSingleLineOpenPipe(t *testing.T) {
	t.Parallel()
	pr, pw := io.Pipe()
	defer pr.Close()
	defer pw.Close()

	rawURL := "https://example.invalid" + rbSentinelPath
	go func() {
		_, _ = io.WriteString(pw, "\n  "+rawURL+"  \n")
	}()

	done := make(chan error, 1)
	go func() {
		u, err := secreturl.Load([]string{"kgrun", "probe"}, pr)
		if err != nil {
			done <- err
			return
		}
		if u.String() != secreturl.Redacted {
			done <- io.ErrShortBuffer
			return
		}
		done <- nil
	}()

	select {
	case err := <-done:
		if err != nil {
			rbNoLeak(t, rawURL, err)
			t.Fatalf("Load open pipe failed: %v", err)
		}
	case <-time.After(2 * time.Second):
		t.Fatalf("secreturl.Load blocked waiting for EOF on open pipe")
	}
}
