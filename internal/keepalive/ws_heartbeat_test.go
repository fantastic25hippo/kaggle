package keepalive

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func wsAcceptKey(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func acceptTestWS(w http.ResponseWriter, r *http.Request) (net.Conn, *bufio.ReadWriter, bool) {
	hj, ok := w.(http.Hijacker)
	if !ok {
		return nil, nil, false
	}
	conn, rw, err := hj.Hijack()
	if err != nil {
		return nil, nil, false
	}
	_, _ = rw.WriteString(
		"HTTP/1.1 101 Switching Protocols\r\n" +
			"Upgrade: websocket\r\n" +
			"Connection: Upgrade\r\n" +
			"Sec-WebSocket-Accept: " + wsAcceptKey(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n",
	)
	_ = rw.Flush()
	return conn, rw, true
}

func readTestWSFrame(br *bufio.Reader) ([]byte, error) {
	var h [14]byte
	if _, err := io.ReadFull(br, h[:2]); err != nil {
		return nil, err
	}
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		if _, err := io.ReadFull(br, h[2:4]); err != nil {
			return nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	} else if ln == 127 {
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
	data := make([]byte, ln)
	if _, err := io.ReadFull(br, data); err != nil {
		return nil, err
	}
	if masked {
		for i := range data {
			data[i] ^= h[10+i%4]
		}
	}
	return data, nil
}

func writeTestWSText(w io.Writer, msg any) error {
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

func replyWSExecOK(rw *bufio.ReadWriter, msgID string) {
	_ = writeTestWSText(rw, map[string]any{
		"channel":       "shell",
		"header":        map[string]any{"msg_type": "execute_reply"},
		"parent_header": map[string]any{"msg_id": msgID},
		"content":       map[string]any{"status": "ok"},
	})
	_ = writeTestWSText(rw, map[string]any{
		"channel":       "iopub",
		"header":        map[string]any{"msg_type": "status"},
		"parent_header": map[string]any{"msg_id": msgID},
		"content":       map[string]any{"execution_state": "idle"},
	})
	_ = rw.Flush()
}

func TestParseMode(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		in      string
		want    Mode
		wantErr bool
	}{
		{in: "ws", want: ModeWS},
		{in: " WS ", want: ModeWS},
		{in: "rest", want: ModeREST},
		{in: "REST", want: ModeREST},
		{in: "", wantErr: true},
		{in: "websocket", wantErr: true},
		{in: "invalid", wantErr: true},
	} {
		got, err := ParseMode(tc.in)
		if tc.wantErr {
			if err == nil {
				t.Errorf("ParseMode(%q) = %q, nil; want error", tc.in, got)
			}
			continue
		}
		if err != nil || got != tc.want {
			t.Errorf("ParseMode(%q) = (%q, %v), want (%q, nil)", tc.in, got, err, tc.want)
		}
	}
}

func TestKeeperWSExecuteRequestAndRESTFallbackResume(t *testing.T) {
	t.Parallel()
	var kernelsJSON atomic.Value
	kernelsJSON.Store(`[]`)
	var postKernels atomic.Int32
	var wsExecCount atomic.Int32
	var lastCode atomic.Value

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == testBasePath+"/api/kernels" && r.Method == http.MethodPost:
			postKernels.Add(1)
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"id":"should-not-create"}`))
		case r.URL.Path == testBasePath+"/api/kernels" && r.Method == http.MethodGet:
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(kernelsJSON.Load().(string)))
		case strings.HasPrefix(r.URL.Path, testBasePath+"/api/kernels/kid-1/channels"):
			conn, rw, ok := acceptTestWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			raw, err := readTestWSFrame(rw.Reader)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID   string `json:"msg_id"`
					MsgType string `json:"msg_type"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
			}
			if err := json.Unmarshal(raw, &req); err != nil {
				return
			}
			if req.Header.MsgType != "execute_request" {
				t.Errorf("unexpected WS msg_type=%q", req.Header.MsgType)
				return
			}
			lastCode.Store(req.Content.Code)
			wsExecCount.Add(1)
			replyWSExecOK(rw, req.Header.MsgID)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec := mustParseSecret(t, srv.URL+testBasePath)
	probes := make(chan ProbeResult, 8)
	k := New(sec, nil, 15*time.Millisecond, nil, WithOnProbe(func(res ProbeResult) {
		select {
		case probes <- res:
		default:
		}
	}))

	ctx, cancel := context.WithCancel(context.Background())
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	// Phase 1: No active kernel -> automatic REST fallback, zero WS exec, zero POST.
	select {
	case res := <-probes:
		if res.Mode != ModeREST || res.Status != http.StatusOK || res.Err != nil {
			cancel()
			<-done
			t.Fatalf("fallback probe = %+v, want ModeREST 200 nil", res)
		}
	case <-time.After(2 * time.Second):
		cancel()
		<-done
		t.Fatal("timed out waiting for REST fallback probe")
	}
	if wsExecCount.Load() != 0 {
		t.Fatalf("expected 0 WS executions when no kernel exists, got %d", wsExecCount.Load())
	}

	// Phase 2: Kernel becomes active -> Keeper automatically switches to WS execute_request ("pass").
	kernelsJSON.Store(`[{"id":"kid-1","name":"python3","execution_state":"idle"}]`)
	deadline := time.After(2 * time.Second)
	var gotWS ProbeResult
	for {
		select {
		case res := <-probes:
			if res.Mode == ModeWS {
				gotWS = res
				goto doneWS
			}
		case <-deadline:
			cancel()
			<-done
			t.Fatal("timed out waiting for WS heartbeat after kernel appeared")
		}
	}
doneWS:
	cancel()
	<-done

	if gotWS.Status != http.StatusOK || gotWS.Err != nil {
		t.Fatalf("WS probe = %+v, want 200 nil", gotWS)
	}
	if postKernels.Load() != 0 {
		t.Fatalf("Keeper must never POST /api/kernels, got %d", postKernels.Load())
	}
	if wsExecCount.Load() < 1 {
		t.Fatalf("expected >=1 WS execute_request, got %d", wsExecCount.Load())
	}
	if code, _ := lastCode.Load().(string); code != "pass" {
		t.Fatalf("execute_request code = %q, want %q", code, "pass")
	}
}

func TestKeeperExplicitRESTModeSkipsWebSocket(t *testing.T) {
	t.Parallel()
	var wsHits atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == testBasePath+"/api/kernels" && r.Method == http.MethodGet:
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"kid-1"}]`))
		case strings.HasPrefix(r.URL.Path, testBasePath+"/api/kernels/kid-1/channels"):
			wsHits.Add(1)
			w.WriteHeader(http.StatusInternalServerError)
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec := mustParseSecret(t, srv.URL+testBasePath)
	probes := make(chan ProbeResult, 2)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	k := New(sec, nil, 10*time.Millisecond, nil, WithMode(ModeREST), WithOnProbe(func(res ProbeResult) {
		select {
		case probes <- res:
		default:
		}
		cancel()
	}))
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	select {
	case res := <-probes:
		if res.Mode != ModeREST || res.Status != http.StatusOK || res.Err != nil {
			t.Fatalf("REST mode probe = %+v, want ModeREST 200 nil", res)
		}
	case <-time.After(2 * time.Second):
		cancel()
		t.Fatal("timed out waiting for REST mode probe")
	}
	<-done
	if wsHits.Load() != 0 {
		t.Fatalf("explicit REST mode dialed WS %d times, want 0", wsHits.Load())
	}
}

func TestKeeperWSHandshakeSessionExpired(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name        string
		status      int
		contentType string
		location    string
	}{
		{name: "401", status: http.StatusUnauthorized, contentType: "application/json"},
		{name: "403", status: http.StatusForbidden, contentType: "application/json"},
		{name: "404", status: http.StatusNotFound, contentType: "application/json"},
		{name: "302", status: http.StatusFound, location: "/account/login"},
		{name: "200_html", status: http.StatusOK, contentType: "text/html; charset=utf-8"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == testBasePath+"/api/kernels" {
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`[{"id":"kid-exp"}]`))
					return
				}
				if tc.location != "" {
					w.Header().Set("Location", tc.location)
				}
				if tc.contentType != "" {
					w.Header().Set("Content-Type", tc.contentType)
				}
				w.WriteHeader(tc.status)
			}))
			defer srv.Close()

			sec := mustParseSecret(t, srv.URL+testBasePath)
			probes := make(chan ProbeResult, 1)
			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			k := New(sec, nil, 10*time.Millisecond, nil, WithOnProbe(func(res ProbeResult) {
				select {
				case probes <- res:
				default:
				}
				cancel()
			}))
			done := make(chan struct{})
			go func() {
				defer close(done)
				k.Run(ctx)
			}()

			select {
			case res := <-probes:
				if res.Mode != ModeWS {
					t.Fatalf("Mode=%q, want ModeWS", res.Mode)
				}
				if !errors.Is(res.Err, ErrSessionExpired) {
					t.Fatalf("Err=%v, want ErrSessionExpired", res.Err)
				}
			case <-time.After(2 * time.Second):
				cancel()
				t.Fatalf("timed out waiting for WS %s expiry", tc.name)
			}
			<-done
		})
	}
}

func TestKeeperWSTimeoutNeverInterruptsKernel(t *testing.T) {
	t.Parallel()
	var interruptCalls atomic.Int32
	unblock := make(chan struct{})
	defer close(unblock)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == testBasePath+"/api/kernels" && r.Method == http.MethodGet:
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"kid-busy"}]`))
		case r.URL.Path == testBasePath+"/api/kernels/kid-busy/interrupt":
			interruptCalls.Add(1)
			w.WriteHeader(http.StatusNoContent)
		case strings.HasPrefix(r.URL.Path, testBasePath+"/api/kernels/kid-busy/channels"):
			conn, rw, ok := acceptTestWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			_, _ = readTestWSFrame(rw.Reader)
			// Stall without replying to simulate a busy kernel running a user command.
			<-unblock
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec := mustParseSecret(t, srv.URL+testBasePath)
	probes := make(chan ProbeResult, 1)
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	k := New(
		sec,
		nil,
		10*time.Millisecond,
		nil,
		WithProbeTimeout(60*time.Millisecond),
		WithOnProbe(func(res ProbeResult) {
			select {
			case probes <- res:
			default:
			}
			cancel()
		}),
	)
	done := make(chan struct{})
	go func() {
		defer close(done)
		k.Run(ctx)
	}()

	select {
	case res := <-probes:
		if res.Mode != ModeWS || res.Err == nil {
			t.Fatalf("got %+v, want ModeWS timeout error", res)
		}
		if errors.Is(res.Err, ErrSessionExpired) {
			t.Fatalf("timeout must not be ErrSessionExpired: %v", res.Err)
		}
		if strings.Contains(res.Err.Error(), testJWE) || strings.Contains(res.Err.Error(), testBasePath) {
			t.Fatalf("secret leaked in WS timeout error: %v", res.Err)
		}
	case <-time.After(2 * time.Second):
		cancel()
		t.Fatal("timed out waiting for WS heartbeat timeout")
	}
	<-done
	if got := interruptCalls.Load(); got != 0 {
		t.Fatalf("Keeper sent %d interrupt requests on WS timeout, want 0", got)
	}
}
