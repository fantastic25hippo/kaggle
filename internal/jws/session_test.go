package jws_test

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func parseExecCodeAndMsgID(raw []byte) (msgID, code string, err error) {
	var req struct {
		Header struct {
			MsgID string `json:"msg_id"`
		} `json:"header"`
		Content struct {
			Code string `json:"code"`
		} `json:"content"`
	}
	if err := json.Unmarshal(raw, &req); err != nil {
		return "", "", err
	}
	return req.Header.MsgID, req.Content.Code, nil
}

func TestExecPythonReusesSingleWebSocketConsecutivelyAndAnswersIdlePing(t *testing.T) {
	var dials atomic.Int32
	pingAcked := make(chan struct{}, 1)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		dials.Add(1)
		conn, rw, ok := acceptWS(w, r)
		if !ok {
			return
		}
		defer conn.Close()

		reqCount := 0
		for {
			op, raw, err := readClientFrameWithOp(rw.Reader)
			if err != nil {
				return
			}
			if op == 0x8 {
				return
			}
			if op == 0xA {
				if string(raw) == "idle-ping" {
					select {
					case pingAcked <- struct{}{}:
					default:
					}
				}
				continue
			}
			mid, code, err := parseExecCodeAndMsgID(raw)
			if err != nil {
				return
			}
			reqCount++
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": "out:" + code}))
			_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"}))
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
			if reqCount == 1 {
				// Send a Ping while the socket is idle between call 1 and call 2.
				const payload = "idle-ping"
				_, _ = conn.Write(append([]byte{0x89, byte(len(payload))}, payload...))
			}
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	defer client.Close()

	for i := 1; i <= 3; i++ {
		code := fmt.Sprintf("call-%d", i)
		res, err := client.ExecPython(context.Background(), "kid-1", code, 5*time.Second)
		if err != nil {
			t.Fatalf("call %d failed: %v", i, err)
		}
		if res.Stdout != "out:"+code {
			t.Fatalf("call %d stdout=%q, want %q", i, res.Stdout, "out:"+code)
		}
		if i == 1 {
			select {
			case <-pingAcked:
			case <-time.After(2 * time.Second):
				t.Fatal("timed out waiting for Pong to idle Ping")
			}
		}
	}
	if got := dials.Load(); got != 1 {
		t.Fatalf("dials=%d, want 1", got)
	}
}

func TestExecPythonConcurrentReuseAndDemuxWaitsForIdle(t *testing.T) {
	const nCalls = 4
	var dials atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		dials.Add(1)
		conn, rw, ok := acceptWS(w, r)
		if !ok {
			return
		}
		defer conn.Close()

		type reqItem struct {
			mid  string
			code string
		}
		reqs := make([]reqItem, 0, nCalls)
		for len(reqs) < nCalls {
			op, raw, err := readClientFrameWithOp(rw.Reader)
			if err != nil {
				return
			}
			if op != 0x1 {
				continue
			}
			mid, code, err := parseExecCodeAndMsgID(raw)
			if err != nil {
				return
			}
			reqs = append(reqs, reqItem{mid: mid, code: code})
		}

		// Send foreign noise + execute_reply BEFORE iopub stream and idle, in reverse order.
		_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", "foreign-msg", map[string]any{"name": "stdout", "text": "FOREIGN"}))
		for i := nCalls - 1; i >= 0; i-- {
			_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", reqs[i].mid, map[string]any{"status": "ok"}))
		}
		for i := 0; i < nCalls; i++ {
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", reqs[i].mid, map[string]any{"name": "stdout", "text": "part1:" + reqs[i].code + "|"}))
		}
		for i := nCalls - 1; i >= 0; i-- {
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", reqs[i].mid, map[string]any{"name": "stdout", "text": "part2:" + reqs[i].code}))
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", reqs[i].mid, map[string]any{"execution_state": "idle"}))
		}
		// Keep connection open until client closes.
		_, _, _ = readClientFrameWithOp(rw.Reader)
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + testPath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	defer client.Close()

	var wg sync.WaitGroup
	errs := make(chan error, nCalls)
	for i := 0; i < nCalls; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			code := fmt.Sprintf("worker-%d", idx)
			res, err := client.ExecPython(context.Background(), "kid-1", code, 5*time.Second)
			if err != nil {
				errs <- fmt.Errorf("worker %d: %w", idx, err)
				return
			}
			want := "part1:" + code + "|part2:" + code
			if res.Stdout != want {
				errs <- fmt.Errorf("worker %d stdout=%q want=%q", idx, res.Stdout, want)
			}
		}(i)
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Fatal(err)
	}
	if got := dials.Load(); got != 1 {
		t.Fatalf("dials=%d, want 1 for concurrent ExecPython calls", got)
	}
}

func TestExecPythonAutoReconnectAfterIdleDropAndNoRetryOnMidExecDrop(t *testing.T) {
	t.Run("idle_drop_reconnects_once", func(t *testing.T) {
		var dials atomic.Int32
		conn1Closed := make(chan struct{})

		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			d := dials.Add(1)
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			mid, code, err := readExecCode(rw.Reader)
			if err != nil {
				return
			}
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": fmt.Sprintf("dial%d:%s", d, code)}))
			_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"}))
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
			if d == 1 {
				// Simulate proxy dropping the idle socket immediately after call 1.
				_, _ = conn.Write([]byte{0x88, 0x00})
				_ = conn.Close()
				close(conn1Closed)
				return
			}
			_, _, _ = readClientFrameWithOp(rw.Reader)
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
		defer client.Close()

		res1, err := client.ExecPython(context.Background(), "kid-1", "first", 5*time.Second)
		if err != nil || res1.Stdout != "dial1:first" {
			t.Fatalf("call 1 got (%+v, %v)", res1, err)
		}
		<-conn1Closed
		time.Sleep(20 * time.Millisecond)

		res2, err := client.ExecPython(context.Background(), "kid-1", "second", 5*time.Second)
		if err != nil || res2.Stdout != "dial2:second" {
			t.Fatalf("call 2 after idle drop got (%+v, %v)", res2, err)
		}
		if got := dials.Load(); got != 2 {
			t.Fatalf("dials=%d, want 2", got)
		}
	})

	t.Run("mid_exec_drop_returns_error_without_retry", func(t *testing.T) {
		var dials atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.HasPrefix(r.URL.Path, testPath+"/api/kernels/kid-1/channels") {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			dials.Add(1)
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			// Call 1 succeeds.
			mid, _, err := readExecCode(rw.Reader)
			if err != nil {
				return
			}
			_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"}))
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
			// Call 2 arrives on warm socket, starts executing (status: busy), then server drops mid-execution.
			mid2, _, err := readExecCode(rw.Reader)
			if err != nil {
				return
			}
			_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid2, map[string]any{"execution_state": "busy"}))
			_ = conn.Close()
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
		defer client.Close()

		if _, err := client.ExecPython(context.Background(), "kid-1", "first", 5*time.Second); err != nil {
			t.Fatalf("call 1 failed: %v", err)
		}
		if _, err := client.ExecPython(context.Background(), "kid-1", "second", 5*time.Second); err == nil {
			t.Fatal("expected error on mid-execution drop, got nil")
		}
		if got := dials.Load(); got != 1 {
			t.Fatalf("dials=%d, want 1 (mid-execution drop must not retry)", got)
		}
	})

	t.Run("session_expired_fails_immediately_without_retry", func(t *testing.T) {
		var dials atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			dials.Add(1)
			w.Header().Set("Location", "https://www.kaggle.com/account/login")
			w.WriteHeader(http.StatusFound)
		}))
		defer srv.Close()

		sec, _ := secreturl.Parse(srv.URL + testPath)
		client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
		defer client.Close()

		_, err := client.ExecPython(context.Background(), "kid-1", "x", 5*time.Second)
		if !errors.Is(err, jws.ErrSessionExpired) {
			t.Fatalf("err=%v, want ErrSessionExpired", err)
		}
		if got := dials.Load(); got != 1 {
			t.Fatalf("dials=%d, want 1 (ErrSessionExpired must not retry)", got)
		}
	})
}

func TestExecPythonTimeoutResetsSocketAndEvictionsCloseSessions(t *testing.T) {
	var dials atomic.Int32
	var interrupted atomic.Int32

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/interrupt"):
			interrupted.Add(1)
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodDelete && strings.Contains(r.URL.Path, "/api/kernels/"):
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/api/shutdown"):
			w.WriteHeader(http.StatusOK)
		case strings.Contains(r.URL.Path, "/channels"):
			dials.Add(1)
			conn, rw, ok := acceptWS(w, r)
			if !ok {
				return
			}
			defer conn.Close()
			for {
				op, raw, err := readClientFrameWithOp(rw.Reader)
				if err != nil || op == 0x8 {
					return
				}
				if op != 0x1 {
					continue
				}
				mid, code, err := parseExecCodeAndMsgID(raw)
				if err != nil {
					return
				}
				if code == "hang" {
					// Stall until client closes socket on timeout.
					_, _, _ = readClientFrameWithOp(rw.Reader)
					return
				}
				_ = writeServerTextFrame(conn, jupyterMsg("iopub", "stream", mid, map[string]any{"name": "stdout", "text": "ok:" + code}))
				_ = writeServerTextFrame(conn, jupyterMsg("shell", "execute_reply", mid, map[string]any{"status": "ok"}))
				_ = writeServerTextFrame(conn, jupyterMsg("iopub", "status", mid, map[string]any{"execution_state": "idle"}))
			}
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec, _ := secreturl.Parse(srv.URL + testPath)
	client := jws.New(sec, sec.HTTPClient(nil, 5*time.Second))
	defer client.Close()

	// Warm kid-1 (dial 1).
	if res, err := client.ExecPython(context.Background(), "kid-1", "a", 5*time.Second); err != nil || res.Stdout != "ok:a" {
		t.Fatalf("warm call failed: (%+v, %v)", res, err)
	}
	// Timeout on kid-1 must interrupt and reset socket.
	if res, err := client.ExecPython(context.Background(), "kid-1", "hang", 50*time.Millisecond); err == nil || res == nil || !res.TimedOut {
		t.Fatalf("expected timeout, got (%+v, %v)", res, err)
	}
	if interrupted.Load() != 1 {
		t.Fatalf("interrupted=%d, want 1", interrupted.Load())
	}
	// Subsequent call on kid-1 must dial fresh (dial 2) and succeed.
	if res, err := client.ExecPython(context.Background(), "kid-1", "b", 5*time.Second); err != nil || res.Stdout != "ok:b" {
		t.Fatalf("post-timeout call failed: (%+v, %v)", res, err)
	}
	if got := dials.Load(); got != 2 {
		t.Fatalf("dials=%d, want 2 after timeout reset", got)
	}

	// Warm kid-2 (dial 3).
	if _, err := client.ExecPython(context.Background(), "kid-2", "c", 5*time.Second); err != nil {
		t.Fatalf("kid-2 call failed: %v", err)
	}
	// DeleteKernel("kid-1") evicts kid-1 only; kid-2 stays cached.
	if err := client.DeleteKernel(context.Background(), "kid-1"); err != nil {
		t.Fatalf("DeleteKernel failed: %v", err)
	}
	if _, err := client.ExecPython(context.Background(), "kid-2", "d", 5*time.Second); err != nil {
		t.Fatalf("kid-2 reuse failed: %v", err)
	}
	if got := dials.Load(); got != 3 {
		t.Fatalf("dials=%d, want 3 (kid-2 should stay cached after DeleteKernel(kid-1))", got)
	}
	if _, err := client.ExecPython(context.Background(), "kid-1", "e", 5*time.Second); err != nil {
		t.Fatalf("kid-1 redial failed: %v", err)
	}
	if got := dials.Load(); got != 4 {
		t.Fatalf("dials=%d, want 4 after DeleteKernel(kid-1)", got)
	}

	// ShutdownServer evicts all sessions.
	if err := client.ShutdownServer(context.Background()); err != nil {
		t.Fatalf("ShutdownServer failed: %v", err)
	}
	if _, err := client.ExecPython(context.Background(), "kid-2", "f", 5*time.Second); err != nil {
		t.Fatalf("kid-2 post-shutdown failed: %v", err)
	}
	if got := dials.Load(); got != 5 {
		t.Fatalf("dials=%d, want 5 after ShutdownServer", got)
	}

	// Close() evicts all sessions.
	_ = client.Close()
	if _, err := client.ExecPython(context.Background(), "kid-2", "g", 5*time.Second); err != nil {
		t.Fatalf("kid-2 post-close failed: %v", err)
	}
	if got := dials.Load(); got != 6 {
		t.Fatalf("dials=%d, want 6 after Close()", got)
	}
}

func readExecCode(br *bufio.Reader) (string, string, error) {
	for {
		op, raw, err := readClientFrameWithOp(br)
		if err != nil {
			return "", "", err
		}
		if op == 0x1 {
			return parseExecCodeAndMsgID(raw)
		}
	}
}
