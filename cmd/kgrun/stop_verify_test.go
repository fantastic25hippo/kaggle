package main

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestCheckHealthDownFailsClosedOnExpiredContextAndTimeouts(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "MOCK_IV_1.MOCK_CT_2.MOCK_TAG_3"
	secPath := "/k/99999999/" + jwe + "/proxy"

	t.Run("expired_parent_context", func(t *testing.T) {
		var calls atomic.Int32
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			calls.Add(1)
			w.WriteHeader(http.StatusBadGateway)
		}))
		defer srv.Close()
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer cancel()
		if checkHealthDown(ctx, sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on expired parent context; want false (fail closed)")
		}
		if calls.Load() != 0 {
			t.Fatalf("expected 0 HTTP calls on expired parent context, got %d", calls.Load())
		}
	})

	t.Run("canceled_parent_context", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusBadGateway)
		}))
		defer srv.Close()
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if checkHealthDown(ctx, sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on canceled parent context; want false (fail closed)")
		}
	})

	t.Run("context_deadline_exceeded", func(t *testing.T) {
		release := make(chan struct{})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-release:
			case <-r.Context().Done():
			}
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(func() { close(release) })
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
		defer cancel()
		if checkHealthDown(ctx, sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on context deadline exceeded; want false (fail closed)")
		}
	})

	t.Run("http_client_transport_timeout", func(t *testing.T) {
		release := make(chan struct{})
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			select {
			case <-release:
			case <-r.Context().Done():
			}
		}))
		t.Cleanup(srv.Close)
		t.Cleanup(func() { close(release) })
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		hc := &http.Client{Timeout: 80 * time.Millisecond}
		if checkHealthDown(context.Background(), sec, hc) {
			t.Fatalf("checkHealthDown returned true on HTTP client timeout; want false (fail closed)")
		}
	})

	t.Run("http_502_is_down_and_http_200_is_up", func(t *testing.T) {
		var status atomic.Int32
		status.Store(http.StatusBadGateway)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(int(status.Load()))
		}))
		defer srv.Close()
		sec, err := secreturl.Parse(srv.URL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		if !checkHealthDown(context.Background(), sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned false on HTTP 502; want true")
		}
		status.Store(http.StatusOK)
		if checkHealthDown(context.Background(), sec, srv.Client()) {
			t.Fatalf("checkHealthDown returned true on HTTP 200; want false")
		}
	})

	t.Run("connection_refused_is_down", func(t *testing.T) {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {}))
		closedURL := srv.URL
		srv.Close()
		sec, err := secreturl.Parse(closedURL + secPath)
		if err != nil {
			t.Fatal(err)
		}
		if !checkHealthDown(context.Background(), sec, &http.Client{Timeout: time.Second}) {
			t.Fatalf("checkHealthDown returned false on connection refused; want true")
		}
	})
}

type mockTeardownCfg struct {
	kernels       []string
	keepAfterDel  bool
	stallDelete   bool
	stallShutdown bool
	// R4 dying-server simulation (zero values preserve legacy behavior).
	firstListStatus   int  // if != 0, first GET /api/kernels returns this status
	secondList404     bool // second GET /api/kernels returns 404
	shutdownStatus    int  // if != 0, POST /api/shutdown returns this status
	shutdownDrop      bool // POST /api/shutdown hijacks and closes (EOF/reset)
	goneAfterShutdown bool // GET /api/kernels after shutdown POST returns 404
}

func mockTeardownServer(t *testing.T, cfg mockTeardownCfg) (*secreturl.SecretURL, string, string, *atomic.Int32, *atomic.Int32) {
	t.Helper()
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TD_IV_1.TD_CT_2.TD_TAG_3"
	secPath := "/k/66666666/" + jwe + "/proxy"
	var mu sync.Mutex
	active := append([]string(nil), cfg.kernels...)
	var delCalls, shutCalls, listCalls atomic.Int32
	var postDeleteListed atomic.Bool
	release := make(chan struct{})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
			n := listCalls.Add(1)
			if cfg.firstListStatus != 0 && n == 1 {
				w.WriteHeader(cfg.firstListStatus)
				return
			}
			// First list after a successful delete (executeStop also lists
			// once before teardown, so key off delCalls, not raw call n).
			if cfg.secondList404 && delCalls.Load() > 0 && postDeleteListed.CompareAndSwap(false, true) {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			if cfg.goneAfterShutdown && shutCalls.Load() > 0 {
				w.WriteHeader(http.StatusNotFound)
				return
			}
			mu.Lock()
			items := make([]map[string]string, 0, len(active))
			for _, id := range active {
				items = append(items, map[string]string{"id": id})
			}
			mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			_ = json.NewEncoder(w).Encode(items)
		case r.Method == http.MethodDelete && strings.HasPrefix(r.URL.Path, secPath+"/api/kernels/"):
			delCalls.Add(1)
			if cfg.stallDelete {
				<-release
				return
			}
			id := strings.TrimPrefix(r.URL.Path, secPath+"/api/kernels/")
			if !cfg.keepAfterDel {
				mu.Lock()
				next := active[:0]
				for _, cur := range active {
					if cur != id {
						next = append(next, cur)
					}
				}
				active = next
				mu.Unlock()
			}
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodPost && r.URL.Path == secPath+"/api/shutdown":
			shutCalls.Add(1)
			if cfg.stallShutdown {
				<-release
				return
			}
			if cfg.shutdownDrop {
				if hj, ok := w.(http.Hijacker); ok {
					if conn, _, herr := hj.Hijack(); herr == nil {
						_ = conn.Close()
					}
				}
				return
			}
			if cfg.shutdownStatus != 0 {
				w.WriteHeader(cfg.shutdownStatus)
				return
			}
			w.WriteHeader(http.StatusOK)
		case r.URL.Path == secPath+"/proxy/8080/health":
			w.WriteHeader(http.StatusBadGateway)
		case strings.Contains(r.URL.Path, "/channels"):
			hj, ok := w.(http.Hijacker)
			if !ok {
				return
			}
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer func() { _ = conn.Close() }()
			handleMockStopWS(conn, rw, r.Header.Get("Sec-WebSocket-Key"), `{"pid":0,"dmon_pid":0}`, "0\n0\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(srv.Close)
	t.Cleanup(func() { close(release) })
	sec, err := secreturl.Parse(srv.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	return sec, jwe, secPath, &delCalls, &shutCalls
}

func handleMockStopWS(conn net.Conn, rw *bufio.ReadWriter, key, bootJSON, vramOut string) {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
	_ = rw.Flush()
	raw, err := readStopMockFrame(rw.Reader)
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
	_ = json.Unmarshal(raw, &req)
	mi := strings.Index(req.Content.Code, "__KGRUN_EXIT_")
	marker := req.Content.Code[mi : mi+strings.Index(req.Content.Code[mi:], ":")+1]
	bStart := strings.Index(req.Content.Code, "b64decode('") + len("b64decode('")
	bEnd := strings.Index(req.Content.Code[bStart:], "'")
	scriptBytes, _ := base64.StdEncoding.DecodeString(req.Content.Code[bStart : bStart+bEnd])
	script := string(scriptBytes)

	out := ""
	switch {
	case strings.Contains(script, "__KGRUN_STOP_"):
		// Atomic #54 stop script: reply STOP_EC + nonce-delimited VRAM block.
		ecLine := "STOP_EC:0:0\n"
		if strings.Contains(bootJSON, `"pid":0`) {
			ecLine = "STOP_EC:2:2\n"
		}
		si := strings.Index(script, "__KGRUN_STOP_")
		rest := script[si:]
		pfx := rest[:strings.Index(rest, "VRAM_BEGIN")]
		out = ecLine + pfx + "VRAM_BEGIN\n" + vramOut + "\n" + pfx + "VRAM_END\n"
	case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
		out = bootJSON
	case strings.Contains(script, "nvidia-smi"):
		out = vramOut
	}
	writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "stream"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"name": "stdout", "text": out + "\n" + marker + "0\n"}})
	writeStopMockFrame(conn, map[string]any{"channel": "shell", "header": map[string]any{"msg_type": "execute_reply"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"status": "ok"}})
	writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "status"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"execution_state": "idle"}})
}

func TestExecuteStopJupyterTeardownAndKeepKernel(t *testing.T) {
	t.Run("deletes_all_kernels_and_shuts_down_server", func(t *testing.T) {
		sec, _, _, delCalls, shutCalls := mockTeardownServer(t, mockTeardownCfg{kernels: []string{"k-1", "k-2"}})
		res := executeStop(context.Background(), sec, stopOptions{
			timeout: 5 * time.Second, vramTimeout: 5 * time.Second,
			baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
		})
		if !res.Stopped || !res.HealthDown || res.KernelKept || !res.ServerShutdown || res.KernelsDeleted != 2 || res.KernelsRemaining != 0 {
			t.Fatalf("unexpected teardown result: %+v", res)
		}
		if delCalls.Load() != 2 || shutCalls.Load() != 1 {
			t.Fatalf("expected 2 deletes and 1 shutdown, got %d / %d", delCalls.Load(), shutCalls.Load())
		}
	})

	t.Run("keep_kernel_skips_delete_and_shutdown", func(t *testing.T) {
		sec, _, _, delCalls, shutCalls := mockTeardownServer(t, mockTeardownCfg{kernels: []string{"k-1"}})
		res := executeStop(context.Background(), sec, stopOptions{
			keepKernel: true, timeout: 5 * time.Second, vramTimeout: 5 * time.Second,
			baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
		})
		if !res.Stopped || !res.HealthDown || !res.KernelKept || res.ServerShutdown || res.KernelsDeleted != 0 {
			t.Fatalf("unexpected keep-kernel result: %+v", res)
		}
		if delCalls.Load() != 0 || shutCalls.Load() != 0 {
			t.Fatalf("expected 0 deletes and 0 shutdowns, got %d / %d", delCalls.Load(), shutCalls.Load())
		}
		if len(res.VRAMUsedMiB) != 2 || res.VRAMUsedMiB[0] != 0 || res.VRAMUsedMiB[1] != 0 {
			t.Fatalf("expected [0 0] VRAM proof, got %v", res.VRAMUsedMiB)
		}
	})

	t.Run("fails_when_kernels_remain", func(t *testing.T) {
		sec, _, _, _, shutCalls := mockTeardownServer(t, mockTeardownCfg{kernels: []string{"k-1"}, keepAfterDel: true})
		res := executeStop(context.Background(), sec, stopOptions{
			timeout: 5 * time.Second, vramTimeout: 5 * time.Second,
			baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
		})
		if res.Stopped || res.KernelsRemaining != 1 || res.ServerShutdown || shutCalls.Load() != 0 || res.Error == "" {
			t.Fatalf("expected Stopped=false when kernels remain, got %+v", res)
		}
	})
}

func TestExecuteStopStalledJupyterShutdownRespectsTimeout(t *testing.T) {
	cases := []struct {
		name string
		cfg  mockTeardownCfg
	}{
		{name: "stalled_delete", cfg: mockTeardownCfg{kernels: []string{"k-1"}, stallDelete: true}},
		{name: "stalled_shutdown", cfg: mockTeardownCfg{kernels: []string{"k-1"}, stallShutdown: true}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sec, jwe, secPath, _, _ := mockTeardownServer(t, tc.cfg)
			start := time.Now()
			res := executeStop(context.Background(), sec, stopOptions{
				timeout: 300 * time.Millisecond, vramTimeout: 300 * time.Millisecond,
				baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
			})
			if elapsed := time.Since(start); elapsed > 1500*time.Millisecond {
				t.Fatalf("%s exceeded timeout cap: %v", tc.name, elapsed)
			}
			if res.Stopped || res.Error == "" {
				t.Fatalf("expected Stopped=false with error, got %+v", res)
			}
			if strings.Contains(res.Error, jwe) || strings.Contains(res.Error, secPath) {
				t.Fatalf("secret leaked in error: %q", res.Error)
			}
		})
	}
}

func TestIsShutdownDrop(t *testing.T) {
	cases := []struct {
		name string
		err  error
		want bool
	}{
		{"nil", nil, false},
		{"session_expired", jws.ErrSessionExpired, true},
		{"eof_wrapped", fmt.Errorf("post: %w", io.EOF), true},
		{"unexpected_eof", fmt.Errorf("read: %w", io.ErrUnexpectedEOF), true},
		{"econnreset", fmt.Errorf("read: %w", syscall.ECONNRESET), true},
		{"econnrefused", fmt.Errorf("dial: %w", syscall.ECONNREFUSED), true},
		{"scrubbed_eof_message", errors.New(`Post "[REDACTED]": EOF`), true},
		{"scrubbed_reset_message", errors.New("read tcp: connection reset by peer"), true},
		{"deadline", context.DeadlineExceeded, false},
		{"canceled", context.Canceled, false},
		{"status_500", errors.New("POST /api/shutdown returned 500"), false},
		{"dial_timeout", errors.New("dial tcp 10.0.0.1:443: i/o timeout"), false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isShutdownDrop(tc.err); got != tc.want {
				t.Fatalf("isShutdownDrop(%v) = %v, want %v", tc.err, got, tc.want)
			}
		})
	}
}

// R4 dying-server regression (live T4x2 @ b4e095c): teardown succeeded
// (VRAM [0,0], kernels_deleted=1, remaining=0) but POST /api/shutdown on
// the dying server returned 404 -> ErrSessionExpired -> stop exit=1.
// Shutdown only counts when a fail-closed ListKernels probe also drops.
func TestExecuteStopDyingServerTeardown(t *testing.T) {
	stopOpts := func() stopOptions {
		return stopOptions{
			timeout: 5 * time.Second, vramTimeout: 5 * time.Second,
			baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
		}
	}
	cases := []struct {
		name        string
		cfg         mockTeardownCfg
		wantStopped bool
		wantShut    bool
		wantDeleted int
		wantShutN   int32
	}{
		{"shutdown404_confirm404", mockTeardownCfg{kernels: []string{"k-1"}, shutdownStatus: 404, goneAfterShutdown: true}, true, true, 1, 1},
		{"shutdown403_confirm404", mockTeardownCfg{kernels: []string{"k-1"}, shutdownStatus: 403, goneAfterShutdown: true}, true, true, 1, 1},
		{"shutdown404_server_alive", mockTeardownCfg{kernels: []string{"k-1"}, shutdownStatus: 404}, false, false, 1, 1},
		{"shutdown403_server_alive", mockTeardownCfg{kernels: []string{"k-1"}, shutdownStatus: 403}, false, false, 1, 1},
		{"shutdown500_failclosed", mockTeardownCfg{kernels: []string{"k-1"}, shutdownStatus: 500, goneAfterShutdown: true}, false, false, 1, 1},
		{"shutdown_drop_confirm404", mockTeardownCfg{kernels: []string{"k-1"}, shutdownDrop: true, goneAfterShutdown: true}, true, true, 1, 1},
		{"shutdown_drop_server_alive", mockTeardownCfg{kernels: []string{"k-1"}, shutdownDrop: true}, false, false, 1, 1},
		{"first_list404_failclosed", mockTeardownCfg{kernels: []string{"k-1"}, firstListStatus: 404, goneAfterShutdown: true}, false, false, 0, 0},
		{"second_list404_after_delete", mockTeardownCfg{kernels: []string{"k-1"}, secondList404: true}, true, true, 1, 0},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sec, _, _, _, shutCalls := mockTeardownServer(t, tc.cfg)
			res := executeStop(context.Background(), sec, stopOpts())
			if res.Stopped != tc.wantStopped || res.ServerShutdown != tc.wantShut || res.KernelsDeleted != tc.wantDeleted {
				t.Fatalf("got Stopped=%v ServerShutdown=%v Deleted=%d Remaining=%d Error=%q, want Stopped=%v ServerShutdown=%v Deleted=%d",
					res.Stopped, res.ServerShutdown, res.KernelsDeleted, res.KernelsRemaining, res.Error, tc.wantStopped, tc.wantShut, tc.wantDeleted)
			}
			if shutCalls.Load() != tc.wantShutN {
				t.Fatalf("shutdown calls = %d, want %d", shutCalls.Load(), tc.wantShutN)
			}
			if tc.wantStopped && res.Error != "" {
				t.Fatalf("expected empty Error on success, got %q", res.Error)
			}
			if !tc.wantStopped && res.Error == "" {
				t.Fatalf("expected non-empty Error on fail-closed stop")
			}
			if tc.wantShut && res.KernelsRemaining != 0 {
				t.Fatalf("expected KernelsRemaining=0 on shutdown, got %d", res.KernelsRemaining)
			}
		})
	}
}
