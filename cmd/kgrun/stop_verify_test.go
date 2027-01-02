package main

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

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
}

func mockTeardownServer(t *testing.T, cfg mockTeardownCfg) (*secreturl.SecretURL, string, string, *atomic.Int32, *atomic.Int32) {
	t.Helper()
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TD_IV_1.TD_CT_2.TD_TAG_3"
	secPath := "/k/66666666/" + jwe + "/proxy"
	var mu sync.Mutex
	active := append([]string(nil), cfg.kernels...)
	var delCalls, shutCalls atomic.Int32
	release := make(chan struct{})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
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
			defer conn.Close()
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
