package main

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func startFakeKgrunProc(t *testing.T) int {
	t.Helper()
	cmd := exec.Command("bash", "-c", `printf "kgrun" > /proc/$$/comm; sleep 30; :`)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
	})
	deadline := time.Now().Add(2 * time.Second)
	for !isKgrunPID(pid) {
		if time.Now().After(deadline) {
			t.Fatalf("fake kgrun pid %d never matched isKgrunPID", pid)
		}
		time.Sleep(10 * time.Millisecond)
	}
	return pid
}

func captureStatusOutput(t *testing.T, args []string) (statusReport, int) {
	t.Helper()
	origStdout := os.Stdout
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	os.Stdout = w
	code := runStatus(append([]string{"kgrun", "status"}, args...), args)
	_ = w.Close()
	os.Stdout = origStdout
	raw, err := io.ReadAll(r)
	_ = r.Close()
	if err != nil {
		t.Fatal(err)
	}
	var rep statusReport
	if err := json.Unmarshal(raw, &rep); err != nil {
		t.Fatalf("decode status JSON (%q): %v", string(raw), err)
	}
	return rep, code
}

func TestRunStatusUsesXDGRuntimeDirAndProbesHealthWithoutCreatingKernel(t *testing.T) {
	xdgDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", xdgDir)
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv(secreturl.EnvVar, "")

	pid := startFakeKgrunProc(t)
	pidPath := filepath.Join(xdgDir, "kgrun.pid")
	if err := os.WriteFile(pidPath, []byte(fmt.Sprintf("%d\n", pid)), 0o600); err != nil {
		t.Fatal(err)
	}

	var localHealthHits atomic.Int32
	localProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			localHealthHits.Add(1)
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer localProxy.Close()
	listenAddr := strings.TrimPrefix(localProxy.URL, "http://")

	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..STAT_IV_1.STAT_CT_2.STAT_TAG_3"
	secPath := "/k/88888888/" + jwe + "/proxy"
	var getKernels, postKernels atomic.Int32
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
			getKernels.Add(1)
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
		case r.Method == http.MethodPost && r.URL.Path == secPath+"/api/kernels":
			postKernels.Add(1)
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"id":"unexpected"}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer remote.Close()

	sec, err := secreturl.Parse(remote.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := secreturl.SaveFile(filepath.Join(xdgDir, "kgrun.url"), sec); err != nil {
		t.Fatal(err)
	}

	rep, code := captureStatusOutput(t, []string{"--listen", listenAddr, "--timeout", "5s"})
	if code != 0 {
		t.Fatalf("expected exit 0, got %d (rep=%+v)", code, rep)
	}
	if rep.LocalProxy.PIDFile != pidPath || rep.LocalProxy.PID != pid || !rep.LocalProxy.Alive || !rep.LocalProxy.Reachable || rep.LocalProxy.HealthStatus != http.StatusOK {
		t.Fatalf("unexpected local_proxy: %+v", rep.LocalProxy)
	}
	if localHealthHits.Load() != 1 || getKernels.Load() != 1 || postKernels.Load() != 0 {
		t.Fatalf("counts health=%d get=%d post=%d, want 1/1/0", localHealthHits.Load(), getKernels.Load(), postKernels.Load())
	}
	if rep.RemoteKernelsCount != 0 || rep.RemoteErr != "" {
		t.Fatalf("unexpected remote fields: count=%d err=%q", rep.RemoteKernelsCount, rep.RemoteErr)
	}
}

func TestRunStatusFailureExitCodes(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..FAIL_IV_1.FAIL_CT_2.FAIL_TAG_3"
	secPath := "/k/77777777/" + jwe + "/proxy"

	// Closed loopback port to test connection refused reliably.
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	closedAddr := ln.Addr().String()
	_ = ln.Close()

	liveProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer liveProxy.Close()
	liveAddr := strings.TrimPrefix(liveProxy.URL, "http://")

	t.Run("dead_pid", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte("999999\n"), 0o600)
		remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`[]`))
		}))
		defer remote.Close()
		sec, _ := secreturl.Parse(remote.URL + secPath)
		_ = secreturl.SaveFile(filepath.Join(xdg, "kgrun.url"), sec)

		rep, code := captureStatusOutput(t, []string{"--listen", liveAddr, "--timeout", "3s"})
		if code != 1 || rep.LocalProxy.Alive || !rep.LocalProxy.Reachable {
			t.Fatalf("expected code=1 alive=false reachable=true, got code=%d rep=%+v", code, rep)
		}
	})

	t.Run("listener_refused", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		pid := startFakeKgrunProc(t)
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte(fmt.Sprintf("%d\n", pid)), 0o600)
		remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			_, _ = w.Write([]byte(`[]`))
		}))
		defer remote.Close()
		sec, _ := secreturl.Parse(remote.URL + secPath)
		_ = secreturl.SaveFile(filepath.Join(xdg, "kgrun.url"), sec)

		rep, code := captureStatusOutput(t, []string{"--listen", closedAddr, "--timeout", "3s"})
		if code != 1 || !rep.LocalProxy.Alive || rep.LocalProxy.Reachable {
			t.Fatalf("expected code=1 alive=true reachable=false, got code=%d rep=%+v", code, rep)
		}
	})

	t.Run("missing_secret", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		pid := startFakeKgrunProc(t)
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte(fmt.Sprintf("%d\n", pid)), 0o600)

		rep, code := captureStatusOutput(t, []string{"--listen", liveAddr, "--timeout", "3s"})
		if code != 1 || rep.RemoteErr == "" {
			t.Fatalf("expected code=1 with remote_error, got code=%d rep=%+v", code, rep)
		}
	})

	t.Run("kernel_list_error_scrubbed", func(t *testing.T) {
		xdg := t.TempDir()
		t.Setenv("XDG_RUNTIME_DIR", xdg)
		t.Setenv("KGRUN_URL_FILE", "")
		t.Setenv(secreturl.EnvVar, "")
		pid := startFakeKgrunProc(t)
		_ = os.WriteFile(filepath.Join(xdg, "kgrun.pid"), []byte(fmt.Sprintf("%d\n", pid)), 0o600)
		remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(http.StatusInternalServerError)
		}))
		defer remote.Close()
		sec, _ := secreturl.Parse(remote.URL + secPath)
		_ = secreturl.SaveFile(filepath.Join(xdg, "kgrun.url"), sec)

		rep, code := captureStatusOutput(t, []string{"--listen", liveAddr, "--timeout", "3s"})
		if code != 1 || rep.RemoteErr == "" {
			t.Fatalf("expected code=1 with remote_error, got code=%d rep=%+v", code, rep)
		}
		if strings.Contains(rep.RemoteErr, jwe) || strings.Contains(rep.RemoteErr, secPath) {
			t.Fatalf("secret leaked in remote_error: %q", rep.RemoteErr)
		}
	})
}

type mockTeardownCfg struct {
	kernels        []string
	keepAfterDel   bool
	stallDelete    bool
	stallShutdown  bool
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
