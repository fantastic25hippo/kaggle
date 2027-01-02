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
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestStopAtomicScriptNoSleepOneAndFastExit(t *testing.T) {
	opts := stopOptions{vramTimeout: 100 * time.Millisecond, baselineMiB: 256, allowEmptyVRAM: true}
	nonce := "faststop01"
	script := stopAtomicScript(opts, nonce)
	if strings.Contains(script, "sleep 1") {
		t.Fatalf("stopAtomicScript must not contain unconditional 'sleep 1' calls:\n%s", script)
	}

	// Spawn two real processes (engine + dmon) that exit immediately on SIGTERM.
	engCmd := exec.Command("bash", "-c", "exec sleep 30", "fake-engine")
	engCmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := engCmd.Start(); err != nil {
		t.Fatal(err)
	}
	engPID := engCmd.Process.Pid
	engDone := make(chan struct{})
	go func() { _ = engCmd.Wait(); close(engDone) }()
	t.Cleanup(func() {
		_ = syscall.Kill(-engPID, syscall.SIGKILL)
		<-engDone
	})

	dmonCmd := exec.Command("bash", "-c", "exec sleep 30", "fake-dmon")
	if err := dmonCmd.Start(); err != nil {
		t.Fatal(err)
	}
	dmonPID := dmonCmd.Process.Pid
	dmonDone := make(chan struct{})
	go func() { _ = dmonCmd.Wait(); close(dmonDone) }()
	t.Cleanup(func() {
		_ = dmonCmd.Process.Kill()
		<-dmonDone
	})

	// Wait briefly so exec replaces bash with sleep.
	time.Sleep(30 * time.Millisecond)

	dir := t.TempDir()
	bootPath := filepath.Join(dir, "boot.json")
	dmonPath := filepath.Join(dir, "dmon.pid")
	bootJSON, _ := json.Marshal(stopTestBoot{
		PID:              engPID,
		PGID:             engPID,
		PIDStartTime:     testProcStarttime(t, engPID),
		CmdlineMatch:     "sleep",
		DmonPID:          dmonPID,
		DmonStart:        testProcStarttime(t, dmonPID),
		DmonCmdlineMatch: "sleep",
	})
	if err := os.WriteFile(bootPath, bootJSON, 0o600); err != nil {
		t.Fatal(err)
	}

	runScript := strings.ReplaceAll(script, "/tmp/kgrun/state/boot.json", bootPath)
	runScript = strings.ReplaceAll(runScript, "/tmp/kgrun/state/dmon.pid", dmonPath)

	start := time.Now()
	out, err := exec.Command("bash", "-c", runScript).CombinedOutput()
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("stopAtomicScript failed: %v\n%s", err, out)
	}
	ke, kd, refused, _, _, vramOK := parseStopAtomicOutput(string(out), nonce, opts)
	if !ke || !kd || refused || !vramOK {
		t.Fatalf("expected ke=true kd=true refused=false vramOK=true, got ke=%v kd=%v refused=%v vramOK=%v\n%s", ke, kd, refused, vramOK, out)
	}
	// Previously two unconditional `sleep 1` calls guaranteed >= 2000ms.
	if elapsed >= 800*time.Millisecond {
		t.Fatalf("fast exit polling took %v, expected < 800ms (no 2s sleep 1)", elapsed)
	}
}

func TestParseStopAtomicHealthFailClosed(t *testing.T) {
	nonce := "hlth01"
	pfx := stopSectionPrefix(nonce)
	cases := []struct {
		name      string
		stdout    string
		wantKnown bool
		wantDown  bool
	}{
		{"conn_refused", pfx + "HEALTH:7:000\n", true, true},
		{"http_502", pfx + "HEALTH:0:502\n", true, true},
		{"http_200_still_up", pfx + "HEALTH:0:200\n", true, false},
		{"curl_timeout_fail_closed", pfx + "HEALTH:28:000\n", false, false},
		{"curl_missing_fail_closed", pfx + "HEALTH:127:\n", false, false},
		{"absent_line", "STOP_EC:0:0\n", false, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			known, down := parseStopAtomicHealth(tc.stdout, nonce)
			if known != tc.wantKnown || down != tc.wantDown {
				t.Fatalf("parseStopAtomicHealth(%q) = (%v, %v), want (%v, %v)", tc.stdout, known, down, tc.wantKnown, tc.wantDown)
			}
		})
	}
}

func TestExecuteStopConcurrentKernelDeleteAndLocalHealth(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..CONC_IV.CONC_CT.CONC_TAG"
	secPath := "/k/77777777/" + jwe + "/proxy"

	var (
		mu             sync.Mutex
		active         = []string{"k-1", "k-2"}
		remoteHealth   atomic.Int32
		delInFlight    atomic.Int32
		maxDelInFlight atomic.Int32
		bothDeleting   = make(chan struct{})
		delOnce        sync.Once
		delArrived     atomic.Int32
	)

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
			cur := delInFlight.Add(1)
			for {
				prev := maxDelInFlight.Load()
				if cur <= prev || maxDelInFlight.CompareAndSwap(prev, cur) {
					break
				}
			}
			if delArrived.Add(1) >= 2 {
				delOnce.Do(func() { close(bothDeleting) })
			}
			select {
			case <-bothDeleting:
			case <-time.After(500 * time.Millisecond):
			}
			delInFlight.Add(-1)
			id := strings.TrimPrefix(r.URL.Path, secPath+"/api/kernels/")
			mu.Lock()
			next := active[:0]
			for _, curID := range active {
				if curID != id {
					next = append(next, curID)
				}
			}
			active = next
			mu.Unlock()
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodPost && r.URL.Path == secPath+"/api/shutdown":
			w.WriteHeader(http.StatusOK)
		case r.URL.Path == secPath+"/proxy/8080/health":
			remoteHealth.Add(1)
			w.WriteHeader(http.StatusBadGateway)
		case strings.Contains(r.URL.Path, "/channels"):
			hj := w.(http.Hijacker)
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			handleMockStopWSWithHealth(conn, rw, r.Header.Get("Sec-WebSocket-Key"), "0\n0\n", "7:000")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	res := executeStop(context.Background(), sec, stopOptions{
		timeout: 5 * time.Second, vramTimeout: 5 * time.Second,
		baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
	})
	if !res.Stopped || !res.HealthDown || res.KernelsDeleted != 2 || !res.ServerShutdown {
		t.Fatalf("unexpected stop result: %+v", res)
	}
	if maxDelInFlight.Load() < 2 {
		t.Fatalf("expected concurrent DeleteKernel calls (maxDelInFlight=%d)", maxDelInFlight.Load())
	}
	if remoteHealth.Load() != 0 {
		t.Fatalf("expected 0 remote /proxy/8080/health calls when stopAtomicScript confirmed loopback down, got %d", remoteHealth.Load())
	}
}

func handleMockStopWSWithHealth(conn net.Conn, rw *bufio.ReadWriter, key, vramOut, healthToken string) {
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

	si := strings.Index(script, "__KGRUN_STOP_")
	rest := script[si:]
	pfx := rest[:strings.Index(rest, "VRAM_BEGIN")]
	out := "STOP_EC:0:0\n" + pfx + "VRAM_BEGIN\n" + vramOut + "\n" + pfx + "VRAM_END\n" + pfx + "HEALTH:" + healthToken + "\n"
	writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "stream"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"name": "stdout", "text": out + "\n" + marker + "0\n"}})
	writeStopMockFrame(conn, map[string]any{"channel": "shell", "header": map[string]any{"msg_type": "execute_reply"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"status": "ok"}})
	writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "status"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"execution_state": "idle"}})
}
