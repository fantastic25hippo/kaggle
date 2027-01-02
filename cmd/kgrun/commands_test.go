package main

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func testProcStarttime(t *testing.T, pid int) string {
	t.Helper()
	cmd := exec.Command("bash", "-c", fmt.Sprintf(`sed 's/.*) //' /proc/%d/stat | awk '{print $20}'`, pid))
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("read starttime for pid %d: %v", pid, err)
	}
	return strings.TrimSpace(string(out))
}

func waitProcessGone(t *testing.T, cmd *exec.Cmd, pid int) {
	t.Helper()
	done := make(chan error, 1)
	go func() { done <- cmd.Wait() }()
	select {
	case <-done:
	case <-time.After(3 * time.Second):
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Process.Kill()
		t.Fatalf("process %d was not terminated", pid)
	}
	if err := syscall.Kill(pid, 0); err == nil {
		t.Fatalf("process %d still alive after stop script", pid)
	}
}

func runStopAtomicRealBash(t *testing.T, boot stopTestBoot, dmonPath string) (string, string) {
	t.Helper()
	bootJSON, _ := json.Marshal(boot)
	bootPath := filepath.Join(t.TempDir(), "boot.json")
	if err := os.WriteFile(bootPath, bootJSON, 0o600); err != nil {
		t.Fatal(err)
	}
	nonce := "deadbeef02"
	opts := stopOptions{vramTimeout: 100 * time.Millisecond, baselineMiB: 256}
	script := strings.ReplaceAll(stopAtomicScript(opts, nonce), "/tmp/kgrun/state/boot.json", bootPath)
	script = strings.ReplaceAll(script, "/tmp/kgrun/state/dmon.pid", dmonPath)
	out, err := exec.Command("bash", "-c", script).CombinedOutput()
	if err != nil {
		t.Fatalf("atomic stop script failed: %v\n%s", err, out)
	}
	return string(out), nonce
}

func TestStopAtomicScriptStarttimeHandlesCommWithSpaces(t *testing.T) {
	opts := stopOptions{vramTimeout: 100 * time.Millisecond, baselineMiB: 256}
	nonce := "deadbeef02"
	script := stopAtomicScript(opts, nonce)
	if !strings.Contains(script, `sed 's/.*) //' "/proc/$kpid/stat" 2>/dev/null | awk '{print $20}'`) {
		t.Fatalf("stop script must parse starttime via sed/awk field 20:\n%s", script)
	}
	if strings.Contains(script, `awk '{print $22}'`) {
		t.Fatalf("stop script must not use raw awk field 22:\n%s", script)
	}
	if !strings.Contains(script, `rm -f /tmp/kgrun/state/dmon.pid`) {
		t.Fatalf("stop script must remove /tmp/kgrun/state/dmon.pid:\n%s", script)
	}

	cmd := exec.Command("bash", "-c", `printf "a b c" > /proc/$$/comm; sleep 30; :`)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Process.Kill()
	})
	deadline := time.Now().Add(2 * time.Second)
	for {
		comm, _ := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
		if strings.Contains(string(comm), "a b c") {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("process comm did not contain spaces: %q", string(comm))
		}
		time.Sleep(10 * time.Millisecond)
	}
	st := testProcStarttime(t, pid)
	tmpPid := filepath.Join(t.TempDir(), "dmon.pid")
	if err := os.WriteFile(tmpPid, []byte("1\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	out, gotNonce := runStopAtomicRealBash(t, stopTestBoot{
		PID: pid, PGID: pid, PIDStartTime: st, CmdlineMatch: "sleep",
	}, tmpPid)
	ke, kd, refused, _, _, _ := parseStopAtomicOutput(out, gotNonce, opts)
	if !ke || kd || refused {
		t.Fatalf("expected killedEngine only (STOP_EC:0:2), got ke=%v kd=%v refused=%v:\n%s", ke, kd, refused, out)
	}
	if _, err := os.Stat(tmpPid); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("dmon.pid was not removed on stop: %v", err)
	}
	waitProcessGone(t, cmd, pid)
}

func TestStopAtomicScriptKillsDmonAndReportsKilledDmon(t *testing.T) {
	cmd := exec.Command("sleep", "30")
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() { _ = cmd.Process.Kill() })
	st := testProcStarttime(t, pid)
	opts := stopOptions{vramTimeout: 100 * time.Millisecond, baselineMiB: 256}
	script := stopAtomicScript(opts, "deadbeef02")
	if !strings.Contains(script, `check_and_kill "$dpid" 0 "$dst" "$dcmd" 0`) {
		t.Fatalf("stop script missing dmon starttime/cmdline check:\n%s", script)
	}
	out, gotNonce := runStopAtomicRealBash(t, stopTestBoot{
		DmonPID: pid, DmonStart: st, DmonCmdlineMatch: "sleep",
	}, filepath.Join(t.TempDir(), "dmon.pid"))
	ke, kd, refused, _, _, _ := parseStopAtomicOutput(out, gotNonce, opts)
	if ke || !kd || refused {
		t.Fatalf("expected killedDmon only (STOP_EC:2:0), got ke=%v kd=%v refused=%v:\n%s", ke, kd, refused, out)
	}
	waitProcessGone(t, cmd, pid)
}

func TestIsKgrunNamePrefixCollisions(t *testing.T) {
	cases := map[string]bool{
		"kgrun":        true,
		"kgrun-pr25":   true,
		"kgrun-":       true,
		"kgrunfoo":     false,
		"kgrun_test":   false,
		"mykgrun":      false,
		"llama-server": false,
		"":             false,
	}
	for name, want := range cases {
		if got := isKgrunName(name); got != want {
			t.Errorf("isKgrunName(%q) = %v, want %v", name, got, want)
		}
	}
}

func TestTightPollingIntervalsAndDeadlineClamp(t *testing.T) {
	if tightPollInterval != 10*time.Millisecond {
		t.Fatalf("tightPollInterval = %v, want 10ms", tightPollInterval)
	}
	if stopVRAMPollInterval != 50*time.Millisecond {
		t.Fatalf("stopVRAMPollInterval = %v, want 50ms", stopVRAMPollInterval)
	}
	start := time.Now()
	if sleepForPoll(start.Add(-time.Millisecond), stopVRAMPollInterval) {
		t.Fatalf("sleepForPoll must return false for expired deadline")
	}
	if elapsed := time.Since(start); elapsed > 100*time.Millisecond {
		t.Fatalf("expired deadline slept %v", elapsed)
	}
	start = time.Now()
	if !sleepForPoll(start.Add(20*time.Millisecond), 5*time.Second) {
		t.Fatalf("sleepForPoll must return true for future deadline")
	}
	if elapsed := time.Since(start); elapsed < 15*time.Millisecond || elapsed > 500*time.Millisecond {
		t.Fatalf("sleepForPoll did not clamp to remaining deadline: elapsed=%v", elapsed)
	}
}

func TestCmdKgrunFileLineBudget(t *testing.T) {
	for _, name := range []string{"commands.go", "up.go", "runlog.go", "main.go", "stop_verify.go", "status.go"} {
		raw, err := os.ReadFile(name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		lines := strings.Count(strings.TrimRight(string(raw), "\n"), "\n") + 1
		if lines > 500 {
			t.Fatalf("%s has %d lines (max 500)", name, lines)
		}
	}
}

type mockStopCfg struct {
	bootJSON       string
	stopEC         string
	vramOut        string
	healthCode     int
	healthDelay    time.Duration
	stallWS        bool
	stallInterrupt bool
}

func mockStopServer(t *testing.T, cfg mockStopCfg) (*secreturl.SecretURL, string, string, *atomic.Int32, *atomic.Int32, *atomic.Int32) {
	t.Helper()
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "MOCK_IV_1.MOCK_CT_2.MOCK_TAG_3"
	secPath := "/k/99999999/" + jwe + "/proxy"
	var wsDials, killCalls, vramCalls, healthCalls atomic.Int32
	var kernelDeleted atomic.Bool
	release := make(chan struct{})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
			w.Header().Set("Content-Type", "application/json")
			if kernelDeleted.Load() {
				_, _ = w.Write([]byte(`[]`))
				return
			}
			_, _ = w.Write([]byte(`[{"id":"kid-s"}]`))
		case r.Method == http.MethodDelete && r.URL.Path == secPath+"/api/kernels/kid-s":
			kernelDeleted.Store(true)
			w.WriteHeader(http.StatusNoContent)
		case r.Method == http.MethodPost && r.URL.Path == secPath+"/api/shutdown":
			w.WriteHeader(http.StatusOK)
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/interrupt"):
			if cfg.stallInterrupt {
				<-release
				return
			}
			w.WriteHeader(http.StatusNoContent)
		case r.URL.Path == secPath+"/proxy/8080/health":
			healthCalls.Add(1)
			if cfg.healthDelay > 0 {
				select {
				case <-time.After(cfg.healthDelay):
				case <-r.Context().Done():
					return
				case <-release:
					return
				}
			}
			code := cfg.healthCode
			if code == 0 {
				code = http.StatusBadGateway
			}
			w.WriteHeader(code)
		case strings.HasPrefix(r.URL.Path, secPath+"/api/kernels/kid-s/channels"):
			wsDials.Add(1)
			hj, ok := w.(http.Hijacker)
			if !ok {
				return
			}
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			if cfg.stallWS {
				<-release
				return
			}
			sum := sha1.Sum([]byte(r.Header.Get("Sec-WebSocket-Key") + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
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

			var out string
			switch {
			case strings.Contains(script, "__KGRUN_STOP_"):
				// Atomic #54 script: one dial performs boot read, kill, and VRAM poll.
				killCalls.Add(1)
				vramCalls.Add(1)
				si := strings.Index(script, "__KGRUN_STOP_")
				rest := script[si:]
				pfx := rest[:strings.Index(rest, "VRAM_BEGIN")]
				ecLine := cfg.stopEC
				if ecLine == "" {
					ecLine = "STOP_EC:2:2\n"
				}
				out = ecLine + pfx + "VRAM_BEGIN\n" + cfg.vramOut + "\n" + pfx + "VRAM_END\n"
			case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
				out = cfg.bootJSON
			case strings.Contains(script, "check_and_kill"):
				killCalls.Add(1)
				out = cfg.stopEC
			case strings.Contains(script, "nvidia-smi"):
				vramCalls.Add(1)
				out = cfg.vramOut
			}
			writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "stream"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"name": "stdout", "text": out + "\n" + marker + "0\n"}})
			writeStopMockFrame(conn, map[string]any{"channel": "shell", "header": map[string]any{"msg_type": "execute_reply"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"status": "ok"}})
			writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "status"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"execution_state": "idle"}})
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	// Register srv.Close before close(release) so LIFO cleanup unblocks stalled handlers first.
	t.Cleanup(srv.Close)
	t.Cleanup(func() { close(release) })
	sec, err := secreturl.Parse(srv.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	return sec, jwe, secPath, &wsDials, &killCalls, &healthCalls
}

func readStopMockFrame(br *bufio.Reader) ([]byte, error) {
	var h [14]byte
	if _, err := io.ReadFull(br, h[:2]); err != nil {
		return nil, err
	}
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		_, _ = io.ReadFull(br, h[2:4])
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	} else if ln == 127 {
		_, _ = io.ReadFull(br, h[2:10])
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	_, _ = io.ReadFull(br, h[10:14])
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	for i := range d {
		d[i] ^= h[10+i%4]
	}
	return d, nil
}

func writeStopMockFrame(w io.Writer, msg any) {
	p, _ := json.Marshal(msg)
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
	_, _ = w.Write(h[:hl])
	_, _ = w.Write(p)
}

func TestExecuteStopPIDAbsentFastPath(t *testing.T) {
	cases := []struct {
		name      string
		bootJSON  string
		stopEC    string
		keepProxy bool
	}{
		{name: "zero_pid_boot", bootJSON: `{"pid":0,"dmon_pid":0}`},
		{name: "stop_ec_2_2", bootJSON: `{"pid":123,"dmon_pid":456}`, stopEC: "STOP_EC:2:2\n", keepProxy: true},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			sec, _, _, dials, _, healths := mockStopServer(t, mockStopCfg{
				bootJSON: tc.bootJSON, stopEC: tc.stopEC, vramOut: "100\n105\n", healthCode: http.StatusBadGateway,
			})
			start := time.Now()
			res := executeStop(context.Background(), sec, stopOptions{
				keepProxy: tc.keepProxy, timeout: 10 * time.Second, vramTimeout: 10 * time.Second,
				baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
			})
			if elapsed := time.Since(start); elapsed > 2*time.Second {
				t.Fatalf("fast-path took %v (>2s)", elapsed)
			}
			if !res.Stopped || !res.HealthDown || res.KeptProxy != tc.keepProxy {
				t.Fatalf("unexpected result: %+v", res)
			}
			if dials.Load() != 1 || healths.Load() != 1 {
				t.Fatalf("counts dials=%d healths=%d, want 1/1", dials.Load(), healths.Load())
			}
		})
	}
}

func TestExecuteStopStalledHealthAndStalledJWS(t *testing.T) {
	t.Run("stalled_health", func(t *testing.T) {
		sec, jwe, secPath, _, _, _ := mockStopServer(t, mockStopCfg{
			bootJSON: `{"pid":0,"dmon_pid":0}`, vramOut: "80\n", healthDelay: 10 * time.Second,
		})
		start := time.Now()
		res := executeStop(context.Background(), sec, stopOptions{
			keepKernel: true, timeout: 400 * time.Millisecond, vramTimeout: 400 * time.Millisecond,
			baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
		})
		if elapsed := time.Since(start); elapsed > 1500*time.Millisecond {
			t.Fatalf("stalled health exceeded timeout: %v", elapsed)
		}
		if res.HealthDown || res.Stopped || res.Error == "" {
			t.Fatalf("expected HealthDown=false Stopped=false with error, got %+v", res)
		}
		if strings.Contains(res.Error, jwe) || strings.Contains(res.Error, secPath) {
			t.Fatalf("secret leaked: %q", res.Error)
		}
	})
	t.Run("stalled_jws_upgrade", func(t *testing.T) {
		sec, jwe, secPath, _, _, _ := mockStopServer(t, mockStopCfg{stallWS: true})
		start := time.Now()
		res := executeStop(context.Background(), sec, stopOptions{
			timeout: 250 * time.Millisecond, vramTimeout: 250 * time.Millisecond,
			baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
		})
		if elapsed := time.Since(start); elapsed > 1500*time.Millisecond {
			t.Fatalf("stalled JWS exceeded hard timeout: %v", elapsed)
		}
		if res.Stopped || res.Error == "" {
			t.Fatalf("expected Stopped=false with error, got %+v", res)
		}
		if strings.Contains(res.Error, jwe) || strings.Contains(res.Error, secPath) {
			t.Fatalf("secret leaked: %q", res.Error)
		}
	})
	t.Run("stalled_jws_and_interrupt", func(t *testing.T) {
		sec, jwe, secPath, _, _, _ := mockStopServer(t, mockStopCfg{stallWS: true, stallInterrupt: true})
		start := time.Now()
		res := executeStop(context.Background(), sec, stopOptions{
			timeout: 250 * time.Millisecond, vramTimeout: 250 * time.Millisecond,
			baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
		})
		if elapsed := time.Since(start); elapsed > 600*time.Millisecond {
			t.Fatalf("stalled JWS + /interrupt exceeded hard timeout cap: %v", elapsed)
		}
		if res.Stopped || res.Error == "" {
			t.Fatalf("expected Stopped=false with error, got %+v", res)
		}
		if strings.Contains(res.Error, jwe) || strings.Contains(res.Error, secPath) {
			t.Fatalf("secret leaked: %q", res.Error)
		}
	})
}

func TestExecuteStopRefusedMismatch(t *testing.T) {
	sec, _, _, _, _, _ := mockStopServer(t, mockStopCfg{
		bootJSON: `{"pid":555,"dmon_pid":666}`, stopEC: "STOP_EC:3:2\n",
		vramOut: "100\n", healthCode: http.StatusBadGateway,
	})
	res := executeStop(context.Background(), sec, stopOptions{
		timeout: 5 * time.Second, vramTimeout: 5 * time.Second,
		baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
	})
	if res.Stopped || !res.RefusedMismatch {
		t.Fatalf("expected Stopped=false RefusedMismatch=true, got %+v", res)
	}
}

func TestExecuteStopActiveEngineSuccess(t *testing.T) {
	sec, _, _, kills, _, _ := mockStopServer(t, mockStopCfg{
		bootJSON: `{"pid":777,"dmon_pid":888}`, stopEC: "STOP_EC:0:0\n",
		vramOut: "120\n118\n", healthCode: http.StatusBadGateway,
	})
	res := executeStop(context.Background(), sec, stopOptions{
		timeout: 5 * time.Second, vramTimeout: 5 * time.Second,
		baselineMiB: 256, pidPath: filepath.Join(t.TempDir(), "kgrun.pid"),
	})
	if !res.Stopped || !res.KilledEngine || !res.KilledDmon || !res.HealthDown || res.RefusedMismatch {
		t.Fatalf("unexpected result: %+v", res)
	}
	if kills.Load() != 1 {
		t.Fatalf("expected 1 kill script execution, got %d", kills.Load())
	}
}
