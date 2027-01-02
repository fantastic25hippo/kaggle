package main

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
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

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestFetchRemoteStatusSingleDial(t *testing.T) {
	t.Parallel()
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "MOCK_IV_1.MOCK_CT_2.MOCK_TAG_3"
	secPath := "/k/99999999/" + jwe + "/proxy"
	var wsDials atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, secPath+"/api/kernels/kid-st/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		wsDials.Add(1)
		hj := w.(http.Hijacker)
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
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

		si := strings.Index(script, "__KGRUN_STATUS_")
		pfx := script[si : si+strings.Index(script[si:], "BOOT_BEGIN")]
		out := pfx + "BOOT_BEGIN\n" + `{"state":"READY","plan_sha256":"abc123"}` + "\n" + pfx + "BOOT_END\n" +
			pfx + "GPU_BEGIN\n" + `{"topology":{"p2p_0_to_1":true}}` + "\n" + pfx + "GPU_END\n"
		writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "stream"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"name": "stdout", "text": out + marker + "0\n"}})
		writeStopMockFrame(conn, map[string]any{"channel": "shell", "header": map[string]any{"msg_type": "execute_reply"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"status": "ok"}})
		writeStopMockFrame(conn, map[string]any{"channel": "iopub", "header": map[string]any{"msg_type": "status"}, "parent_header": map[string]any{"msg_id": req.Header.MsgID}, "content": map[string]any{"execution_state": "idle"}})
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	jc := jws.New(sec, sec.HTTPClient(nil, 2*time.Second))
	boot, gpu := fetchRemoteStatus(context.Background(), jc, "kid-st", 2*time.Second)
	if wsDials.Load() != 1 {
		t.Fatalf("expected exactly 1 WS dial for fetchRemoteStatus, got %d", wsDials.Load())
	}
	if !strings.Contains(string(boot), `"plan_sha256":"abc123"`) {
		t.Fatalf("unexpected boot JSON: %s", boot)
	}
	if !strings.Contains(string(gpu), `"p2p_0_to_1":true`) {
		t.Fatalf("unexpected gpu JSON: %s", gpu)
	}
}

// stopTestBoot mirrors the boot.json fields stopAtomicScript reads
// (replacing the deleted production remoteBootFile type).
type stopTestBoot struct {
	PID              int    `json:"pid,omitempty"`
	PGID             int    `json:"pgid,omitempty"`
	PIDStartTime     string `json:"pid_starttime,omitempty"`
	CmdlineMatch     string `json:"cmdline_match,omitempty"`
	DmonPID          int    `json:"dmon_pid,omitempty"`
	DmonStart        string `json:"dmon_starttime,omitempty"`
	DmonCmdlineMatch string `json:"dmon_cmdline_match,omitempty"`
}

func TestStopAtomicScriptRealBash(t *testing.T) {
	t.Parallel()
	// Spawn a real process whose argv contains special shell characters.
	special := `srv'$x"` + "`"
	cmd := exec.Command("bash", "-c", "sleep 30; :", special)
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Process.Kill()
	})
	st := testProcStarttime(t, pid)
	dir := t.TempDir()
	bootPath := filepath.Join(dir, "boot.json")
	dmonPath := filepath.Join(dir, "dmon.pid")
	opts := stopOptions{vramTimeout: 100 * time.Millisecond, baselineMiB: 256, allowEmptyVRAM: true}
	nonce := "deadbeef01"
	runStop := func(boot stopTestBoot) string {
		t.Helper()
		bootJSON, _ := json.Marshal(boot)
		if err := os.WriteFile(bootPath, bootJSON, 0o600); err != nil {
			t.Fatal(err)
		}
		script := strings.ReplaceAll(stopAtomicScript(opts, nonce), "/tmp/kgrun/state/boot.json", bootPath)
		script = strings.ReplaceAll(script, "/tmp/kgrun/state/dmon.pid", dmonPath)
		out, err := exec.Command("bash", "-c", script).CombinedOutput()
		if err != nil {
			t.Fatalf("atomic stop script failed: %v\n%s", err, out)
		}
		return string(out)
	}
	assertAlive := func(what string) {
		t.Helper()
		if err := syscall.Kill(pid, 0); err != nil {
			t.Fatalf("process %d was killed despite %s", pid, what)
		}
	}
	refusedCases := []struct {
		name string
		boot stopTestBoot
	}{
		{"starttime_mismatch", stopTestBoot{PID: pid, PGID: pid, PIDStartTime: "999999999", CmdlineMatch: special}},
		{"empty_starttime", stopTestBoot{PID: pid, PGID: pid, PIDStartTime: "", CmdlineMatch: special}},
		{"wrong_pgrp", stopTestBoot{PID: pid, PGID: pid + 1, PIDStartTime: st, CmdlineMatch: special}},
		{"empty_cmdline_match", stopTestBoot{PID: pid, PGID: pid, PIDStartTime: st, CmdlineMatch: ""}},
	}
	for _, tc := range refusedCases {
		t.Run(tc.name, func(t *testing.T) {
			out := runStop(tc.boot)
			ke, _, refused, _, _, _ := parseStopAtomicOutput(out, nonce, opts)
			if !refused || ke {
				t.Fatalf("expected refused=true killedEngine=false, got refused=%v ke=%v\n%s", refused, ke, out)
			}
			assertAlive(tc.name)
		})
	}
	// Dmon with empty dmon_starttime must also refuse (fail-closed), engine absent.
	dcmd := exec.Command("sleep", "30")
	if err := dcmd.Start(); err != nil {
		t.Fatal(err)
	}
	dpid := dcmd.Process.Pid
	t.Cleanup(func() { _ = dcmd.Process.Kill() })
	out := runStop(stopTestBoot{DmonPID: dpid, DmonStart: "", DmonCmdlineMatch: "sleep"})
	_, kd, refusedD, _, _, _ := parseStopAtomicOutput(out, nonce, opts)
	if !refusedD || kd {
		t.Fatalf("expected refused=true killedDmon=false on empty dmon_starttime, got refused=%v kd=%v\n%s", refusedD, kd, out)
	}
	if err := syscall.Kill(dpid, 0); err != nil {
		t.Fatalf("dmon process %d was killed despite empty starttime", dpid)
	}

	// Matching starttime + pgrp + special-char cmdline_match must kill cleanly in 1 script.
	out2 := runStop(stopTestBoot{PID: pid, PGID: pid, PIDStartTime: st, CmdlineMatch: special})
	ke2, _, refused2, _, _, vramOK := parseStopAtomicOutput(out2, nonce, opts)
	if !ke2 || refused2 || !vramOK {
		t.Fatalf("expected killedEngine=true refused=false vramOK=true, got ke=%v refused=%v vramOK=%v\n%s", ke2, refused2, vramOK, out2)
	}
	waitProcessGone(t, cmd, pid)
}

func TestExecuteStopRefusedMismatch(t *testing.T) {
	t.Parallel()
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
	t.Parallel()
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
