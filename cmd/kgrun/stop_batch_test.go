package main

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestFetchRemoteStatusSingleDial(t *testing.T) {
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

		out := ""
		if strings.Contains(script, "supervise status") {
			out = `{"boot":{"state":"READY","plan_sha256":"abc123"},"gpu":{"topology":{"p2p_0_to_1":true}}}` + "\n"
		}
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

func TestStopVMScriptAndParse(t *testing.T) {
	opts := stopOptions{vramTimeout: 2 * time.Second, baselineMiB: 256, allowEmptyVRAM: true}
	script := stopVMScript(opts)
	if !strings.Contains(script, "supervise stop") || !strings.Contains(script, "--vram-baseline-mib 256") || !strings.Contains(script, "--allow-empty-vram") {
		t.Fatalf("unexpected stopVMScript: %s", script)
	}
	if strings.Contains(script, "python3") || strings.Contains(script, "base64") {
		t.Fatalf("stopVMScript must not embed python3 or base64: %s", script)
	}

	ke, kd, refused, absent, vram, vramOK := parseStopVMOutput(
		`{"killed_engine":true,"killed_dmon":true,"refused_mismatch":false,"pid_absent":false,"vram_used_mib":[0,0],"vram_ok":true}`,
		opts,
	)
	if !ke || !kd || refused || absent || !vramOK || len(vram) != 2 {
		t.Fatalf("unexpected parsed stop output: ke=%v kd=%v refused=%v absent=%v vram=%v ok=%v", ke, kd, refused, absent, vram, vramOK)
	}

	ke, kd, refused, absent, _, _ = parseStopVMOutput(
		`{"killed_engine":false,"killed_dmon":false,"refused_mismatch":true,"pid_absent":false,"vram_used_mib":[12000],"vram_ok":false}`,
		opts,
	)
	if ke || kd || !refused || absent {
		t.Fatalf("expected refused mismatch, got ke=%v kd=%v refused=%v absent=%v", ke, kd, refused, absent)
	}
}
