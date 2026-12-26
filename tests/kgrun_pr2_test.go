package tests

import (
	"bufio"
	"bytes"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

type fakeJWSServer struct {
	srv         *httptest.Server
	secretURL   string
	mu          sync.Mutex
	kernelID    string
	healthCode  int
	kernelsCode int
	modelsBody  string
	interrupts  int
	lastCode    string
	handler     func(code string) (stdout, stderr string, delay time.Duration)
}

func newFakeJWSServer(t *testing.T, fn func(code string) (string, string, time.Duration)) *fakeJWSServer {
	t.Helper()
	f := &fakeJWSServer{
		kernelID:    "kern-pr2-test",
		healthCode:  http.StatusOK,
		kernelsCode: http.StatusOK,
		modelsBody:  `{"data":[{"id":"model-alpha"},{"id":"model-beta"}]}`,
		handler:     fn,
	}
	f.srv = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/api/kernels") && r.Method == http.MethodGet:
			f.mu.Lock()
			kc, kid := f.kernelsCode, f.kernelID
			f.mu.Unlock()
			w.WriteHeader(kc)
			if kc == http.StatusOK {
				_, _ = fmt.Fprintf(w, `[{"id":%q,"name":"python3","execution_state":"idle"}]`, kid)
			}
		case strings.HasSuffix(r.URL.Path, "/interrupt") && r.Method == http.MethodPost:
			f.mu.Lock()
			f.interrupts++
			f.mu.Unlock()
			w.WriteHeader(http.StatusNoContent)
		case strings.HasSuffix(r.URL.Path, "/channels"):
			f.handleWS(w, r)
		case strings.HasSuffix(r.URL.Path, "/proxy/8080/health"):
			f.mu.Lock()
			hc := f.healthCode
			f.mu.Unlock()
			w.WriteHeader(hc)
			if hc == http.StatusOK {
				_, _ = w.Write([]byte(`{"status":"ok"}`))
			}
		case strings.HasSuffix(r.URL.Path, "/proxy/8080/v1/models") && r.Method == http.MethodGet:
			f.mu.Lock()
			body := f.modelsBody
			f.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(body))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	t.Cleanup(f.srv.Close)
	f.secretURL = f.srv.URL + sentinelPath
	return f
}

func (f *fakeJWSServer) handleWS(w http.ResponseWriter, r *http.Request) {
	hj, ok := w.(http.Hijacker)
	if !ok {
		http.Error(w, "no hijack", http.StatusInternalServerError)
		return
	}
	key := r.Header.Get("Sec-WebSocket-Key")
	h := sha1.New()
	h.Write([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	accept := base64.StdEncoding.EncodeToString(h.Sum(nil))

	conn, rw, err := hj.Hijack()
	if err != nil {
		return
	}
	defer conn.Close()
	_, _ = fmt.Fprintf(rw, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n", accept)
	_ = rw.Flush()

	for {
		msg, err := readWSClientTextFrame(rw.Reader)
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
		if json.Unmarshal(msg, &req) != nil || req.Header.MsgType != "execute_request" {
			continue
		}
		f.mu.Lock()
		f.lastCode = req.Content.Code
		fn := f.handler
		f.mu.Unlock()

		var stdout, stderr string
		var delay time.Duration
		if fn != nil {
			stdout, stderr, delay = fn(req.Content.Code)
		}
		if delay > 0 {
			time.Sleep(delay)
		}
		// Extract nonce if ExecShell wrapped the script
		if idx := strings.Index(stdout, "__NONCE_TOKEN__"); idx >= 0 {
			stdout = strings.ReplaceAll(stdout, "__NONCE_TOKEN__", "")
		}
		if stdout != "" {
			writeWSServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"msg_type":      "stream",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"name": "stdout", "text": stdout},
			})
		}
		if stderr != "" {
			writeWSServerTextFrame(conn, map[string]any{
				"channel":       "iopub",
				"msg_type":      "stream",
				"header":        map[string]any{"msg_type": "stream"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"name": "stderr", "text": stderr},
			})
		}
		writeWSServerTextFrame(conn, map[string]any{
			"channel":       "shell",
			"msg_type":      "execute_reply",
			"header":        map[string]any{"msg_type": "execute_reply"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"status": "ok"},
		})
		writeWSServerTextFrame(conn, map[string]any{
			"channel":       "iopub",
			"msg_type":      "status",
			"header":        map[string]any{"msg_type": "status"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"execution_state": "idle"},
		})
	}
}

func readWSClientTextFrame(r *bufio.Reader) ([]byte, error) {
	b1, err := r.ReadByte()
	if err != nil {
		return nil, err
	}
	b2, err := r.ReadByte()
	if err != nil {
		return nil, err
	}
	masked := b2&0x80 != 0
	length := uint64(b2 & 0x7f)
	switch length {
	case 126:
		var ext uint16
		if err := binary.Read(r, binary.BigEndian, &ext); err != nil {
			return nil, err
		}
		length = uint64(ext)
	case 127:
		if err := binary.Read(r, binary.BigEndian, &length); err != nil {
			return nil, err
		}
	}
	var mask [4]byte
	if masked {
		if _, err := io.ReadFull(r, mask[:]); err != nil {
			return nil, err
		}
	}
	payload := make([]byte, length)
	if _, err := io.ReadFull(r, payload); err != nil {
		return nil, err
	}
	if masked {
		for i := range payload {
			payload[i] ^= mask[i%4]
		}
	}
	if b1&0x0f == 0x8 {
		return nil, io.EOF
	}
	return payload, nil
}

func writeWSServerTextFrame(conn net.Conn, v any) {
	b, _ := json.Marshal(v)
	var hdr []byte
	hdr = append(hdr, 0x81)
	switch {
	case len(b) <= 125:
		hdr = append(hdr, byte(len(b)))
	case len(b) <= 65535:
		hdr = append(hdr, 126, byte(len(b)>>8), byte(len(b)))
	default:
		hdr = append(hdr, 127, 0, 0, 0, 0, byte(len(b)>>24), byte(len(b)>>16), byte(len(b)>>8), byte(len(b)))
	}
	_, _ = conn.Write(append(hdr, b...))
}

func decodeExecShellScript(code string) (script, marker string) {
	// Matches internal/jws ExecShell: base64.b64decode('...').decode('utf-8') and __KGRUN_EXIT_<hex>:
	if i := strings.Index(code, "b64decode('"); i >= 0 {
		rest := code[i+len("b64decode('"):]
		if j := strings.IndexByte(rest, '\''); j >= 0 {
			if raw, err := base64.StdEncoding.DecodeString(rest[:j]); err == nil {
				script = string(raw)
			}
		}
	}
	if i := strings.Index(code, "__KGRUN_EXIT_"); i >= 0 {
		rest := code[i:]
		if j := strings.IndexByte(rest, ':'); j >= 0 {
			marker = rest[:j+1]
		}
	}
	return script, marker
}

func buildKgrunBin(t *testing.T) string {
	t.Helper()
	return sharedKgrunBin(t)
}

func runKgrunCmd(bin, urlFile, stdin string, args ...string) (stdout, stderr string, ec int) {
	cmd := exec.Command(bin, args...)
	env := make([]string, 0, len(os.Environ())+4)
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "KAGGLE_JUPYTER_URL=") ||
			strings.HasPrefix(kv, "KGRUN_URL_FILE=") ||
			strings.HasPrefix(kv, "XDG_RUNTIME_DIR=") ||
			strings.HasPrefix(kv, "DBUS_SESSION_BUS_ADDRESS=") ||
			strings.HasPrefix(kv, "KGRUN_NO_SYSTEMD=") ||
			strings.HasPrefix(kv, "XDG_STATE_HOME=") ||
			strings.HasPrefix(kv, "KGRUN_RUNS_DIR=") {
			continue
		}
		env = append(env, kv)
	}
	env = append(env, "KGRUN_NO_SYSTEMD=1")
	if urlFile != "" {
		env = append(env, "KGRUN_URL_FILE="+urlFile)
	}
	if stateHome := os.Getenv("XDG_STATE_HOME"); stateHome != "" {
		env = append(env, "XDG_STATE_HOME="+stateHome)
	}
	if runsDir := os.Getenv("KGRUN_RUNS_DIR"); runsDir != "" {
		env = append(env, "KGRUN_RUNS_DIR="+runsDir)
	}
	cmd.Env = env
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	err := cmd.Run()
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			ec = ee.ExitCode()
		} else {
			ec = -1
		}
	}
	return outBuf.String(), errBuf.String(), ec
}

func TestKgrunPR2SaveURLAndExec(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")

	var mu sync.Mutex
	var seenScript string
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		mu.Lock()
		seenScript = script
		mu.Unlock()
		if strings.Contains(script, "slow-sleep") {
			return "", "", 600 * time.Millisecond
		}
		if strings.Contains(script, "fail-exit-7") {
			return "bad\n" + marker + "7\n", "err-msg\n", 0
		}
		if strings.Contains(script, "leak-secret") {
			return "out " + sentinelURL + "\n" + marker + "0\n", "err " + sentinelJWE + "\n", 0
		}
		return "hello-out\n" + marker + "0\n", "hello-err\n", 0
	})

	// save-url
	out, errOut, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url")
	if ec != 0 || !strings.Contains(out, `"saved":true`) {
		t.Fatalf("save-url failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	assertNoLeak(t, "save-url", out+errOut)

	// exec with localhost URL allowed after --
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "exec", "--json", "--", "curl", "http://127.0.0.1:8080/health")
	if ec != 0 {
		t.Fatalf("exec localhost URL failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	var res struct {
		Stdout   string `json:"stdout"`
		Stderr   string `json:"stderr"`
		ExitCode int    `json:"exit_code"`
	}
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatalf("decode exec json: %v (%s)", err, out)
	}
	if res.ExitCode != 0 || !strings.Contains(res.Stdout, "hello-out") || !strings.Contains(res.Stderr, "hello-err") {
		t.Fatalf("unexpected exec result: %+v", res)
	}
	mu.Lock()
	if !strings.Contains(seenScript, "http://127.0.0.1:8080/health") {
		mu.Unlock()
		t.Fatalf("expected localhost URL in executed script, got %q", seenScript)
	}
	mu.Unlock()

	// exec rejects Kaggle URL in argv
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "exec", "--", "echo", srv.secretURL)
	if ec == 0 {
		t.Fatalf("expected Kaggle URL rejected in exec argv")
	}
	assertNoLeak(t, "exec rejected argv", out+errOut)

	// exec non-zero exit code propagation
	_, _, ec = runKgrunCmd(bin, urlFile, "", "exec", "--", "fail-exit-7")
	if ec != 7 {
		t.Fatalf("expected exit code 7, got %d", ec)
	}

	// exec --stdin
	out, errOut, ec = runKgrunCmd(bin, urlFile, "echo from-stdin\n", "exec", "--stdin")
	if ec != 0 || !strings.Contains(out, "hello-out") {
		t.Fatalf("exec --stdin failed ec=%d out=%q err=%q", ec, out, errOut)
	}

	// exec secret scrubbing
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "exec", "--json", "--", "leak-secret")
	if ec != 0 {
		t.Fatalf("exec leak-secret failed ec=%d err=%q", ec, errOut)
	}
	assertNoLeak(t, "exec scrubbed output", out+errOut)

	// exec timeout triggers kernel interrupt
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "exec", "--timeout", "150ms", "--json", "--", "slow-sleep")
	if ec == 0 {
		t.Fatalf("expected timeout non-zero exit, got 0 out=%q", out)
	}
	srv.mu.Lock()
	ints := srv.interrupts
	srv.mu.Unlock()
	if ints == 0 {
		t.Fatalf("expected InterruptKernel call on timeout, got 0")
	}
	assertNoLeak(t, "exec timeout", out+errOut)
}

func TestKgrunPR2StopStatusProbeAndModels(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")
	pidFile := filepath.Join(t.TempDir(), "kgrun.pid")

	var stateMu sync.Mutex
	mode := "valid_stop"
	bootJSON := `{"state":"READY","plan_sha256":"abc123","pid":1111,"pgid":1111,"pid_starttime":"99","cmdline_match":"llama-server","dmon_pid":2222,"dmon_starttime":"100"}`
	gpuJSON := `{"topology":{"p2p_0_to_1":true}}`
	pollCount := 0

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return bootJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/gpu.json"):
			return gpuJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "check_and_kill"):
			stateMu.Lock()
			m := mode
			stateMu.Unlock()
			if m == "mismatch" {
				return "STOP_EC:3:3\n" + marker + "0\n", "", 0
			}
			return "STOP_EC:0:0\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			stateMu.Lock()
			pollCount++
			m, pc := mode, pollCount
			stateMu.Unlock()
			if m == "valid_stop" && pc == 1 {
				return "4096\n4096\n" + marker + "0\n", "", 0
			}
			return "128\n64\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}

	// probe --json ok with boot plan_sha256
	out, errOut, ec := runKgrunCmd(bin, urlFile, "", "probe", "--json", "--timeout", "5s")
	if ec != 0 || !strings.Contains(out, `"class":"ok"`) || !strings.Contains(out, `"plan_sha256":"abc123"`) {
		t.Fatalf("probe ok failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	assertNoLeak(t, "probe ok", out+errOut)

	// probe 401/403/404 -> session_expired
	for _, code := range []int{http.StatusUnauthorized, http.StatusForbidden, http.StatusNotFound} {
		srv.mu.Lock()
		srv.kernelsCode = code
		srv.mu.Unlock()
		out, _, ec = runKgrunCmd(bin, urlFile, "", "probe", "--json")
		if ec == 0 || !strings.Contains(out, `"class":"session_expired"`) {
			t.Fatalf("probe code=%d expected session_expired, got ec=%d out=%q", code, ec, out)
		}
	}
	srv.mu.Lock()
	srv.kernelsCode = http.StatusOK
	srv.healthCode = http.StatusBadGateway
	srv.mu.Unlock()

	// probe upstream_unavailable
	out, _, ec = runKgrunCmd(bin, urlFile, "", "probe", "--json")
	if ec == 0 || !strings.Contains(out, `"class":"upstream_unavailable"`) {
		t.Fatalf("probe 502 expected upstream_unavailable, got ec=%d out=%q", ec, out)
	}

	// status with local missing + remote boot/gpu
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "status", "--pidfile", pidFile, "--json")
	if ec != 0 || !strings.Contains(out, `"plan_sha256":"abc123"`) || !strings.Contains(out, `"p2p_0_to_1":true`) {
		t.Fatalf("status failed ec=%d out=%q err=%q", ec, out, errOut)
	}

	// stop mismatch refusal (engine and dmon both mismatched)
	stateMu.Lock()
	mode = "mismatch"
	stateMu.Unlock()
	out, _, ec = runKgrunCmd(bin, urlFile, "", "stop", "--keep-proxy", "--pidfile", pidFile, "--vram-timeout", "500ms")
	if ec == 0 || !strings.Contains(out, `"refused_mismatch":true`) || !strings.Contains(out, `"stopped":false`) || !strings.Contains(out, `"killed_dmon":false`) {
		t.Fatalf("stop mismatch expected refusal, got ec=%d out=%q", ec, out)
	}

	// stop valid with VRAM poll and --keep-proxy
	stateMu.Lock()
	mode = "valid_stop"
	pollCount = 0
	stateMu.Unlock()
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "stop", "--keep-proxy", "--pidfile", pidFile, "--vram-timeout", "300ms")
	if ec != 0 || !strings.Contains(out, `"stopped":true`) || !strings.Contains(out, `"kept_proxy":true`) || !strings.Contains(out, `"killed_engine":true`) || !strings.Contains(out, `"killed_dmon":true`) {
		t.Fatalf("stop valid failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	assertNoLeak(t, "stop", out+errOut)

	// models export-pi excludes archived by default, includes with flag
	cfgDir := filepath.Join(repoRoot(t), "configs")
	out, errOut, ec = runKgrunCmd(bin, "", "", "models", "export-pi", "--configs-dir", cfgDir)
	if ec != 0 || !strings.Contains(out, `"baseUrl":"http://127.0.0.1:18080/v1"`) {
		t.Fatalf("models export-pi failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	var piDef struct {
		Models []struct {
			ID string `json:"id"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(out), &piDef); err != nil {
		t.Fatalf("decode export-pi: %v", err)
	}
	defCount := len(piDef.Models)
	outArc, errOut, ec := runKgrunCmd(bin, "", "", "models", "export-pi", "--configs-dir", cfgDir, "--include-archived")
	if ec != 0 {
		t.Fatalf("models export-pi --include-archived failed ec=%d err=%q", ec, errOut)
	}
	var piArc struct {
		Models []struct {
			ID string `json:"id"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(outArc), &piArc); err != nil {
		t.Fatalf("decode export-pi archived: %v", err)
	}
	if len(piArc.Models) <= defCount {
		t.Fatalf("expected archived models to increase count: default=%d archived=%d", defCount, len(piArc.Models))
	}
}

func TestKgrunPR2ProxyGuardrails(t *testing.T) {
	t.Parallel()
	// Malformed tool_calls does not panic, returns 502 invalid_upstream_json
	_, uMalformed := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"tool_calls":["not-an-object"]}}]}`))
	})
	var logBuf bytes.Buffer
	h, err := proxy.New(proxy.Config{Secret: uMalformed, Logger: slog.New(slog.NewTextHandler(&logBuf, nil))})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`)))
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "invalid_upstream_json") {
		t.Fatalf("expected 502 invalid_upstream_json, got %d: %s", rec.Code, rec.Body.String())
	}

	// 401/403 return kaggle_session_expired
	for _, code := range []int{http.StatusUnauthorized, http.StatusForbidden} {
		_, uExp := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(code)
		})
		hp, _ := proxy.New(proxy.Config{Secret: uExp})
		rr := httptest.NewRecorder()
		hp.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
		if rr.Code != http.StatusServiceUnavailable || !strings.Contains(rr.Body.String(), "kaggle_session_expired") {
			t.Fatalf("status %d expected 503 kaggle_session_expired, got %d: %s", code, rr.Code, rr.Body.String())
		}
		assertNoLeak(t, "proxy expiry", rr.Body.String())
	}

	// upstream_timings logged on 200 OK
	_, uOK := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"data":[]}`))
	})
	logBuf.Reset()
	hp, _ := proxy.New(proxy.Config{Secret: uOK, Logger: slog.New(slog.NewTextHandler(&logBuf, nil))})
	rr := httptest.NewRecorder()
	hp.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rr.Code != http.StatusOK || !strings.Contains(logBuf.String(), "upstream_timings") {
		t.Fatalf("expected 200 + upstream_timings log, got %d log=%q", rr.Code, logBuf.String())
	}

	// >16 MiB request rejected with 413
	bigReq := bytes.NewReader(make([]byte, (16<<20)+16))
	rr = httptest.NewRecorder()
	hp.ServeHTTP(rr, httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bigReq))
	if rr.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 on >16 MiB request, got %d", rr.Code)
	}

	// Sanity check unused import
	_ = secreturl.Redacted
}
