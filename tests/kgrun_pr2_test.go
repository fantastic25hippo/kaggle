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
)

type fakeJWSServer struct {
	srv           *httptest.Server
	secretURL     string
	mu            sync.Mutex
	kernelID      string
	kernelDeleted bool
	shutdownCalls int
	healthCode    int
	kernelsCode   int
	modelsBody    string
	interrupts    int
	lastCode      string
	handler       func(code string) (stdout, stderr string, delay time.Duration)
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
			kc, kid, del := f.kernelsCode, f.kernelID, f.kernelDeleted
			f.mu.Unlock()
			if kc == http.StatusOK {
				w.Header().Set("Content-Type", "application/json")
			}
			w.WriteHeader(kc)
			if kc == http.StatusOK {
				if del {
					_, _ = w.Write([]byte(`[]`))
				} else {
					_, _ = fmt.Fprintf(w, `[{"id":%q,"name":"python3","execution_state":"idle"}]`, kid)
				}
			}
		case strings.HasSuffix(r.URL.Path, "/api/kernels") && r.Method == http.MethodPost:
			f.mu.Lock()
			f.kernelDeleted = false
			kid := f.kernelID
			f.mu.Unlock()
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusCreated)
			_, _ = fmt.Fprintf(w, `{"id":%q,"name":"python3","execution_state":"idle"}`, kid)
		case strings.Contains(r.URL.Path, "/api/kernels/") && r.Method == http.MethodDelete:
			f.mu.Lock()
			f.kernelDeleted = true
			f.mu.Unlock()
			w.WriteHeader(http.StatusNoContent)
		case strings.HasSuffix(r.URL.Path, "/api/shutdown") && r.Method == http.MethodPost:
			f.mu.Lock()
			f.shutdownCalls++
			f.mu.Unlock()
			w.WriteHeader(http.StatusOK)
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
			if hc == http.StatusOK {
				w.Header().Set("Content-Type", "application/json")
			}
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
