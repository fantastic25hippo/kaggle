package supervisor_test

import (
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestSupervisorControlPlaneInvariants(t *testing.T) {
	// supervisor.sh must be deleted (kgrun-vm is the single on-VM control plane).
	if _, err := os.Stat("supervisor.sh"); !os.IsNotExist(err) {
		t.Fatalf("internal/supervisor/supervisor.sh must not exist")
	}

	// Verify cmd/kgrun-vm/supervise_start.go preserves file-backed stderr and
	// non-deprecated nvidia-smi queries.
	startPath := filepath.Join("..", "..", "cmd", "kgrun-vm", "supervise_start.go")
	startSrcBytes, err := os.ReadFile(startPath)
	if err != nil {
		t.Fatalf("read %s: %v", startPath, err)
	}
	startSrc := string(startSrcBytes)
	if !strings.Contains(startSrc, "engine.stderr.log") || !strings.Contains(startSrc, "engCmd.Stderr = errFile") {
		t.Fatalf("supervise_start.go must redirect engine stderr to file-backed engine.stderr.log")
	}
	if strings.Contains(startSrc, "StderrPipe") || strings.Contains(startSrc, "StdoutPipe") {
		t.Fatalf("supervise_start.go must never attach engine stdout/stderr to a pipe")
	}
	if !strings.Contains(startSrc, "/usr/local/nvidia/lib64") {
		t.Fatalf("supervise_start.go must prepend /usr/local/nvidia/lib64 to LD_LIBRARY_PATH")
	}

	artPath := filepath.Join("..", "..", "cmd", "kgrun-vm", "supervise_artifacts.go")
	artBytes, err := os.ReadFile(artPath)
	if err != nil {
		t.Fatalf("read %s: %v", artPath, err)
	}
	for _, banned := range []string{"clocks.current.mem,", "clocks.current.mem ", "clocks.current.mem\n", "clocks_throttle_reasons"} {
		if strings.Contains(startSrc, banned) || strings.Contains(string(artBytes), banned) {
			t.Fatalf("kgrun-vm supervise contains forbidden nvidia-smi field %q", banned)
		}
	}
}

func TestSupervisorFakeNvidiaSMIRejectsBadFields(t *testing.T) {
	tmp := t.TempDir()
	binDir := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(binDir, 0o755); err != nil {
		t.Fatal(err)
	}
	fakeSMI := `#!/usr/bin/env bash
for a in "$@"; do
  case "$a" in
    *clocks.current.mem,*|*clocks.current.mem|*clocks_throttle_reasons*)
      echo "DEPRECATED FIELD: $a" >&2
      exit 99
      ;;
  esac
done
if [[ "$*" == *"memory.used"* ]]; then
  echo "128"
  echo "128"
  exit 0
fi
if [[ "$*" == *"dmon"* ]]; then
  sleep 2
  exit 0
fi
echo "5001, 0x0000000000000000"
exit 0
`
	if err := os.WriteFile(filepath.Join(binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}
	cmd := exec.Command("bash", "-c", "source /dev/stdin <<'EOF'\n"+
		"nvidia-smi --query-gpu=clocks.current.memory,clocks_event_reasons.active --format=csv,noheader,nounits\n"+
		"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits\n"+
		"EOF")
	cmd.Env = append(os.Environ(), "PATH="+binDir+":"+os.Getenv("PATH"))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("fake nvidia-smi rejected valid query: %v\n%s", err, string(out))
	}
}

func TestBoundHeadTail(t *testing.T) {
	small := "short stderr output"
	if got := supervisor.BoundHeadTail(small, 100); got != small {
		t.Fatalf("expected small string unchanged, got %q", got)
	}
	if got := supervisor.BoundHeadTail(small, 0); got != small {
		t.Fatalf("expected maxBytes<=0 to default and preserve small string, got %q", got)
	}

	big := "HEAD_MARK_" + strings.Repeat("x", 200) + "_TAIL_MARK"
	got := supervisor.BoundHeadTail(big, 80)
	if len(got) > 80 {
		t.Fatalf("expected len<=80, got %d", len(got))
	}
	if !strings.HasPrefix(got, "HEAD_MARK_") || !strings.HasSuffix(got, "_TAIL_MARK") {
		t.Fatalf("expected head and tail preserved, got %q", got)
	}
	if !strings.Contains(got, "... [truncated] ...") {
		t.Fatalf("expected truncation marker, got %q", got)
	}

	tiny := supervisor.BoundHeadTail(big, 5)
	if tiny != "HEAD_" {
		t.Fatalf("expected raw[:5] when maxBytes < marker len, got %q", tiny)
	}
}

func TestFetchEngineStderrSnippetFakeJWS(t *testing.T) {
	if _, err := supervisor.FetchEngineStderrSnippet(context.Background(), nil, "k", "", 0); err == nil {
		t.Fatalf("expected error on nil client")
	}

	const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
	const basePath = "/k/12345678/" + jwe + "/proxy"
	remoteDir := t.TempDir()
	stateDir := filepath.Join(remoteDir, "state")
	if err := os.MkdirAll(stateDir, 0o755); err != nil {
		t.Fatal(err)
	}
	logContent := "HEAD_ERR_" + strings.Repeat("e", 200) + "_TAIL_ERR"
	if err := os.WriteFile(filepath.Join(stateDir, "engine.stderr.log"), []byte(logContent), 0o600); err != nil {
		t.Fatal(err)
	}

	var forceRC int
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/channels") {
			http.NotFound(w, r)
			return
		}
		key := r.Header.Get("Sec-WebSocket-Key")
		sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
		hj := w.(http.Hijacker)
		conn, brw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
		_ = brw.Flush()

		hdr := make([]byte, 2)
		if _, err := io.ReadFull(brw, hdr); err != nil {
			return
		}
		ln := uint64(hdr[1] & 0x7f)
		if ln == 126 {
			var b [2]byte
			_, _ = io.ReadFull(brw, b[:])
			ln = uint64(binary.BigEndian.Uint16(b[:]))
		} else if ln == 127 {
			var b [8]byte
			_, _ = io.ReadFull(brw, b[:])
			ln = binary.BigEndian.Uint64(b[:])
		}
		var mask [4]byte
		if hdr[1]&0x80 != 0 {
			_, _ = io.ReadFull(brw, mask[:])
		}
		payload := make([]byte, ln)
		if _, err := io.ReadFull(brw, payload); err != nil {
			return
		}
		if hdr[1]&0x80 != 0 {
			for i := range payload {
				payload[i] ^= mask[i%4]
			}
		}
		var req struct {
			Header struct {
				MsgID   string `json:"msg_id"`
				Session string `json:"session"`
			} `json:"header"`
			Content struct {
				Code string `json:"code"`
			} `json:"content"`
		}
		if json.Unmarshal(payload, &req) != nil {
			return
		}
		nonceRe := regexp.MustCompile(`(__KGRUN_EXIT_[0-9a-f]+:)`)
		marker := ""
		if m := nonceRe.FindStringSubmatch(req.Content.Code); len(m) == 2 {
			marker = m[1]
		}
		b64Re := regexp.MustCompile(`b64decode\('([^']+)'\)`)
		inner := req.Content.Code
		if m := b64Re.FindStringSubmatch(req.Content.Code); len(m) == 2 {
			if decoded, derr := base64.StdEncoding.DecodeString(m[1]); derr == nil {
				inner = string(decoded)
			}
		}
		var stdout string
		rc := forceRC
		if rc == 0 {
			out, _ := exec.Command("bash", "-c", inner).CombinedOutput()
			stdout = string(out)
		}
		if marker != "" {
			stdout += "\n" + marker + strconv.Itoa(rc) + "\n"
		}
		writeMsg := func(channel, msgType string, content map[string]any) {
			b, _ := json.Marshal(map[string]any{
				"header":        map[string]any{"msg_id": "r1", "msg_type": msgType, "session": req.Header.Session, "version": "5.3"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"metadata":      map[string]any{},
				"content":       content,
				"channel":       channel,
			})
			var h [10]byte
			h[0] = 0x81
			hl := 2
			if len(b) < 126 {
				h[1] = byte(len(b))
			} else if len(b) <= 0xffff {
				h[1], hl = 126, 4
				binary.BigEndian.PutUint16(h[2:4], uint16(len(b)))
			} else {
				h[1], hl = 127, 10
				binary.BigEndian.PutUint64(h[2:10], uint64(len(b)))
			}
			_, _ = conn.Write(append(h[:hl], b...))
		}
		writeMsg("iopub", "stream", map[string]any{"name": "stdout", "text": stdout})
		writeMsg("shell", "execute_reply", map[string]any{"status": "ok"})
		writeMsg("iopub", "status", map[string]any{"execution_state": "idle"})
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + basePath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, srv.Client())
	snippet, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, "kern-err", remoteDir, 80)
	if err != nil {
		t.Fatalf("FetchEngineStderrSnippet: %v", err)
	}
	if len(snippet) > 80 {
		t.Fatalf("expected snippet len<=80, got %d: %q", len(snippet), snippet)
	}
	if !strings.HasPrefix(snippet, "HEAD_ERR_") || !strings.HasSuffix(snippet, "_TAIL_ERR") || !strings.Contains(snippet, "... [truncated] ...") {
		t.Fatalf("unexpected snippet: %q", snippet)
	}

	// Symlinked engine.stderr.log must not be read.
	symDir := t.TempDir()
	symState := filepath.Join(symDir, "state")
	if err := os.MkdirAll(symState, 0o755); err != nil {
		t.Fatal(err)
	}
	secretFile := filepath.Join(symDir, "secret.txt")
	if err := os.WriteFile(secretFile, []byte("DO_NOT_LEAK"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(secretFile, filepath.Join(symState, "engine.stderr.log")); err != nil {
		t.Fatal(err)
	}
	gotSym, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, "kern-err", symDir, 80)
	if err != nil {
		t.Fatalf("FetchEngineStderrSnippet symlink: %v", err)
	}
	if gotSym != "" {
		t.Fatalf("expected empty snippet for symlinked log, got %q", gotSym)
	}

	// Non-zero remote exit code must return an error.
	forceRC = 2
	if _, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, "kern-err", remoteDir, 80); err == nil {
		t.Fatalf("expected error on non-zero remote exit code")
	}
}
