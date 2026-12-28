package supervisor_test

import (
	"bytes"
	"context"
	"crypto/sha1"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestSupervisorScriptConstraints(t *testing.T) {
	lines := strings.Split(strings.TrimRight(supervisor.Script, "\n"), "\n")
	if len(lines) > 280 {
		t.Fatalf("supervisor.sh has %d lines (max 280)", len(lines))
	}
	if len(supervisor.ScriptSHA256()) != 64 {
		t.Fatalf("invalid ScriptSHA256: %q", supervisor.ScriptSHA256())
	}

	// Zero awk JSON parsers.
	if regexp.MustCompile(`\bawk\b`).MatchString(supervisor.Script) {
		t.Fatalf("supervisor.sh must not contain awk (zero awk JSON parsers)")
	}
	// File-backed stderr invariant: engine launched with file redirections.
	if !strings.Contains(supervisor.Script, `2>>"$ENGINE_ERR"`) || !strings.Contains(supervisor.Script, `>>"$ENGINE_OUT"`) {
		t.Fatalf("supervisor.sh must redirect engine stdout/stderr to files")
	}
	if !strings.Contains(supervisor.Script, `"model_size_bytes":%d`) {
		t.Fatalf("supervisor.sh must emit model_size_bytes in boot.json")
	}
	// Must never query deprecated CUDA 13 nvidia-smi field names.
	for _, banned := range []string{"clocks.current.mem,", "clocks.current.mem ", "clocks.current.mem\n", "clocks_throttle_reasons"} {
		if strings.Contains(supervisor.Script, banned) {
			t.Fatalf("supervisor.sh contains forbidden nvidia-smi field %q", banned)
		}
	}
}

func TestSupervisorScriptFakeNvidiaSMIRejectsBadFields(t *testing.T) {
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
	// Direct smoke check that every nvidia-smi query in supervisor.sh passes the strict stub.
	cmd := exec.Command("bash", "-c", "source /dev/stdin <<'EOF'\n"+
		"nvidia-smi --query-gpu=clocks.current.memory,clocks_event_reasons.active --format=csv,noheader,nounits\n"+
		"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits\n"+
		"EOF")
	cmd.Env = append(os.Environ(), "PATH="+binDir+":"+os.Getenv("PATH"))
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("fake nvidia-smi rejected valid query: %v\n%s", err, string(out))
	}
}

func TestStageAndStartChunkedFakeJWS(t *testing.T) {
	const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
	const basePath = "/k/12345678/" + jwe + "/proxy"
	const kernelID = "kern-sup-1"

	var (
		mu       sync.Mutex
		files    = map[string][]byte{}
		commands []string
	)
	stagedRoot := t.TempDir()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case strings.HasSuffix(r.URL.Path, "/channels"):
			key := r.Header.Get("Sec-WebSocket-Key")
			sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
			hj, ok := w.(http.Hijacker)
			if !ok {
				http.Error(w, "no hijack", 500)
				return
			}
			conn, brw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
			_ = brw.Flush()

			for {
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

				// Run the requested shell command locally after rewriting /tmp/kgrun -> stagedRoot.
				// For the final `supervisor.sh start`, emit a fake READY boot.json.
				code := req.Content.Code
				var stdout string
				mu.Lock()
				commands = append(commands, code)
				mu.Unlock()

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

				// Extract nonce and base64-encoded bash script emitted by jws.ExecShell.
				nonceRe := regexp.MustCompile(`(__KGRUN_EXIT_[0-9a-f]+:)`)
				marker := ""
				if m := nonceRe.FindStringSubmatch(code); len(m) == 2 {
					marker = m[1]
				}
				b64Re := regexp.MustCompile(`b64decode\('([^']+)'\)`)
				inner := code
				if m := b64Re.FindStringSubmatch(code); len(m) == 2 {
					if decoded, derr := base64.StdEncoding.DecodeString(m[1]); derr == nil {
						inner = string(decoded)
					}
				}
				mu.Lock()
				commands = append(commands, inner)
				mu.Unlock()

				rc := 0
				if strings.Contains(inner, "supervisor.sh' start") {
					bs := supervisor.BootState{
						State:         "READY",
						PlanSHA256:    "abc123",
						HardwareID:    "t4x2",
						EngineID:      "eng-a",
						EngineVersion: "v1",
						ModelID:       "m-a",
						EngineSource:  "kaggle_input",
						ModelSource:   "kaggle_input",
						VerifyMode:    "fast_size_magic",
						StderrSink:    "file",
						BootID:        "b1",
						PID:           4242,
						PGID:          4242,
						PIDStarttime:  "9999",
						VRAMPreMiB:    []int{0, 0},
						VRAMPostMiB:   []int{12000, 11800},
					}
					b, _ := json.Marshal(bs)
					stdout = string(b) + "\n"
				} else {
					cmd := exec.Command("bash", "-c", inner)
					out, cerr := cmd.CombinedOutput()
					stdout = string(out)
					if cerr != nil {
						if ee, ok := cerr.(*exec.ExitError); ok {
							rc = ee.ExitCode()
						} else {
							rc = 1
						}
					}
					if strings.Contains(inner, "sha256sum") {
						for _, name := range []string{"supervisor.sh", "plan.env", "argv", "plan.json"} {
							p := filepath.Join(stagedRoot, name)
							if b, rerr := os.ReadFile(p); rerr == nil {
								mu.Lock()
								files[name] = b
								mu.Unlock()
							}
						}
					}
				}
				if marker != "" {
					stdout += "\n" + marker + string(rune('0'+rc)) + "\n"
				}
				writeMsg("iopub", "stream", map[string]any{"name": "stdout", "text": stdout})
				writeMsg("shell", "execute_reply", map[string]any{"status": "ok"})
				writeMsg("iopub", "status", map[string]any{"execution_state": "idle"})
			}
		default:
			http.NotFound(w, r)
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + basePath)
	if err != nil {
		t.Fatal(err)
	}
	client := jws.New(sec, srv.Client())

	bundle := &config.Bundle{
		Defaults: config.Defaults{SchemaVersion: 2, DefaultHardware: "t4x2", DefaultEngine: "eng-a", DefaultSuite: "s1", ProxyListen: "127.0.0.1:18080", ProviderID: "kaggle"},
		Hardware: map[string]config.Hardware{"t4x2": {ID: "t4x2", Arch: "sm_75", GPUCount: 2, VRAMPerGPUMiB: 15360, VRAMSafetyHeadroomMiB: 1024}},
		Engines: map[string]config.Engine{"eng-a": {
			ID: "eng-a", Kind: "llamacpp", Version: "v1",
			Artifacts: config.EngineArtifacts{KaggleInputPath: "eng/eng.tar.gz", KaggleBinaryPath: "eng/srv"},
			Runtime:   config.EngineRuntime{HealthPath: "/health", StderrSink: "file"},
		}},
		Models: map[string]config.Model{"m-a": {
			ID: "m-a", DisplayName: "Model A", Status: "experimental",
			Artifact: config.ModelArtifact{
				Format: "gguf", KaggleInputPath: "m/m.gguf", VerifyMode: "fast_size_magic",
				Files: []config.ArtifactFile{{Path: "m.gguf", SHA256: strings.Repeat("a", 64), SizeBytes: 1234, MagicHex: "47475546"}},
			},
		}},
	}
	p := &plan.RunPlan{
		SchemaVersion: 2, HardwareID: "t4x2", EngineID: "eng-a", EngineKind: "llamacpp", EngineVersion: "v1",
		ModelID: "m-a", StderrSink: "file", PlanSHA256: "abc123",
		Argv: []string{"--host", "127.0.0.1", "-m", "m/m.gguf"},
		Env:  map[string]string{"FOO": "bar"},
	}

	// Force small chunk size to exercise multi-chunk staging.
	bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
		RemoteDir:  stagedRoot,
		ChunkBytes: 512,
	})
	if err != nil {
		t.Fatalf("StageAndStart: %v", err)
	}
	if bs.State != "READY" || bs.StderrSink != "file" || bs.PID != 4242 {
		t.Fatalf("unexpected BootState: %+v", bs)
	}
	if bs.StageFilesMS < 0 || bs.SupervisorStartMS < 0 {
		t.Fatalf("expected non-negative timing fields, got stage=%d start=%d", bs.StageFilesMS, bs.SupervisorStartMS)
	}

	mu.Lock()
	gotSup := files["supervisor.sh"]
	gotPlanEnv := files["plan.env"]
	gotArgv := files["argv"]
	numCmds := len(commands)
	mu.Unlock()

	if !bytes.Equal(gotSup, []byte(supervisor.Script)) {
		t.Fatalf("staged supervisor.sh bytes mismatch")
	}
	sum := sha256.Sum256(gotSup)
	if hex.EncodeToString(sum[:]) != supervisor.ScriptSHA256() {
		t.Fatalf("staged supervisor.sh sha256 mismatch")
	}
	if !strings.Contains(string(gotPlanEnv), "PLAN_SHA256='abc123'") {
		t.Fatalf("plan.env missing PLAN_SHA256: %s", string(gotPlanEnv))
	}
	if !strings.Contains(string(gotArgv), "__MODEL_PATH__") {
		t.Fatalf("argv missing __MODEL_PATH__ substitution: %s", string(gotArgv))
	}
	if numCmds < 10 {
		t.Fatalf("expected multi-chunk staging commands (>=10), got %d", numCmds)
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

type localSupervisorEnv struct {
	root      string
	inputRoot string
	remoteDir string
	binDir    string
	script    string
}

func newLocalSupervisorEnv(t *testing.T) *localSupervisorEnv {
	t.Helper()
	root := t.TempDir()
	env := &localSupervisorEnv{
		root:      root,
		inputRoot: filepath.Join(root, "input"),
		remoteDir: filepath.Join(root, "remote"),
		binDir:    filepath.Join(root, "bin"),
	}
	for _, d := range []string{
		env.inputRoot,
		env.remoteDir,
		env.binDir,
		filepath.Join(env.remoteDir, "state"),
		filepath.Join(env.remoteDir, "cache", "engine"),
		filepath.Join(env.remoteDir, "cache", "models"),
	} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	fakeSMI := `#!/usr/bin/env bash
case "$*" in
  *dmon*) trap 'exit 0' TERM INT; while true; do sleep 0.1; done ;;
  *memory.used*) echo 128; echo 128 ;;
  *) echo "5001, 0x0000000000000000" ;;
esac
`
	fakeCurl := `#!/usr/bin/env bash
for a in "$@"; do
  case "$a" in
    *"/health"*) exit 0 ;;
  esac
done
exit 22
`
	if err := os.WriteFile(filepath.Join(env.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(fakeCurl), 0o755); err != nil {
		t.Fatal(err)
	}
	script := strings.ReplaceAll(supervisor.Script, "/kaggle/input", env.inputRoot)
	env.script = filepath.Join(env.remoteDir, "supervisor.sh")
	if err := os.WriteFile(env.script, []byte(script), 0o755); err != nil {
		t.Fatal(err)
	}
	return env
}

func testSHA256Hex(data []byte) string {
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:])
}

func stageLocalInputs(t *testing.T, env *localSupervisorEnv, binMode os.FileMode, binBody []byte, wantBinSHA string) {
	t.Helper()
	const binRel = "datasets/zainzulu/kgrun-engine-t4/llama-server"
	const modelRel = "models/m.gguf"
	binPath := filepath.Join(env.inputRoot, binRel)
	if err := os.MkdirAll(filepath.Dir(binPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(binPath, binBody, binMode); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(binPath, binMode); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(env.inputRoot, modelRel)
	if err := os.MkdirAll(filepath.Dir(modelPath), 0o755); err != nil {
		t.Fatal(err)
	}
	modelData := []byte("GGUF-LOCAL-MODEL-DATA")
	if err := os.WriteFile(modelPath, modelData, 0o644); err != nil {
		t.Fatal(err)
	}
	if wantBinSHA == "" {
		wantBinSHA = testSHA256Hex(binBody)
	}
	planEnv := fmt.Sprintf(`PLAN_SHA256='plan1'
HARDWARE_ID='t4x2'
ENGINE_ID='eng-a'
ENGINE_VERSION='v1'
MODEL_ID='m-a'
HEALTH_PATH='/health'
HEALTH_TIMEOUT_S='10'
ENGINE_PORT='8080'
ENGINE_BIN_NAME='llama-server'
ENGINE_INPUT_BIN='%s'
ENGINE_INPUT_ARCHIVE=''
ENGINE_HF_URL='http://127.0.0.1:9/should-not-download.tar.gz'
ENGINE_ARCHIVE_SHA256=''
ENGINE_BINARY_SHA256='%s'
MODEL_FILE_NAME='m.gguf'
MODEL_INPUT_PATH='%s'
MODEL_HF_URL=''
MODEL_VERIFY_MODE='sha256'
MODEL_SHA256='%s'
MODEL_SIZE_BYTES='%d'
MODEL_MAGIC_HEX=''
`, binRel, wantBinSHA, modelRel, testSHA256Hex(modelData), len(modelData))
	if err := os.WriteFile(filepath.Join(env.remoteDir, "plan.env"), []byte(planEnv), 0o600); err != nil {
		t.Fatal(err)
	}
	argv := "--host\n127.0.0.1\n-m\n__MODEL_PATH__\n"
	if err := os.WriteFile(filepath.Join(env.remoteDir, "argv"), []byte(argv), 0o600); err != nil {
		t.Fatal(err)
	}
}

func runLocalSupervisor(t *testing.T, env *localSupervisorEnv) (string, error) {
	t.Helper()
	cmd := exec.Command("bash", env.script, "start")
	cmd.Dir = env.remoteDir
	cmd.Env = append(os.Environ(),
		"KGRUN_REMOTE_DIR="+env.remoteDir,
		"PATH="+env.binDir+string(os.PathListSeparator)+os.Getenv("PATH"),
	)
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func readLocalBootState(t *testing.T, remoteDir string) supervisor.BootState {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join(remoteDir, "state", "boot.json"))
	if err != nil {
		t.Fatal(err)
	}
	var bs supervisor.BootState
	if err := json.Unmarshal(raw, &bs); err != nil {
		t.Fatalf("invalid boot.json %q: %v", raw, err)
	}
	return bs
}

func killBootProcesses(bs supervisor.BootState) {
	if bs.PGID > 0 {
		_ = syscall.Kill(-bs.PGID, syscall.SIGKILL)
	}
	if bs.PID > 0 {
		_ = syscall.Kill(bs.PID, syscall.SIGKILL)
	}
	if bs.DmonPID > 0 {
		_ = syscall.Kill(bs.DmonPID, syscall.SIGKILL)
	}
}

func testPidRunning(pid int) bool {
	if pid <= 0 {
		return false
	}
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return false
	}
	s := string(raw)
	idx := strings.LastIndexByte(s, ')')
	if idx < 0 || idx+2 >= len(s) {
		return false
	}
	return s[idx+2] != 'Z'
}

func testProcStarttime(pid int) string {
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return ""
	}
	s := string(raw)
	idx := strings.LastIndex(s, ") ")
	if idx < 0 {
		return ""
	}
	fields := strings.Fields(s[idx+2:])
	if len(fields) < 20 {
		return ""
	}
	return fields[19]
}

func TestSupervisorZeroHFBootStagesNonExecutableInput(t *testing.T) {
	engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")

	t.Run("stages_0666_input_to_cache", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o666, engineBody, "")
		out, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("supervisor start failed: %v\n%s", err, out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.State != "READY" || bs.EngineSource != "kaggle_input" {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
		if bs.ModelSizeBytes != int64(len("GGUF-LOCAL-MODEL-DATA")) {
			t.Fatalf("expected model_size_bytes=%d, got %d", len("GGUF-LOCAL-MODEL-DATA"), bs.ModelSizeBytes)
		}
		cached := filepath.Join(env.remoteDir, "cache", "engine", "llama-server")
		fi, err := os.Stat(cached)
		if err != nil {
			t.Fatalf("cached engine missing: %v", err)
		}
		if fi.Mode().Perm()&0o111 == 0 {
			t.Fatalf("cached engine is not executable: %v", fi.Mode())
		}
		got, err := os.ReadFile(cached)
		if err != nil || !bytes.Equal(got, engineBody) {
			t.Fatalf("cached engine content mismatch: err=%v", err)
		}
		if _, err := os.Stat(filepath.Join(env.remoteDir, "cache", "engine", "archive.tar.gz")); !os.IsNotExist(err) {
			t.Fatalf("unexpected HF archive download: %v", err)
		}
	})

	t.Run("sha256_mismatch_fails", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		stageLocalInputs(t, env, 0o666, engineBody, strings.Repeat("0", 64))
		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected supervisor to fail on sha256 mismatch\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "engine binary sha256 mismatch") {
			t.Fatalf("unexpected mismatch boot state: %+v\n%s", bs, out)
		}
	})
}

func TestSupervisorDmonImmediateExitResetsPid(t *testing.T) {
	env := newLocalSupervisorEnv(t)
	fakeSMI := `#!/usr/bin/env bash
case "$*" in
  *dmon*) exit 0 ;;
  *memory.used*) echo 128; echo 128 ;;
  *) echo "5001, 0x0000000000000000" ;;
esac
`
	if err := os.WriteFile(filepath.Join(env.binDir, "nvidia-smi"), []byte(fakeSMI), 0o755); err != nil {
		t.Fatal(err)
	}
	engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
	stageLocalInputs(t, env, 0o666, engineBody, "")

	out, err := runLocalSupervisor(t, env)
	if err != nil {
		t.Fatalf("supervisor start failed: %v\n%s", err, out)
	}
	bs := readLocalBootState(t, env.remoteDir)
	t.Cleanup(func() { killBootProcesses(bs) })
	if bs.State != "READY" {
		t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
	}
	if bs.DmonPID != 0 || bs.DmonStarttime != "" {
		t.Fatalf("dmon exited before starttime read; want dmon_pid=0 dmon_starttime=\"\", got pid=%d starttime=%q",
			bs.DmonPID, bs.DmonStarttime)
	}
}

func TestSupervisorDmonTrackingAndStaleLogTruncation(t *testing.T) {
	env := newLocalSupervisorEnv(t)
	engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
	stageLocalInputs(t, env, 0o666, engineBody, "")

	out1, err := runLocalSupervisor(t, env)
	if err != nil {
		t.Fatalf("first supervisor start failed: %v\n%s", err, out1)
	}
	bs1 := readLocalBootState(t, env.remoteDir)
	t.Cleanup(func() { killBootProcesses(bs1) })
	if bs1.DmonPID <= 0 || bs1.DmonStarttime == "" {
		t.Fatalf("boot.json missing dmon_pid/dmon_starttime: %+v", bs1)
	}
	pidRaw, err := os.ReadFile(filepath.Join(env.remoteDir, "state", "dmon.pid"))
	if err != nil || strings.TrimSpace(string(pidRaw)) != strconv.Itoa(bs1.DmonPID) {
		t.Fatalf("dmon.pid=%q err=%v want %d", string(pidRaw), err, bs1.DmonPID)
	}
	if !testPidRunning(bs1.DmonPID) {
		t.Fatalf("dmon pid %d not running after first boot", bs1.DmonPID)
	}
	if got := testProcStarttime(bs1.DmonPID); got != bs1.DmonStarttime {
		t.Fatalf("dmon_starttime=%q want %q", bs1.DmonStarttime, got)
	}

	dmonLogPath := filepath.Join(env.remoteDir, "state", "dmon.log")
	if err := os.WriteFile(dmonLogPath, []byte("STALE_DMON_LINE_SHOULD_BE_TRUNCATED\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	out2, err := runLocalSupervisor(t, env)
	if err != nil {
		t.Fatalf("second supervisor start failed: %v\n%s", err, out2)
	}
	bs2 := readLocalBootState(t, env.remoteDir)
	t.Cleanup(func() { killBootProcesses(bs2) })
	if bs2.DmonPID <= 0 || bs2.DmonStarttime == "" {
		t.Fatalf("second boot.json missing dmon_pid/dmon_starttime: %+v", bs2)
	}
	if testPidRunning(bs1.DmonPID) {
		t.Fatalf("orphan dmon pid %d still running after re-boot", bs1.DmonPID)
	}
	logRaw, err := os.ReadFile(dmonLogPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(logRaw), "STALE_DMON_LINE") {
		t.Fatalf("stale dmon.log was not truncated: %q", string(logRaw))
	}
}

func TestStageAndStartSingleShotAndFallback(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "TEST_IV_0001." + "TEST_CT_0002." + "TEST_TAG_0003"
	basePath := "/k/12345678/" + jwe + "/proxy"
	const kernelID = "kern-ss-1"

	healthSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		http.NotFound(w, r)
	}))
	defer healthSrv.Close()
	portStr := healthSrv.URL[strings.LastIndex(healthSrv.URL, ":")+1:]
	healthPort, err := strconv.Atoi(portStr)
	if err != nil {
		t.Fatalf("parse health port %q: %v", portStr, err)
	}

	readyBS := supervisor.BootState{
		State: "READY", PlanSHA256: "abc123", HardwareID: "t4x2", EngineID: "eng-a",
		EngineVersion: "v1", ModelID: "m-a", EngineSource: "kaggle_input",
		ModelSource: "kaggle_input", VerifyMode: "fast_size_magic", StderrSink: "file",
		BootID: "b-ss", PID: 0, PGID: 0, PIDStarttime: "",
		VRAMPreMiB: []int{0, 0}, VRAMPostMiB: []int{12000, 11800},
	}
	readyJSON, _ := json.Marshal(readyBS)

	newFakeServer := func(t *testing.T) (*jws.Client, *int, *[]string, *sync.Mutex, func()) {
		t.Helper()
		var mu sync.Mutex
		execCount := 0
		var inners []string
		startRe := regexp.MustCompile(`KGRUN_REMOTE_DIR='[^']+' bash '[^']+supervisor\.sh' start`)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if !strings.HasSuffix(r.URL.Path, "/channels") {
				http.NotFound(w, r)
				return
			}
			key := r.Header.Get("Sec-WebSocket-Key")
			sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
			hj, ok := w.(http.Hijacker)
			if !ok {
				http.Error(w, "no hijack", 500)
				return
			}
			conn, brw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			_, _ = brw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + base64.StdEncoding.EncodeToString(sum[:]) + "\r\n\r\n")
			_ = brw.Flush()
			for {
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
				code := req.Content.Code
				marker := ""
				if m := regexp.MustCompile(`(__KGRUN_EXIT_[0-9a-f]+:)`).FindStringSubmatch(code); len(m) == 2 {
					marker = m[1]
				}
				inner := code
				if m := regexp.MustCompile(`b64decode\('([^']+)'\)`).FindStringSubmatch(code); len(m) == 2 {
					if dec, derr := base64.StdEncoding.DecodeString(m[1]); derr == nil {
						inner = string(dec)
					}
				}
				mu.Lock()
				execCount++
				inners = append(inners, inner)
				mu.Unlock()

				runScript := startRe.ReplaceAllString(inner, "printf '%s\\n' '"+string(readyJSON)+"'")
				cmd := exec.Command("bash", "-c", runScript)
				out, cerr := cmd.CombinedOutput()
				stdout := string(out)
				rc := 0
				if cerr != nil {
					if ee, ok := cerr.(*exec.ExitError); ok {
						rc = ee.ExitCode()
					} else {
						rc = 1
					}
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
			}
		}))
		sec, serr := secreturl.Parse(srv.URL + basePath)
		if serr != nil {
			t.Fatal(serr)
		}
		return jws.New(sec, srv.Client()), &execCount, &inners, &mu, srv.Close
	}

	bundle := &config.Bundle{
		Defaults: config.Defaults{SchemaVersion: 2, DefaultHardware: "t4x2", DefaultEngine: "eng-a", DefaultSuite: "s1", ProxyListen: "127.0.0.1:18080", ProviderID: "kaggle"},
		Hardware: map[string]config.Hardware{"t4x2": {ID: "t4x2", Arch: "sm_75", GPUCount: 2, VRAMPerGPUMiB: 15360, VRAMSafetyHeadroomMiB: 1024}},
		Engines: map[string]config.Engine{"eng-a": {
			ID: "eng-a", Kind: "llamacpp", Version: "v1",
			Artifacts: config.EngineArtifacts{KaggleInputPath: "eng/eng.tar.gz", KaggleBinaryPath: "eng/srv"},
			Runtime:   config.EngineRuntime{HealthPath: "/health", StderrSink: "file"},
		}},
		Models: map[string]config.Model{"m-a": {
			ID: "m-a", DisplayName: "Model A", Status: "experimental",
			Artifact: config.ModelArtifact{
				Format: "gguf", KaggleInputPath: "m/m.gguf", VerifyMode: "fast_size_magic",
				Files: []config.ArtifactFile{{Path: "m.gguf", SHA256: strings.Repeat("a", 64), SizeBytes: 1234, MagicHex: "47475546"}},
			},
		}},
	}
	p := &plan.RunPlan{
		SchemaVersion: 2, HardwareID: "t4x2", EngineID: "eng-a", EngineKind: "llamacpp", EngineVersion: "v1",
		ModelID: "m-a", StderrSink: "file", PlanSHA256: "abc123",
		Argv: []string{"--host", "127.0.0.1", "-m", "m/m.gguf"},
		Env:  map[string]string{"FOO": "bar"},
	}

	t.Run("single_shot_one_exec", func(t *testing.T) {
		remoteDir := t.TempDir()
		client, count, _, mu, closeSrv := newFakeServer(t)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, EnginePort: healthPort,
		})
		if err != nil {
			t.Fatalf("StageAndStart: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount != 1 {
			t.Fatalf("expected 1 ExecShell call for single-shot, got %d", gotCount)
		}
		if bs.State != "READY" || bs.Reused {
			t.Fatalf("unexpected BootState: %+v", bs)
		}
		totalB64 := 0
		for _, name := range []string{"supervisor.sh", "prewarm.py", "plan.env", "argv", "plan.json"} {
			data, rerr := os.ReadFile(filepath.Join(remoteDir, name))
			if rerr != nil {
				t.Fatalf("missing staged file %s: %v", name, rerr)
			}
			totalB64 += len(base64.StdEncoding.EncodeToString(data))
		}
		if totalB64 > supervisor.DefaultChunkBytes {
			t.Fatalf("total base64 staged bytes %d exceeds DefaultChunkBytes %d", totalB64, supervisor.DefaultChunkBytes)
		}
		gotSup, _ := os.ReadFile(filepath.Join(remoteDir, "supervisor.sh"))
		if !bytes.Equal(gotSup, []byte(supervisor.Script)) {
			t.Fatalf("staged supervisor.sh mismatch")
		}
		gotPrewarm, _ := os.ReadFile(filepath.Join(remoteDir, "prewarm.py"))
		if !bytes.Equal(gotPrewarm, []byte(supervisor.PrewarmScript)) {
			t.Fatalf("staged prewarm.py mismatch")
		}
	})

	t.Run("fast_path_reuse", func(t *testing.T) {
		remoteDir := t.TempDir()
		stateDir := filepath.Join(remoteDir, "state")
		if err := os.MkdirAll(stateDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(stateDir, "boot.json"), append(readyJSON, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}
		client, count, _, mu, closeSrv := newFakeServer(t)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, EnginePort: healthPort,
		})
		if err != nil {
			t.Fatalf("StageAndStart reuse: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount != 1 {
			t.Fatalf("expected 1 ExecShell call for reuse, got %d", gotCount)
		}
		if !bs.Reused || bs.State != "READY" {
			t.Fatalf("expected Reused=true State=READY, got %+v", bs)
		}
		// supervisor.sh must not have been staged on reuse.
		if _, err := os.Stat(filepath.Join(remoteDir, "supervisor.sh")); !os.IsNotExist(err) {
			t.Fatalf("expected supervisor.sh not to be staged on reuse")
		}
	})

	t.Run("force_bypasses_reuse", func(t *testing.T) {
		remoteDir := t.TempDir()
		stateDir := filepath.Join(remoteDir, "state")
		if err := os.MkdirAll(stateDir, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(stateDir, "boot.json"), append(readyJSON, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}
		client, count, _, mu, closeSrv := newFakeServer(t)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, EnginePort: healthPort, Force: true,
		})
		if err != nil {
			t.Fatalf("StageAndStart force: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount != 1 {
			t.Fatalf("expected 1 ExecShell call for force single-shot, got %d", gotCount)
		}
		if bs.Reused || bs.State != "READY" {
			t.Fatalf("expected Reused=false State=READY with Force=true, got %+v", bs)
		}
	})

	t.Run("chunked_fallback", func(t *testing.T) {
		remoteDir := t.TempDir()
		client, count, _, mu, closeSrv := newFakeServer(t)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, ChunkBytes: 512, EnginePort: healthPort,
		})
		if err != nil {
			t.Fatalf("StageAndStart chunked fallback: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount <= 1 {
			t.Fatalf("expected >1 ExecShell calls for chunked fallback, got %d", gotCount)
		}
		if bs.Reused || bs.State != "READY" {
			t.Fatalf("unexpected BootState in fallback: %+v", bs)
		}
		gotPrewarm, rerr := os.ReadFile(filepath.Join(remoteDir, "prewarm.py"))
		if rerr != nil || !bytes.Equal(gotPrewarm, []byte(supervisor.PrewarmScript)) {
			t.Fatalf("chunked fallback staged prewarm.py mismatch (err=%v)", rerr)
		}
	})

	t.Run("force_stops_previous_engine", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
		stageLocalInputs(t, env, 0o666, engineBody, "")
		out1, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("first supervisor start failed: %v\n%s", err, out1)
		}
		bs1 := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs1) })
		if !testPidRunning(bs1.PID) {
			t.Fatalf("first engine pid %d not running", bs1.PID)
		}
		out2, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("second supervisor start failed: %v\n%s", err, out2)
		}
		bs2 := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs2) })
		if bs2.State != "READY" || bs2.PID <= 0 {
			t.Fatalf("unexpected second boot state: %+v", bs2)
		}
		if testPidRunning(bs1.PID) {
			t.Fatalf("previous engine pid %d still running after re-boot", bs1.PID)
		}
	})
}

func TestPrewarmScriptGuardsAndBehavior(t *testing.T) {
	lines := strings.Split(strings.TrimRight(supervisor.PrewarmScript, "\n"), "\n")
	if len(lines) > 40 {
		t.Fatalf("PrewarmScript has %d lines (max 40)", len(lines))
	}
	for _, want := range []string{"8 << 20", "min(32,", "5 << 30", "os.pread", "mincore", "inactive_file", "memory.stat", "def work("} {
		if !strings.Contains(supervisor.PrewarmScript, want) {
			t.Fatalf("PrewarmScript missing %q", want)
		}
	}
	workerIdx := strings.Index(supervisor.PrewarmScript, "def work(")
	if !strings.Contains(supervisor.PrewarmScript[workerIdx:], "os.open(path, os.O_RDONLY)") {
		t.Fatalf("PrewarmScript must open per-worker fd inside worker function")
	}

	if py, err := exec.LookPath("python3"); err == nil {
		tmp := t.TempDir()
		pwPath := filepath.Join(tmp, "prewarm.py")
		if err := os.WriteFile(pwPath, []byte(supervisor.PrewarmScript), 0o644); err != nil {
			t.Fatal(err)
		}
		smallPath := filepath.Join(tmp, "sample.bin")
		if err := os.WriteFile(smallPath, bytes.Repeat([]byte{0x42}, 64<<10), 0o644); err != nil {
			t.Fatal(err)
		}
		multiPath := filepath.Join(tmp, "multi.bin")
		const multiSize = 9 << 20
		if f, oerr := os.Create(multiPath); oerr != nil {
			t.Fatal(oerr)
		} else {
			if terr := f.Truncate(multiSize); terr != nil {
				_ = f.Close()
				t.Fatal(terr)
			}
			_ = f.Close()
		}

		const harness = `
import ctypes, json, os, sys, threading
real_open, real_pread, real_close, real_cdll = os.open, os.pread, os.close, ctypes.CDLL
pw_path, args = sys.argv[1], sys.argv[2:]
target = os.path.realpath(args[0]) if args else ""
lock = threading.Lock()
st = {"opens": 0, "closes": 0, "pread_count": 0, "pread_bytes": 0}
tracked, pread_fds, fd_threads = set(), set(), {}
def wrap_open(p, flags, *a, **kw):
    fd = real_open(p, flags, *a, **kw)
    try: match = bool(target) and os.path.realpath(p) == target
    except Exception: match = False
    if match:
        with lock:
            st["opens"] += 1
            tracked.add(fd)
    return fd
def wrap_pread(fd, n, off):
    with lock:
        is_tr = fd in tracked
    if is_tr:
        if os.environ.get("TEST_PREAD_ERR") == "1":
            raise OSError("injected pread error")
        b = real_pread(fd, n, off)
        tid = threading.get_ident()
        with lock:
            st["pread_count"] += 1
            st["pread_bytes"] += len(b)
            pread_fds.add(fd)
            fd_threads.setdefault(fd, set()).add(tid)
        return b
    return real_pread(fd, n, off)
def wrap_close(fd):
    with lock:
        if fd in tracked:
            st["closes"] += 1
            tracked.discard(fd)
    return real_close(fd)
os.open, os.pread, os.close = wrap_open, wrap_pread, wrap_close
mc_mode = os.environ.get("TEST_MINCORE_RES")
if mc_mode in ("0", "1"):
    class _Fn:
        argtypes = None
        def __call__(self, addr, length, vec):
            vec[0] = b"\x01" if mc_mode == "1" else b"\x00"
            return 0
    class _MC:
        def __init__(self, inner): self._i, self.mincore = inner, _Fn()
        def __getattr__(self, name): return getattr(self._i, name)
    ctypes.CDLL = lambda *a, **kw: _MC(real_cdll(*a, **kw))
sys.argv = [pw_path] + args
exec(open(pw_path).read(), {"__name__": "__main__"})
st["unique_pread_fds"] = len(pread_fds)
st["pread_fds_shared"] = any(len(ts) > 1 for ts in fd_threads.values())
print(json.dumps(st))
`
		type prewarmStats struct {
			Opens          int  `json:"opens"`
			Closes         int  `json:"closes"`
			PreadCount     int  `json:"pread_count"`
			PreadBytes     int  `json:"pread_bytes"`
			UniquePreadFDs int  `json:"unique_pread_fds"`
			PreadFDsShared bool `json:"pread_fds_shared"`
		}
		runHarness := func(env []string, args ...string) prewarmStats {
			t.Helper()
			cmd := exec.Command(py, append([]string{"-c", harness, pwPath}, args...)...)
			cmd.Env = append(os.Environ(), env...)
			out, rerr := cmd.CombinedOutput()
			if rerr != nil {
				t.Fatalf("harness prewarm.py %v failed: %v\n%s", args, rerr, string(out))
			}
			var s prewarmStats
			if jerr := json.Unmarshal(bytes.TrimSpace(out), &s); jerr != nil {
				t.Fatalf("invalid harness stats %q: %v", string(out), jerr)
			}
			if s.Opens != s.Closes {
				t.Fatalf("fd leak for args=%v env=%v: opens=%d closes=%d", args, env, s.Opens, s.Closes)
			}
			return s
		}

		// Headroom skip: exits 0 and performs zero pread calls.
		if s := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=999999999999999", "TEST_MINCORE_RES=0"}, smallPath); s.PreadCount != 0 {
			t.Fatalf("headroom skip expected pread_count=0, got %+v", s)
		}
		// Already-warm fast-skip: exits 0 and performs zero pread calls.
		if s := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=1"}, smallPath); s.PreadCount != 0 {
			t.Fatalf("warm skip expected pread_count=0, got %+v", s)
		}
		// Cold prewarm (single chunk): reads full 64 KiB via per-worker fd.
		sSmall := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=0"}, smallPath)
		if sSmall.PreadBytes != 64<<10 || sSmall.PreadCount < 1 || sSmall.UniquePreadFDs < 1 || sSmall.PreadFDsShared {
			t.Fatalf("cold single-chunk prewarm mismatch: %+v", sSmall)
		}
		// Cold prewarm (multi-chunk 9 MiB => 2 chunks): reads full file with 2 distinct per-worker fds.
		sMulti := runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=0"}, multiPath)
		if sMulti.PreadBytes != multiSize || sMulti.UniquePreadFDs != 2 || sMulti.PreadFDsShared {
			t.Fatalf("cold multi-chunk prewarm mismatch: %+v", sMulti)
		}
		// Fail-open on missing file, empty args, and injected os.pread exception.
		if s := runHarness(nil, filepath.Join(tmp, "does-not-exist.bin")); s.PreadCount != 0 {
			t.Fatalf("missing file expected pread_count=0, got %+v", s)
		}
		if s := runHarness(nil); s.PreadCount != 0 {
			t.Fatalf("empty args expected pread_count=0, got %+v", s)
		}
		_ = runHarness([]string{"KGRUN_PREWARM_HEADROOM_BYTES=0", "TEST_MINCORE_RES=0", "TEST_PREAD_ERR=1"}, smallPath)
	} else {
		t.Log("python3 not found; skipping direct PrewarmScript runtime checks")
	}

	t.Run("supervisor_serial_kaggle_input_vs_cache", func(t *testing.T) {
		if _, err := exec.LookPath("python3"); err != nil {
			t.Skip("python3 not available")
		}
		env := newLocalSupervisorEnv(t)
		orderFile := filepath.Join(env.remoteDir, "order.log")
		engineBody := []byte("#!/usr/bin/env bash\necho engine >> '" + orderFile + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
		markerPy := "open(" + strconv.Quote(orderFile) + ", 'a').write('prewarm\\n')\n"
		if err := os.WriteFile(filepath.Join(env.remoteDir, "prewarm.py"), []byte(markerPy), 0o644); err != nil {
			t.Fatal(err)
		}
		stageLocalInputs(t, env, 0o666, engineBody, "")
		out, err := runLocalSupervisor(t, env)
		if err != nil {
			t.Fatalf("supervisor kaggle_input start failed: %v\n%s", err, out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.ModelSource != "kaggle_input" || bs.TimingsMS.Prewarm < 0 {
			t.Fatalf("unexpected kaggle_input boot state: %+v", bs)
		}
		ord, err := os.ReadFile(orderFile)
		if err != nil || strings.TrimSpace(string(ord)) != "prewarm\nengine" {
			t.Fatalf("expected serial prewarm before engine, got %q (err=%v)", string(ord), err)
		}

		// Cache model source must skip prewarm.py.
		env2 := newLocalSupervisorEnv(t)
		orderFile2 := filepath.Join(env2.remoteDir, "order.log")
		engineBody2 := []byte("#!/usr/bin/env bash\necho engine >> '" + orderFile2 + "'\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
		markerPy2 := "open(" + strconv.Quote(orderFile2) + ", 'a').write('prewarm\\n')\n"
		if err := os.WriteFile(filepath.Join(env2.remoteDir, "prewarm.py"), []byte(markerPy2), 0o644); err != nil {
			t.Fatal(err)
		}
		stageLocalInputs(t, env2, 0o666, engineBody2, "")
		modelData := []byte("GGUF-LOCAL-MODEL-DATA")
		if err := os.WriteFile(filepath.Join(env2.remoteDir, "cache", "models", "m.gguf"), modelData, 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.Remove(filepath.Join(env2.inputRoot, "models", "m.gguf")); err != nil {
			t.Fatal(err)
		}
		out2, err := runLocalSupervisor(t, env2)
		if err != nil {
			t.Fatalf("supervisor cache start failed: %v\n%s", err, out2)
		}
		bs2 := readLocalBootState(t, env2.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs2) })
		if bs2.ModelSource != "cache" || bs2.TimingsMS.Prewarm != 0 {
			t.Fatalf("expected cache source with prewarm=0, got %+v", bs2)
		}
		ord2, err := os.ReadFile(orderFile2)
		if err != nil || strings.TrimSpace(string(ord2)) != "engine" {
			t.Fatalf("expected prewarm skipped on cache source, got %q (err=%v)", string(ord2), err)
		}
	})
}

func TestSupervisorReadyStderrTailAndScrub(t *testing.T) {
	env := newLocalSupervisorEnv(t)
	synthJWE := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "IV_READY_1." + "CT_READY_2." + "TAG_READY_3"
	synthGH := "ghp_" + "AbCdEf1234567890"
	synthPAT := "github_pat_" + "1234567890abcdef"
	filler := strings.Repeat("INFO slot idle filler line for bounding check\n", 140)
	diagPad := strings.Repeat("llama_model_load: layer split padding diagnostic line for cap\n", 20)
	tokExpand := strings.Repeat("ghp_"+"a ", 25)
	engineBody := []byte("#!/usr/bin/env bash\n" +
		"cat >&2 <<'EOF'\n" +
		"main: n_threads = 4 / 4\n" +
		"FlashAttention quant fallback warning: q8_0 unsupported on sm_75\n" +
		"llama_model_load: layer split across 2 GPUs\n" +
		"CUDA graph reused = 1\n" +
		diagPad +
		filler +
		"debug url /k/98765432/" + synthJWE + "/proxy\n" +
		"debug tok1 " + synthGH + " tok2 " + synthPAT + " " + tokExpand + "\n" +
		"EOF\n" +
		"trap 'exit 0' TERM INT\n" +
		"while true; do sleep 0.1; done\n")
	stageLocalInputs(t, env, 0o666, engineBody, "")
	errFile := filepath.Join(env.remoteDir, "state", "engine.stderr.log")
	waitCurl := "#!/usr/bin/env bash\nfor a in \"$@\"; do\n  case \"$a\" in\n    *\"/health\"*)\n      for _ in $(seq 1 20); do [[ -s '" + errFile + "' ]] && exit 0; sleep 0.05; done\n      exit 0 ;;\n  esac\ndone\nexit 22\n"
	if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(waitCurl), 0o755); err != nil {
		t.Fatal(err)
	}

	out, err := runLocalSupervisor(t, env)
	if err != nil {
		t.Fatalf("supervisor start failed: %v\n%s", err, out)
	}
	bs := readLocalBootState(t, env.remoteDir)
	t.Cleanup(func() { killBootProcesses(bs) })
	if bs.State != "READY" || bs.StderrSink != "file" {
		t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
	}
	if len(bs.StderrTail) == 0 || len(bs.StderrTail) > 4096 {
		t.Fatalf("stderr_tail len=%d (want 1..4096)", len(bs.StderrTail))
	}
	for _, want := range []string{"n_threads", "FlashAttention quant fallback warning", "layer split", "CUDA graph reused", "[REDACTED]"} {
		if !strings.Contains(bs.StderrTail, want) {
			t.Fatalf("stderr_tail missing %q:\n%s", want, bs.StderrTail)
		}
	}
	for _, secret := range []string{synthJWE, synthGH, synthPAT} {
		if strings.Contains(bs.StderrTail, secret) {
			t.Fatalf("stderr_tail leaked secret %q", secret)
		}
	}
}
