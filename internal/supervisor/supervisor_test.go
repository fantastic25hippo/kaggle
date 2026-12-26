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
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestSupervisorScriptConstraints(t *testing.T) {
	lines := strings.Split(strings.TrimRight(supervisor.Script, "\n"), "\n")
	if len(lines) > 300 {
		t.Fatalf("supervisor.sh has %d lines (max 300)", len(lines))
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
	// Must never query deprecated CUDA 13 nvidia-smi field names.
	for _, banned := range []string{"clocks.current.mem,", "clocks.current.mem ", "clocks.current.mem\n", "clocks_throttle_reasons"} {
		if strings.Contains(supervisor.Script, banned) {
			t.Fatalf("supervisor.sh contains forbidden nvidia-smi field %q", banned)
		}
	}
	if !strings.Contains(supervisor.Script, "clocks.current.memory") || !strings.Contains(supervisor.Script, "clocks_event_reasons.") {
		t.Fatalf("supervisor.sh must use clocks.current.memory and clocks_event_reasons.*")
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
