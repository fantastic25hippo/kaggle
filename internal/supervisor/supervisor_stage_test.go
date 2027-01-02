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
	"sync"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestStageAndStartRESTVMBinAndPlanOnly(t *testing.T) {
	const jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
	const basePath = "/k/12345678/" + jwe + "/proxy"
	const kernelID = "kern-sup-1"

	var (
		mu       sync.Mutex
		commands []string
		restPuts int
	)
	stagedRoot := t.TempDir()
	kernelCWD := t.TempDir()

	readyBS := supervisor.BootState{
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
	readyJSON, _ := json.Marshal(readyBS)

	// Fake local kgrun-vm binary that prints readyJSON when invoked with `supervise start`.
	localVMBin := writeFakeVMBin(t, t.TempDir(), "#!/usr/bin/env bash\nprintf '%s\\n' '"+string(readyJSON)+"'\n", 0o755)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodPut && strings.Contains(r.URL.Path, "/api/contents/"):
			name := strings.TrimPrefix(r.URL.Path, basePath+"/api/contents/")
			var body struct {
				Content string `json:"content"`
			}
			if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			raw, err := base64.StdEncoding.DecodeString(body.Content)
			if err != nil {
				http.Error(w, err.Error(), 400)
				return
			}
			if err := os.WriteFile(filepath.Join(kernelCWD, name), raw, 0o644); err != nil {
				http.Error(w, err.Error(), 500)
				return
			}
			mu.Lock()
			restPuts++
			mu.Unlock()
			w.WriteHeader(http.StatusCreated)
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
				code := req.Content.Code
				marker := ""
				if m := regexp.MustCompile(`(__KGRUN_EXIT_[0-9a-f]+:)`).FindStringSubmatch(code); len(m) == 2 {
					marker = m[1]
				}
				inner := code
				if m := regexp.MustCompile(`b64decode\('([^']+)'\)`).FindStringSubmatch(code); len(m) == 2 {
					if decoded, derr := base64.StdEncoding.DecodeString(m[1]); derr == nil {
						inner = string(decoded)
					}
				}
				mu.Lock()
				commands = append(commands, inner)
				mu.Unlock()

				cmd := exec.Command("bash", "-c", inner)
				cmd.Dir = kernelCWD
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
		Hardware: map[string]config.Hardware{"t4x2": {ID: "t4x2", Arch: "sm_75", GPUCount: 2, VRAMPerGPUMiB: 14911, VRAMSafetyHeadroomMiB: 1024}},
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

	var phases []string
	bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
		RemoteDir: stagedRoot,
		VMBinPath: localVMBin,
		OnPhase:   func(phase string) { phases = append(phases, phase) },
	})
	if err != nil {
		t.Fatalf("StageAndStart: %v", err)
	}
	if got := strings.Join(phases, ","); got != "stage_vm_bin,stage_files,supervisor_start" {
		t.Fatalf("phases=%q want stage_vm_bin,stage_files,supervisor_start", got)
	}
	if bs.State != "READY" || bs.StderrSink != "file" || bs.PID != 4242 {
		t.Fatalf("unexpected BootState: %+v", bs)
	}

	mu.Lock()
	puts := restPuts
	cmds := append([]string(nil), commands...)
	mu.Unlock()
	if puts != 1 {
		t.Fatalf("expected 1 REST PUT for kgrun-vm, got %d", puts)
	}
	// Only plan.json and bin/kgrun-vm-* must be staged; never supervisor.sh, plan.env, or argv.
	if _, err := os.Stat(filepath.Join(stagedRoot, "plan.json")); err != nil {
		t.Fatalf("missing staged plan.json: %v", err)
	}
	for _, forbidden := range []string{"supervisor.sh", "plan.env", "argv"} {
		if _, err := os.Stat(filepath.Join(stagedRoot, forbidden)); !os.IsNotExist(err) {
			t.Fatalf("forbidden legacy file %s was staged", forbidden)
		}
	}
	for _, c := range cmds {
		if strings.Contains(c, "python3") {
			t.Fatalf("StageAndStart must not embed python3: %s", c)
		}
	}
}
