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
	"sync/atomic"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func TestStageAndStartCoalescedVMBinNoopAndRESTMiss(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..VM_IV_1.VM_CT_2.VM_TAG_3"
	basePath := "/k/12345678/" + jwe + "/proxy"
	const kernelID = "kern-vm-coalesce"

	engineSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/health":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"status":"ok"}`))
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"m-a"}]}`))
		default:
			http.NotFound(w, r)
		}
	}))
	defer engineSrv.Close()
	portStr := engineSrv.URL[strings.LastIndex(engineSrv.URL, ":")+1:]
	enginePort, err := strconv.Atoi(portStr)
	if err != nil {
		t.Fatal(err)
	}

	readyBS := supervisor.BootState{
		State: "READY", PlanSHA256: "abc123", HardwareID: "t4x2", EngineID: "eng-a",
		EngineVersion: "v1", ModelID: "m-a", EngineSource: "kaggle_input",
		ModelSource: "kaggle_input", VerifyMode: "fast_size_magic", StderrSink: "file",
		BootID: "b-vm", PID: 0, PGID: 0, PIDStarttime: "",
		VRAMPreMiB: []int{0, 0}, VRAMPostMiB: []int{12000, 11800},
	}
	readyJSON, _ := json.Marshal(readyBS)

	newMockServer := func(t *testing.T, workDir string, failRESTPut bool) (*jws.Client, *atomic.Int32, *atomic.Int32, func()) {
		t.Helper()
		var wsExecs, restPuts atomic.Int32
		startRe := regexp.MustCompile(`KGRUN_REMOTE_DIR='[^']+' bash '[^']+supervisor\.sh' start`)
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPut && strings.Contains(r.URL.Path, "/api/contents/") {
				restPuts.Add(1)
				if failRESTPut {
					w.WriteHeader(http.StatusForbidden)
					return
				}
				var payload struct {
					Content string `json:"content"`
				}
				if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				raw, err := base64.StdEncoding.DecodeString(payload.Content)
				if err != nil {
					w.WriteHeader(http.StatusBadRequest)
					return
				}
				name := r.URL.Path[strings.LastIndex(r.URL.Path, "/")+1:]
				if err := os.WriteFile(filepath.Join(workDir, name), raw, 0o644); err != nil {
					w.WriteHeader(http.StatusInternalServerError)
					return
				}
				w.WriteHeader(http.StatusCreated)
				_, _ = w.Write([]byte(`{"type":"file"}`))
				return
			}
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
				wsExecs.Add(1)
				runScript := startRe.ReplaceAllString(inner, "printf '%s\\n' '"+string(readyJSON)+"'")
				cmd := exec.Command("bash", "-c", runScript)
				cmd.Dir = workDir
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
				var writeMu sync.Mutex
				writeMsg := func(channel, msgType string, content map[string]any) {
					writeMu.Lock()
					defer writeMu.Unlock()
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
		return jws.New(sec, srv.Client()), &wsExecs, &restPuts, srv.Close
	}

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

	localVM := writeFakeVMBin(t, t.TempDir(), "#!/bin/sh\necho kgrun-vm\n", 0o755)
	vmSHA, err := supervisor.VMBinSHA256(localVM)
	if err != nil {
		t.Fatal(err)
	}

	t.Run("cached_vmbin_noop_uses_single_exec_dial", func(t *testing.T) {
		remoteDir := t.TempDir()
		workDir := t.TempDir()
		if err := os.MkdirAll(filepath.Join(remoteDir, "state"), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(remoteDir, "state", "boot.json"), append(readyJSON, '\n'), 0o600); err != nil {
			t.Fatal(err)
		}
		remoteVM := supervisor.RemoteVMBinPath(remoteDir, vmSHA)
		if err := os.MkdirAll(filepath.Dir(remoteVM), 0o755); err != nil {
			t.Fatal(err)
		}
		rawVM, _ := os.ReadFile(localVM)
		if err := os.WriteFile(remoteVM, rawVM, 0o755); err != nil {
			t.Fatal(err)
		}
		client, wsExecs, restPuts, closeSrv := newMockServer(t, workDir, false)
		defer closeSrv()

		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, EnginePort: enginePort, VMBinPath: localVM,
		})
		if err != nil {
			t.Fatalf("StageAndStart cached noop: %v", err)
		}
		if !bs.Reused || bs.State != "READY" {
			t.Fatalf("expected Reused=true State=READY, got %+v", bs)
		}
		if wsExecs.Load() != 1 {
			t.Fatalf("cached kgrun-vm noop issued %d ExecShell dials, want exactly 1", wsExecs.Load())
		}
		if restPuts.Load() != 0 {
			t.Fatalf("cached kgrun-vm noop issued %d REST PUTs, want 0", restPuts.Load())
		}
		if !strings.Contains(bs.V1ModelsJSON, `"m-a"`) {
			t.Fatalf("expected loopback V1ModelsJSON to contain m-a, got %q", bs.V1ModelsJSON)
		}
	})

	t.Run("cold_vmbin_rest_miss_folds_finalize_into_stage_and_start", func(t *testing.T) {
		remoteDir := t.TempDir()
		workDir := t.TempDir()
		client, wsExecs, restPuts, closeSrv := newMockServer(t, workDir, false)
		defer closeSrv()

		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, EnginePort: enginePort, VMBinPath: localVM,
		})
		if err != nil {
			t.Fatalf("StageAndStart cold REST miss: %v", err)
		}
		if bs.Reused || bs.State != "READY" {
			t.Fatalf("expected Reused=false State=READY, got %+v", bs)
		}
		if restPuts.Load() != 1 {
			t.Fatalf("expected 1 REST PUT on cache miss, got %d", restPuts.Load())
		}
		// 1st ExecShell detects missing kgrun-vm; 2nd ExecShell runs folded REST finalize + stage + start.
		if wsExecs.Load() != 2 {
			t.Fatalf("expected 2 ExecShell dials on cold REST cache miss (no separate finalize dial), got %d", wsExecs.Load())
		}
		remoteVM := supervisor.RemoteVMBinPath(remoteDir, vmSHA)
		if fi, err := os.Stat(remoteVM); err != nil || fi.Mode()&0o111 == 0 {
			t.Fatalf("expected executable staged kgrun-vm at %s (fi=%v err=%v)", remoteVM, fi, err)
		}
		if _, err := os.Stat(filepath.Join(workDir, filepath.Base(remoteVM)+".gz")); !os.IsNotExist(err) {
			t.Fatalf("expected uploaded .gz to be removed after finalize (err=%v)", err)
		}
		if !strings.Contains(bs.V1ModelsJSON, `"m-a"`) {
			t.Fatalf("expected loopback V1ModelsJSON on cold boot, got %q", bs.V1ModelsJSON)
		}
	})

	t.Run("rest_put_failure_falls_back_to_chunked_upload", func(t *testing.T) {
		remoteDir := t.TempDir()
		workDir := t.TempDir()
		client, wsExecs, restPuts, closeSrv := newMockServer(t, workDir, true)
		defer closeSrv()

		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, EnginePort: enginePort, VMBinPath: localVM, VMBinChunkBytes: 16,
		})
		if err != nil {
			t.Fatalf("StageAndStart REST fallback: %v", err)
		}
		if bs.State != "READY" {
			t.Fatalf("expected READY after chunked fallback, got %+v", bs)
		}
		if restPuts.Load() != 1 {
			t.Fatalf("expected 1 failed REST PUT attempt before chunked fallback, got %d", restPuts.Load())
		}
		if wsExecs.Load() < 4 {
			t.Fatalf("expected chunked fallback ExecShell calls (>=4), got %d", wsExecs.Load())
		}
		remoteVM := supervisor.RemoteVMBinPath(remoteDir, vmSHA)
		if fi, err := os.Stat(remoteVM); err != nil || fi.Mode()&0o111 == 0 {
			t.Fatalf("expected executable staged kgrun-vm after fallback at %s", remoteVM)
		}
	})
}
