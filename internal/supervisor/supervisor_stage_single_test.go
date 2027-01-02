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

func TestStageAndStartSingleShotReuseAndValidation(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0.." + "TEST_IV_0001." + "TEST_CT_0002." + "TEST_TAG_0003"
	basePath := "/k/12345678/" + jwe + "/proxy"
	const kernelID = "kern-ss-1"

	readyBS := supervisor.BootState{
		State: "READY", PlanSHA256: "abc123", HardwareID: "t4x2", EngineID: "eng-a",
		EngineVersion: "v1", ModelID: "m-a", EngineSource: "kaggle_input",
		ModelSource: "kaggle_input", VerifyMode: "fast_size_magic", StderrSink: "file",
		BootID: "b-ss", PID: 1234, PGID: 1234, PIDStarttime: "42",
		VRAMPreMiB: []int{0, 0}, VRAMPostMiB: []int{12000, 11800},
	}
	readyJSON, _ := json.Marshal(readyBS)

	newFakeServer := func(t *testing.T, reuseReply bool) (*jws.Client, *int, *[]string, *sync.Mutex, func()) {
		t.Helper()
		var mu sync.Mutex
		execCount := 0
		var inners []string
		startRe := regexp.MustCompile(`(?m)^.*supervise start.*$`)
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

				repl := "printf '%s\\n' '" + string(readyJSON) + "'"
				if reuseReply && !strings.Contains(inner, "--force") {
					repl = "printf '__KGRUN_REUSED__\\n%s\\n' '" + string(readyJSON) + "'"
				}
				runScript := startRe.ReplaceAllString(inner, repl)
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

	t.Run("single_shot_one_exec_plan_json_only", func(t *testing.T) {
		remoteDir := t.TempDir()
		client, count, _, mu, closeSrv := newFakeServer(t, false)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir,
		})
		if err != nil {
			t.Fatalf("StageAndStart: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount != 1 {
			t.Fatalf("expected 1 ExecShell call, got %d", gotCount)
		}
		if bs.State != "READY" || bs.Reused {
			t.Fatalf("unexpected BootState: %+v", bs)
		}
		if _, err := os.Stat(filepath.Join(remoteDir, "plan.json")); err != nil {
			t.Fatalf("missing staged plan.json: %v", err)
		}
		for _, legacy := range []string{"supervisor.sh", "plan.env", "argv"} {
			if _, err := os.Stat(filepath.Join(remoteDir, legacy)); !os.IsNotExist(err) {
				t.Fatalf("legacy file %s must not be staged", legacy)
			}
		}
	})

	t.Run("fast_path_reuse", func(t *testing.T) {
		remoteDir := t.TempDir()
		client, count, _, mu, closeSrv := newFakeServer(t, true)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir,
		})
		if err != nil {
			t.Fatalf("StageAndStart reuse: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount != 1 || !bs.Reused || bs.State != "READY" {
			t.Fatalf("expected 1 call + Reused=true State=READY, got count=%d bs=%+v", gotCount, bs)
		}
	})

	t.Run("force_bypasses_reuse", func(t *testing.T) {
		remoteDir := t.TempDir()
		client, count, _, mu, closeSrv := newFakeServer(t, true)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, Force: true,
		})
		if err != nil {
			t.Fatalf("StageAndStart force: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount != 1 || bs.Reused || bs.State != "READY" {
			t.Fatalf("expected 1 call + Reused=false State=READY with Force=true, got count=%d bs=%+v", gotCount, bs)
		}
	})

	t.Run("rejects_unsafe_remote_dir", func(t *testing.T) {
		workDir := t.TempDir()
		vmBin := writeFakeVMBin(t, workDir, "#!/bin/sh\nexit 0\n", 0o755)
		cases := []string{
			"/tmp/kgrun\nid",
			"/tmp/kgrun\rid",
			"/tmp/kgrun\x00evil",
			"/tmp/kgrun\tevil",
			"/tmp/kgrun\x1bevil",
			"/tmp/kgrun\x7fevil",
			"relative/jobdir",
			"/tmp/../etc/jobdir",
			"/tmp/jobdir/..",
		}
		for _, rd := range cases {
			client, count, _, mu, closeSrv := newFakeServer(t, false)
			if _, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{RemoteDir: rd, Force: true}); err == nil {
				t.Fatalf("StageAndStart accepted unsafe RemoteDir %q", rd)
			}
			if _, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, kernelID, rd, 80); err == nil {
				t.Fatalf("FetchEngineStderrSnippet accepted unsafe RemoteDir %q", rd)
			}
			if _, err := supervisor.StageVMBin(context.Background(), client, kernelID, vmBin, supervisor.VMBinStageOptions{RemoteDir: rd}); err == nil {
				t.Fatalf("StageVMBin accepted unsafe RemoteDir %q", rd)
			}
			mu.Lock()
			gotCount := *count
			mu.Unlock()
			closeSrv()
			if gotCount != 0 {
				t.Fatalf("expected 0 ExecShell calls for unsafe RemoteDir %q, got %d", rd, gotCount)
			}
		}
	})

	t.Run("remote_dir_with_spaces", func(t *testing.T) {
		remoteDir := filepath.Join(t.TempDir(), "dir with spaces")
		client, count, _, mu, closeSrv := newFakeServer(t, false)
		defer closeSrv()
		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir: remoteDir, Force: true,
		})
		if err != nil {
			t.Fatalf("StageAndStart with spaces: %v", err)
		}
		mu.Lock()
		gotCount := *count
		mu.Unlock()
		if gotCount != 1 || bs.State != "READY" {
			t.Fatalf("expected 1 call + READY, got count=%d bs=%+v", gotCount, bs)
		}
		if _, err := os.Stat(filepath.Join(remoteDir, "plan.json")); err != nil {
			t.Fatalf("missing staged plan.json in spaced dir: %v", err)
		}
	})
}
