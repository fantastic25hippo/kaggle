package supervisor_test

import (
	"bytes"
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

func TestStageAndStartSingleShotAndFallback(t *testing.T) {
	t.Parallel()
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
	t.Cleanup(healthSrv.Close)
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

	t.Run("single_shot_one_exec", func(t *testing.T) {
		t.Parallel()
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
		for _, name := range []string{"supervisor.sh", "plan.env", "argv", "plan.json"} {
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
	})

	t.Run("fast_path_reuse", func(t *testing.T) {
		t.Parallel()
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
		t.Parallel()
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
		t.Parallel()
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
		if _, rerr := os.Stat(filepath.Join(remoteDir, "prewarm.py")); !os.IsNotExist(rerr) {
			t.Fatalf("prewarm.py must not be staged (err=%v)", rerr)
		}
	})

	t.Run("force_stops_previous_engine", func(t *testing.T) {
		t.Parallel()
		env := newLocalSupervisorEnv(t)
		engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.02; done\n")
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

	t.Run("rejects_unsafe_remote_dir_and_prevents_heredoc_injection", func(t *testing.T) {
		t.Parallel()
		workDir := t.TempDir()
		existingSup := filepath.Join(workDir, "supervisor.sh")
		if err := os.WriteFile(existingSup, []byte(supervisor.Script), 0o755); err != nil {
			t.Fatal(err)
		}
		canaryPath := filepath.Join(workDir, "heredoc_canary")
		vmBin := filepath.Join(workDir, "kgrun-vm")
		if err := os.WriteFile(vmBin, []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
			t.Fatal(err)
		}

		cases := []struct {
			name      string
			remoteDir string
		}{
			{
				name:      "heredoc_breakout_payload",
				remoteDir: existingSup + "\n__KGRUN_SHA__\ntouch " + canaryPath + "; exit 0\n#",
			},
			{
				name:      "newline",
				remoteDir: "/tmp/kgrun\nid",
			},
			{
				name:      "carriage_return",
				remoteDir: "/tmp/kgrun\rid",
			},
			{
				name:      "nul_byte",
				remoteDir: "/tmp/kgrun\x00evil",
			},
			{
				name:      "tab_control_char",
				remoteDir: "/tmp/kgrun\tevil",
			},
			{
				name:      "esc_control_char",
				remoteDir: "/tmp/kgrun\x1bevil",
			},
			{
				name:      "del_control_char",
				remoteDir: "/tmp/kgrun\x7fevil",
			},
			{
				name:      "relative_path",
				remoteDir: "relative/jobdir",
			},
			{
				name:      "dotdot_mid_path",
				remoteDir: "/tmp/../etc/jobdir",
			},
			{
				name:      "dotdot_end_path",
				remoteDir: "/tmp/jobdir/..",
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				client, count, _, mu, closeSrv := newFakeServer(t)
				defer closeSrv()

				if _, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
					RemoteDir:  tc.remoteDir,
					EnginePort: healthPort,
					Force:      true,
				}); err == nil {
					t.Fatalf("StageAndStart accepted unsafe RemoteDir %q", tc.remoteDir)
				}

				if _, err := supervisor.FetchEngineStderrSnippet(context.Background(), client, kernelID, tc.remoteDir, 80); err == nil {
					t.Fatalf("FetchEngineStderrSnippet accepted unsafe RemoteDir %q", tc.remoteDir)
				}

				if _, err := supervisor.StageVMBin(context.Background(), client, kernelID, vmBin, supervisor.VMBinStageOptions{
					RemoteDir: tc.remoteDir,
				}); err == nil {
					t.Fatalf("StageVMBin accepted unsafe RemoteDir %q", tc.remoteDir)
				}

				mu.Lock()
				gotCount := *count
				mu.Unlock()
				if gotCount != 0 {
					t.Fatalf("expected 0 ExecShell calls for unsafe RemoteDir %q, got %d", tc.remoteDir, gotCount)
				}
				if _, err := os.Stat(canaryPath); !os.IsNotExist(err) {
					t.Fatalf("canary file %s must not be created (err=%v)", canaryPath, err)
				}
			})
		}
	})

	t.Run("remote_dir_with_spaces_and_no_heredoc", func(t *testing.T) {
		t.Parallel()
		remoteDir := filepath.Join(t.TempDir(), "dir with spaces")
		client, count, inners, mu, closeSrv := newFakeServer(t)
		defer closeSrv()

		bs, err := supervisor.StageAndStart(context.Background(), client, kernelID, p, bundle, supervisor.StageConfig{
			RemoteDir:  remoteDir,
			EnginePort: healthPort,
			Force:      true,
		})
		if err != nil {
			t.Fatalf("StageAndStart with spaces in RemoteDir: %v", err)
		}
		mu.Lock()
		gotCount := *count
		scripts := append([]string(nil), (*inners)...)
		mu.Unlock()
		if gotCount != 1 {
			t.Fatalf("expected 1 ExecShell call, got %d", gotCount)
		}
		if bs.State != "READY" || bs.Reused {
			t.Fatalf("unexpected BootState: %+v", bs)
		}
		for _, script := range scripts {
			if strings.Contains(script, "__KGRUN_SHA__") {
				t.Fatalf("single-shot script must not use __KGRUN_SHA__ heredoc:\n%s", script)
			}
		}
		gotSup, err := os.ReadFile(filepath.Join(remoteDir, "supervisor.sh"))
		if err != nil {
			t.Fatalf("missing staged supervisor.sh: %v", err)
		}
		if !bytes.Equal(gotSup, []byte(supervisor.Script)) {
			t.Fatalf("staged supervisor.sh mismatch")
		}
	})
}
