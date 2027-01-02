package tests

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"
)

func writeFakeVMBin(t *testing.T) (string, string) {
	t.Helper()
	p := filepath.Join(t.TempDir(), "kgrun-vm")
	content := []byte("#!/bin/sh\necho fake-kgrun-vm\n")
	if err := os.WriteFile(p, content, 0o755); err != nil {
		t.Fatal(err)
	}
	sum := sha256.Sum256(content)
	return p, hex.EncodeToString(sum[:])
}

func TestCLIUpWarmFastPathSkipsStageVMBinAndReusesOrRestartsProxy(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	cfgDir, alphaSHA := writePR3TestConfigs(t)
	fakeVMBin, vmSHA := writeFakeVMBin(t)
	rtDir := t.TempDir()
	urlFile := filepath.Join(rtDir, "kgrun.url")
	pidFile := filepath.Join(rtDir, "kgrun.pid")
	logFile := filepath.Join(rtDir, "kgrun.log")
	listen := freeLoopbackAddr(t)

	var mu sync.Mutex
	stageVMBinCalls := 0
	stagePayloadCalls := 0
	readyBootJSON := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_VM_CACHED__"):
			mu.Lock()
			stageVMBinCalls++
			mu.Unlock()
			return "__KGRUN_VM_CACHED__\n" + marker + "0\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			mu.Lock()
			stagePayloadCalls++
			mu.Unlock()
			if strings.Contains(script, "__KGRUN_REUSED__") {
				return "__KGRUN_REUSED__\n" + readyBootJSON + "\n" + marker + "0\n", "", 0
			}
			return readyBootJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return readyBootJSON + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	_ = vmSHA
	srv.mu.Lock()
	srv.modelsBody = `{"data":[{"id":"model-alpha"}]}`
	srv.mu.Unlock()

	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}
	killPidfileOnCleanup(t, pidFile)

	runUpWithVMBin := func(extraArgs ...string) (string, string, int) {
		args := append([]string{"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile}, extraArgs...)
		cmd := exec.Command(bin, args...)
		env := append(baseEnvWithoutURL(), "KGRUN_URL_FILE="+urlFile, "XDG_RUNTIME_DIR="+filepath.Dir(urlFile), "KGRUN_VM_BIN="+fakeVMBin)
		cmd.Env = env
		out, err := cmd.Output()
		stderr := ""
		ec := 0
		if err != nil {
			if ee, ok := err.(*exec.ExitError); ok {
				ec = ee.ExitCode()
				stderr = string(ee.Stderr)
			} else {
				ec = -1
			}
		}
		return string(out), stderr, ec
	}

	// 1. First warm up: remote is already READY; starts local proxy, skips StageVMBin and staging payloads.
	out1, err1, ec1 := runUpWithVMBin()
	if ec1 != 0 {
		t.Fatalf("warm up #1 failed ec=%d out=%q err=%q", ec1, out1, err1)
	}
	pid1 := readPidfile(t, pidFile)
	mu.Lock()
	gotVM, gotStage := stageVMBinCalls, stagePayloadCalls
	mu.Unlock()
	if gotVM != 0 || gotStage != 0 {
		t.Fatalf("warm up #1 expected 0 StageVMBin and 0 staging payloads, got vm=%d stage=%d", gotVM, gotStage)
	}

	// 2. Second warm up with identical flags: preserves exact local proxy PID, 0 StageVMBin, 0 staging payloads.
	out2, err2, ec2 := runUpWithVMBin()
	if ec2 != 0 {
		t.Fatalf("warm up #2 failed ec=%d out=%q err=%q", ec2, out2, err2)
	}
	pid2 := readPidfile(t, pidFile)
	if pid2 != pid1 {
		t.Fatalf("warm up #2 restarted local proxy: pid1=%d pid2=%d", pid1, pid2)
	}
	mu.Lock()
	gotVM, gotStage = stageVMBinCalls, stagePayloadCalls
	mu.Unlock()
	if gotVM != 0 || gotStage != 0 {
		t.Fatalf("warm up #2 expected 0 StageVMBin and 0 staging payloads, got vm=%d stage=%d", gotVM, gotStage)
	}

	// 3. Idle timeout drift restarts local proxy.
	out3, err3, ec3 := runUpWithVMBin("--idle-timeout", "5m")
	if ec3 != 0 {
		t.Fatalf("warm up idle-timeout drift failed ec=%d out=%q err=%q", ec3, out3, err3)
	}
	pid3 := readPidfile(t, pidFile)
	if pid3 == pid2 {
		t.Fatalf("expected idle-timeout drift to restart local proxy, kept pid=%d", pid3)
	}

	// 4. --force bypasses warm short-circuit and restarts local proxy.
	out4, err4, ec4 := runUpWithVMBin("--idle-timeout", "5m", "--force")
	if ec4 != 0 {
		t.Fatalf("warm up --force failed ec=%d out=%q err=%q", ec4, out4, err4)
	}
	pid4 := readPidfile(t, pidFile)
	if pid4 == pid3 {
		t.Fatalf("expected --force to restart local proxy, kept pid=%d", pid4)
	}
	mu.Lock()
	gotVM, gotStage = stageVMBinCalls, stagePayloadCalls
	mu.Unlock()
	if gotVM == 0 || gotStage == 0 {
		t.Fatalf("expected --force to run StageVMBin and StageAndStart, got vm=%d stage=%d", gotVM, gotStage)
	}

	// 5. --reconfigure bypasses warm short-circuit and restarts local proxy.
	out5, err5, ec5 := runUpWithVMBin("--idle-timeout", "5m", "--reconfigure")
	if ec5 != 0 {
		t.Fatalf("warm up --reconfigure failed ec=%d out=%q err=%q", ec5, out5, err5)
	}
	pid5 := readPidfile(t, pidFile)
	if pid5 == pid4 {
		t.Fatalf("expected --reconfigure to restart local proxy, kept pid=%d", pid5)
	}

	// 6. Listen address change restarts local proxy on new address.
	listen2 := freeLoopbackAddr(t)
	argsListen2 := []string{"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen2, "--pidfile", pidFile, "--log", logFile, "--idle-timeout", "5m"}
	cmdL2 := exec.Command(bin, argsListen2...)
	cmdL2.Env = append(baseEnvWithoutURL(), "KGRUN_URL_FILE="+urlFile, "XDG_RUNTIME_DIR="+filepath.Dir(urlFile), "KGRUN_VM_BIN="+fakeVMBin)
	if outL2, errL2 := cmdL2.CombinedOutput(); errL2 != nil {
		t.Fatalf("listen drift up failed: %v\n%s", errL2, outL2)
	}
	pid6 := readPidfile(t, pidFile)
	if pid6 == pid5 {
		t.Fatalf("expected listen drift to restart local proxy, kept pid=%d", pid6)
	}
}

func TestCLIUpColdStagesVMBinBeforeCollectGPU(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	cfgDir, alphaSHA := writePR3TestConfigs(t)
	fakeVMBin, vmSHA := writeFakeVMBin(t)
	wantRemoteBin := "/tmp/kgrun/bin/kgrun-vm-" + vmSHA

	rtDir := t.TempDir()
	urlFile := filepath.Join(rtDir, "kgrun.url")
	pidFile := filepath.Join(rtDir, "kgrun.pid")
	logFile := filepath.Join(rtDir, "kgrun.log")
	listen := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidFile)

	var mu sync.Mutex
	var order []string
	var stageVMBinCalls int
	var collectScript string
	readyBootJSON := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`

	var srv *fakeJWSServer
	srv = newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_VM_CACHED__"):
			mu.Lock()
			stageVMBinCalls++
			order = append(order, "stage_vm_bin")
			mu.Unlock()
			return "__KGRUN_VM_CACHED__\n" + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_GPU_"):
			mu.Lock()
			order = append(order, "collect_gpu")
			collectScript = script
			mu.Unlock()
			si := strings.Index(script, "__KGRUN_GPU_")
			pfx := script[si : si+strings.Index(script[si:], "SMI")]
			out := "\n" + pfx + "SMI\n0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" +
				pfx + "PROBESYS\n" + `{"rlimit_memlock_bytes":67108864,"disk_read_mb_s":{"/kaggle/input":250.5}}` + "\n" +
				pfx + "CUDA\n" + `{"p2p_matrix":[[true,true],[true,true]],"cuda_pinned_max_mib":128}` + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			mu.Lock()
			order = append(order, "stage_and_start")
			mu.Unlock()
			srv.mu.Lock()
			srv.healthCode = http.StatusOK
			srv.mu.Unlock()
			return readyBootJSON + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	srv.mu.Lock()
	srv.healthCode = http.StatusServiceUnavailable
	srv.modelsBody = `{"data":[{"id":"model-alpha"}]}`
	srv.mu.Unlock()

	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}

	cmd := exec.Command(bin, "up", "--configs-dir", cfgDir, "--model", "model-alpha", "--collect-gpu", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	cmd.Env = append(baseEnvWithoutURL(), "KGRUN_URL_FILE="+urlFile, "XDG_RUNTIME_DIR="+filepath.Dir(urlFile), "KGRUN_VM_BIN="+fakeVMBin)
	outBytes, err := cmd.Output()
	if err != nil {
		t.Fatalf("cold up --collect-gpu failed: %v", err)
	}

	mu.Lock()
	gotOrder := append([]string(nil), order...)
	gotStageVM := stageVMBinCalls
	gotCollectScript := collectScript
	mu.Unlock()

	if gotStageVM != 1 {
		t.Fatalf("expected StageVMBin called exactly once (not re-staged in StageAndStart), got %d (order=%v)", gotStageVM, gotOrder)
	}
	if len(gotOrder) < 3 || gotOrder[0] != "stage_vm_bin" || gotOrder[1] != "collect_gpu" || gotOrder[2] != "stage_and_start" {
		t.Fatalf("expected order [stage_vm_bin collect_gpu stage_and_start], got %v", gotOrder)
	}
	if !strings.Contains(gotCollectScript, wantRemoteBin) {
		t.Fatalf("CollectGPU script did not receive staged VMBinPath %q", wantRemoteBin)
	}

	var resp struct {
		Ready bool `json:"ready"`
		GPU   *struct {
			Host struct {
				RLimitMemlockBytes int64 `json:"rlimit_memlock_bytes"`
			} `json:"host"`
		} `json:"gpu"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(outBytes))), &resp); err != nil {
		t.Fatalf("decode cold up JSON: %v", err)
	}
	if !resp.Ready || resp.GPU == nil || resp.GPU.Host.RLimitMemlockBytes != 67108864 {
		t.Fatalf("expected cold up GPU probe-sys RLimitMemlockBytes=67108864, got %+v", resp)
	}
}

func TestCLIServeZeroIdleTimeoutNoIdleFileOnInference(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = io.WriteString(w, `{"id":"cmpl-1","choices":[{"message":{"content":"hi"}}]}`)
	})

	dir := t.TempDir()
	pidFile := filepath.Join(dir, "kgrun.pid")
	idleFile := pidFile + ".idle.json"
	addr := freeLoopbackAddr(t)

	cmd := exec.Command(bin, "serve", "--read-stdin", "--listen", addr, "--idle-timeout", "0", "--pidfile", pidFile)
	cmd.Env = baseEnvWithoutURL()
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = cmd.Process.Signal(syscall.SIGTERM)
		_ = cmd.Wait()
	}()
	_, _ = io.WriteString(stdin, rawURL+"\n")
	_ = stdin.Close()

	// Wait for proxy bind.
	bound := false
	for dl := time.Now().Add(3 * time.Second); time.Now().Before(dl); time.Sleep(15 * time.Millisecond) {
		resp, err := http.Get("http://" + addr + "/health")
		if err == nil {
			_ = resp.Body.Close()
			bound = true
			break
		}
	}
	if !bound {
		t.Fatal("kgrun serve did not bind")
	}

	// Send several /v1/chat/completions requests.
	for i := 0; i < 5; i++ {
		resp, err := http.Post("http://"+addr+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m","messages":[{"role":"user","content":"hi"}]}`))
		if err != nil {
			t.Fatalf("inference request %d failed: %v", i, err)
		}
		_, _ = io.Copy(io.Discard, resp.Body)
		_ = resp.Body.Close()
	}

	if _, err := os.Stat(idleFile); !os.IsNotExist(err) {
		t.Fatalf("expected zero .idle.json disk writes when --idle-timeout=0, but %s exists (err=%v)", idleFile, err)
	}
}
