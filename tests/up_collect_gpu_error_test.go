package tests

import (
	"encoding/json"
	"net/http"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestKgrunUpCollectGPUFailureLogsPhaseFail(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	cfgDir, alphaSHA := writePR3TestConfigs(t)

	rtDir := t.TempDir()
	stateHome := t.TempDir()
	runsDir := filepath.Join(t.TempDir(), "runs")
	urlFile := filepath.Join(rtDir, "kgrun.url")
	pidFile := filepath.Join(rtDir, "kgrun.pid")
	logFile := filepath.Join(rtDir, "kgrun.log")
	listen := freeLoopbackAddr(t)

	readyBootJSON := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_REUSED__"):
			return readyBootJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_GPU_"):
			return "malformed output without nonce markers\n" + marker + "1\n", "nvidia-smi failed\n", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	srv.mu.Lock()
	srv.modelsBody = `{"data":[{"id":"model-alpha"}]}`
	srv.mu.Unlock()

	if _, _, ec := runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}
	t.Cleanup(func() {
		srv.mu.Lock()
		srv.healthCode = http.StatusServiceUnavailable
		srv.mu.Unlock()
		_, _, _ = runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, "", "stop", "--pidfile", pidFile, "--vram-timeout", "300ms", "--allow-empty-vram")
	})

	out, errOut, ec := runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, "",
		"up", "--collect-gpu", "--configs-dir", cfgDir, "--model", "model-alpha",
		"--listen", listen, "--pidfile", pidFile, "--log", logFile)
	if ec != 0 {
		t.Fatalf("expected kgrun up to continue with fallback planning on collect_gpu failure, got ec=%d out=%q err=%q", ec, out, errOut)
	}
	if !strings.Contains(errOut, "phase=collect_gpu status=failed") {
		t.Fatalf("expected collect_gpu phaseFail in stderr, got:\n%s", errOut)
	}
	if strings.Contains(errOut, "phase=collect_gpu status=done") {
		t.Fatalf("did not expect collect_gpu phaseDone on telemetry failure, got:\n%s", errOut)
	}
	var resp map[string]any
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &resp); err != nil {
		t.Fatalf("unmarshal upResponse: %v (raw=%q)", err, out)
	}
	if _, hasGPU := resp["gpu"]; hasGPU {
		t.Fatalf("expected gpu field to be omitted from upResponse on collect_gpu failure, got %v", resp["gpu"])
	}
}
