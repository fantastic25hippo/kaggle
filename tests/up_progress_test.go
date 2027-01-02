package tests

import (
	"encoding/json"
	"net/http"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestKgrunUpStderrProgressAndHeartbeats(t *testing.T) {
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

	var mu sync.Mutex
	b64Buf := map[string]string{}
	stagedFiles := map[string][]byte{}
	readyBootJSON := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if out, ec, _, handled := handleFakeStageScript(script, b64Buf, stagedFiles, &mu); handled {
			return out + marker + strconv.Itoa(ec) + "\n", "", 0
		}
		if strings.Contains(script, "supervise start") {
			return readyBootJSON + "\n" + marker + "0\n", "", 120 * time.Millisecond
		}
		if strings.Contains(script, "supervise stop") {
			return `{"killed_engine":true,"killed_dmon":true,"pid_absent":false,"vram_used_mib":[0,0],"vram_ok":true}` + "\n" + marker + "0\n", "", 0
		}
		return marker + "0\n", "", 0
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

	env := append(baseEnvWithoutURL(),
		"KGRUN_NO_SYSTEMD=1",
		"KGRUN_URL_FILE="+urlFile,
		"XDG_RUNTIME_DIR="+filepath.Dir(urlFile),
		"XDG_STATE_HOME="+stateHome,
		"KGRUN_RUNS_DIR="+runsDir,
		"KGRUN_HEARTBEAT_INTERVAL=30ms",
	)
	stdout, stderr, code := runKgrun(t, bin, env, "",
		"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	if code != 0 {
		t.Fatalf("kgrun up failed code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	assertNoSecretLeak(t, srv.secretURL, stdout, stderr)

	var out struct {
		Ready        bool   `json:"ready"`
		Listen       string `json:"listen"`
		Bootstrapped bool   `json:"bootstrapped"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("stdout not valid JSON: %v (%q)", err, stdout)
	}
	if !out.Ready || out.Listen != listen || !out.Bootstrapped {
		t.Fatalf("unexpected up JSON: %+v", out)
	}

	for _, want := range []string{
		"phase=config_load status=start",
		"phase=config_load status=done",
		"phase=ensure_kernel status=start",
		"phase=ensure_kernel status=done",
		"phase=plan_compile status=start",
		"phase=plan_compile status=done",
		"phase=stage_files status=start",
		"phase=supervisor_start status=start",
		"phase=supervisor_start status=running elapsed=",
		"phase=local_proxy status=start",
		"phase=local_proxy status=done",
	} {
		if !strings.Contains(stderr, want) {
			t.Fatalf("stderr missing %q\n--- stderr ---\n%s", want, stderr)
		}
	}
}
