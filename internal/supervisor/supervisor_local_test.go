package supervisor_test

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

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

func TestSupervisorFailBootReapsChildren(t *testing.T) {
	t.Run("health_timeout", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		failCurl := "#!/usr/bin/env bash\nexit 22\n"
		if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(failCurl), 0o755); err != nil {
			t.Fatal(err)
		}
		childPidFile := filepath.Join(env.remoteDir, "state", "engine_child.pid")
		engineBody := []byte(fmt.Sprintf(
			"#!/usr/bin/env bash\ntrap '' TERM\necho 'ENGINE_TIMEOUT_DIAG: error loading layers' >&2\nsleep 30 &\necho $! > %q\nwhile true; do sleep 0.1; done\n",
			childPidFile,
		))
		stageLocalInputs(t, env, 0o666, engineBody, "")
		planPath := filepath.Join(env.remoteDir, "plan.env")
		planRaw, err := os.ReadFile(planPath)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(planPath, []byte(strings.ReplaceAll(string(planRaw), "HEALTH_TIMEOUT_S='10'", "HEALTH_TIMEOUT_S='1'")), 0o600); err != nil {
			t.Fatal(err)
		}

		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected supervisor to fail on health timeout\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "timed out waiting for engine health") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
		if bs.PID <= 0 || bs.DmonPID <= 0 {
			t.Fatalf("expected non-zero pid and dmon_pid recorded in boot.json, got %+v", bs)
		}
		if testPidRunning(bs.PID) {
			t.Fatalf("orphan engine pid %d still running after health timeout", bs.PID)
		}
		if testPidRunning(bs.DmonPID) {
			t.Fatalf("orphan dmon pid %d still running after health timeout", bs.DmonPID)
		}
		if rawChild, rerr := os.ReadFile(childPidFile); rerr == nil {
			if cpid, perr := strconv.Atoi(strings.TrimSpace(string(rawChild))); perr == nil && cpid > 0 {
				t.Cleanup(func() { _ = syscall.Kill(cpid, syscall.SIGKILL) })
				if testPidRunning(cpid) {
					t.Fatalf("orphan engine child pid %d still running after PGID teardown", cpid)
				}
			}
		}
		if _, err := os.Stat(filepath.Join(env.remoteDir, "state", "dmon.pid")); !os.IsNotExist(err) {
			t.Fatalf("dmon.pid was not removed on fail_boot: %v", err)
		}
		errRaw, err := os.ReadFile(filepath.Join(env.remoteDir, "state", "engine.stderr.log"))
		if err != nil {
			t.Fatalf("engine.stderr.log was not preserved: %v", err)
		}
		if !strings.Contains(string(errRaw), "ENGINE_TIMEOUT_DIAG") {
			t.Fatalf("engine.stderr.log missing diagnostics: %q", string(errRaw))
		}
		if !strings.Contains(bs.StderrTail, "ENGINE_TIMEOUT_DIAG") {
			t.Fatalf("boot.json stderr_tail missing diagnostics: %q", bs.StderrTail)
		}
		if len(bs.VRAMPostMiB) == 0 {
			t.Fatalf("expected vram_post_mib populated after teardown, got %+v", bs.VRAMPostMiB)
		}
	})

	t.Run("immediate_engine_exit", func(t *testing.T) {
		env := newLocalSupervisorEnv(t)
		engineBody := []byte("#!/usr/bin/env bash\necho 'ENGINE_EARLY_EXIT_DIAG: fatal init failure' >&2\nexit 1\n")
		stageLocalInputs(t, env, 0o666, engineBody, "")

		out, err := runLocalSupervisor(t, env)
		if err == nil {
			t.Fatalf("expected supervisor to fail on immediate engine exit\n%s", out)
		}
		bs := readLocalBootState(t, env.remoteDir)
		t.Cleanup(func() { killBootProcesses(bs) })
		if bs.State != "FAILED" || !strings.Contains(bs.Error, "engine exited before health became ready") {
			t.Fatalf("unexpected boot state: %+v\n%s", bs, out)
		}
		if bs.DmonPID <= 0 {
			t.Fatalf("expected non-zero dmon_pid recorded in boot.json, got %+v", bs)
		}
		if testPidRunning(bs.PID) {
			t.Fatalf("engine pid %d still running after immediate exit", bs.PID)
		}
		if testPidRunning(bs.DmonPID) {
			t.Fatalf("orphan dmon pid %d still running after immediate engine exit", bs.DmonPID)
		}
		if _, err := os.Stat(filepath.Join(env.remoteDir, "state", "dmon.pid")); !os.IsNotExist(err) {
			t.Fatalf("dmon.pid was not removed on fail_boot: %v", err)
		}
		errRaw, err := os.ReadFile(filepath.Join(env.remoteDir, "state", "engine.stderr.log"))
		if err != nil {
			t.Fatalf("engine.stderr.log was not preserved: %v", err)
		}
		if !strings.Contains(string(errRaw), "ENGINE_EARLY_EXIT_DIAG") {
			t.Fatalf("engine.stderr.log missing diagnostics: %q", string(errRaw))
		}
		if !strings.Contains(bs.StderrTail, "ENGINE_EARLY_EXIT_DIAG") {
			t.Fatalf("boot.json stderr_tail missing diagnostics: %q", bs.StderrTail)
		}
		if len(bs.VRAMPostMiB) == 0 {
			t.Fatalf("expected vram_post_mib populated after teardown, got %+v", bs.VRAMPostMiB)
		}
	})
}

func TestSupervisorSignalDuringHealthPollingCleansUp(t *testing.T) {
	for _, sig := range []struct {
		name string
		sig  syscall.Signal
	}{
		{name: "SIGTERM", sig: syscall.SIGTERM},
		{name: "SIGINT", sig: syscall.SIGINT},
	} {
		t.Run(sig.name, func(t *testing.T) {
			runSignalDuringHealthPollingCase(t, sig.name, sig.sig)
		})
	}
}
