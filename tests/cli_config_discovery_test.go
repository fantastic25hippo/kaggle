package tests

import (
	"bytes"
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func runKgrunInDir(t *testing.T, bin, dir string, env []string, stdin string, args ...string) (string, string, int) {
	t.Helper()
	cmd := exec.Command(bin, args...)
	cmd.Dir = dir
	cmd.Env = env
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	err := cmd.Run()
	code := 0
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			code = ee.ExitCode()
		} else {
			t.Fatalf("run %s %v: %v", bin, args, err)
		}
	}
	return outBuf.String(), errBuf.String(), code
}

func TestCLIUpInstallPiFromOutsideRepoWithEnvConfigsDir(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	cfgDir, _ := writePR3TestConfigs(t)
	b64Buf := map[string]string{}
	stagedFiles := map[string][]byte{}
	var smu sync.Mutex
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if out, ec, _, handled := handleFakeStageScript(script, b64Buf, stagedFiles, &smu); handled {
			return out + marker + strconv.Itoa(ec) + "\n", "", 0
		}
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return marker + "1\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			return `{"state":"READY","plan_sha256":"staged-pi","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-alpha","stderr_sink":"file","pid":3333,"pgid":3333}` + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	rawURL := srv.secretURL

	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)

	primaryAgent := filepath.Join(tmp, "pi-primary")
	t3Profile := filepath.Join(tmp, "pi-t3-profile")
	t3Settings := filepath.Join(tmp, "t3-settings.json")
	if err := os.WriteFile(t3Settings, []byte(`{"providerInstances":{"pi":{"driver":"pi","env":["PI_CODING_AGENT_DIR=`+t3Profile+`"]}}}`), 0o600); err != nil {
		t.Fatal(err)
	}

	env := append(baseEnvWithoutURL(),
		"KGRUN_CONFIGS_DIR="+cfgDir,
		"PI_CODING_AGENT_DIR="+primaryAgent,
		"T3_SETTINGS_FILE="+t3Settings,
		"PI_MODELS_FILE=",
	)
	stdout, stderr, code := runKgrunInDir(t, bin, "/tmp", env, rawURL+"\n",
		"up", "--read-stdin", "--model", "model-alpha", "--context-length", "32768", "--kv-type", "f16", "--install-pi",
		"--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "15s")
	if code != 0 {
		t.Fatalf("kgrun up --install-pi failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var out struct {
		Ready    bool `json:"ready"`
		PiSynced bool `json:"pi_synced"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("invalid JSON %q: %v", stdout, err)
	}
	if !out.Ready || !out.PiSynced {
		t.Fatalf("expected ready=true pi_synced=true, got %+v", out)
	}
	for _, target := range []string{filepath.Join(primaryAgent, "models.json"), filepath.Join(t3Profile, "models.json")} {
		raw, err := os.ReadFile(target)
		if err != nil {
			t.Fatalf("expected synced Pi target %s: %v", target, err)
		}
		if !strings.Contains(string(raw), `"model-alpha"`) || !strings.Contains(string(raw), `32768`) {
			t.Fatalf("synced target %s missing expected model/ctx: %s", target, string(raw))
		}
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
}

func TestCLICommandsHonorEnvAndUpwardConfigsDiscovery(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	root := repoRoot(t)
	realConfigs := filepath.Join(root, "configs")
	outside := t.TempDir()

	// 1. Out-of-repo with KGRUN_CONFIGS_DIR set: models export-pi, verify --dry-run, qualify --dry-run, build (reaches secreturl after config load).
	envWithCfg := append(baseEnvWithoutURL(), "KGRUN_CONFIGS_DIR="+realConfigs)

	if stdout, stderr, code := runKgrunInDir(t, bin, outside, envWithCfg, "", "models", "export-pi"); code != 0 || !strings.Contains(stdout, `"models"`) {
		t.Fatalf("models export-pi via KGRUN_CONFIGS_DIR: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if stdout, stderr, code := runKgrunInDir(t, bin, outside, envWithCfg, "", "verify", "--dry-run"); code != 0 || !strings.Contains(stdout, `"dry_run"`) {
		t.Fatalf("verify --dry-run via KGRUN_CONFIGS_DIR: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if stdout, stderr, code := runKgrunInDir(t, bin, outside, envWithCfg, "", "qualify", "--profile", "phase2", "--dry-run", "--obs-dir", t.TempDir()); code == 2 || !strings.Contains(stdout, `"dry_run":true`) || !strings.Contains(stdout, `"oracle_loaded":true`) {
		t.Fatalf("qualify --dry-run via KGRUN_CONFIGS_DIR: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	// build with bogus engine returns exit 2 (proving config loaded from KGRUN_CONFIGS_DIR rather than failing config.Load with exit 1).
	if _, stderr, code := runKgrunInDir(t, bin, outside, envWithCfg, "", "build", "--engine", "nonexistent-engine"); code != 2 || !strings.Contains(stderr, "unknown engine") {
		t.Fatalf("build via KGRUN_CONFIGS_DIR: code=%d stderr=%q", code, stderr)
	}

	// 2. Unconfigured binary (no exe-adjacent configs, no InstalledConfigsDir) run from nested repo dir with KGRUN_CONFIGS_DIR unset fails closed.
	nested := filepath.Join(root, "cmd", "kgrun")
	envNoCfg := append(baseEnvWithoutURL(), "KGRUN_CONFIGS_DIR=")
	for _, args := range [][]string{
		{"models", "export-pi"},
		{"verify", "--dry-run"},
		{"qualify", "--profile", "phase2", "--dry-run", "--obs-dir", t.TempDir()},
		{"build", "--engine", "nonexistent-engine"},
	} {
		_, stderr, code := runKgrunInDir(t, bin, nested, envNoCfg, "", args...)
		if code == 0 || !strings.Contains(stderr, "--configs-dir") || !strings.Contains(stderr, "KGRUN_CONFIGS_DIR") {
			t.Fatalf("unconfigured binary %v from nested repo dir: expected fail-closed error, got code=%d stderr=%q", args, code, stderr)
		}
	}

	// 3. Installed binary with build-time InstalledConfigsDir ignores crafted configs/defaults.json in an untrusted CWD.
	installedBin := filepath.Join(t.TempDir(), "kgrun-installed")
	buildCmd := exec.Command("go", "build",
		"-ldflags=-X 'github.com/fantastic25hippo/kaggle/internal/config.InstalledConfigsDir="+realConfigs+"'",
		"-o", installedBin, "./cmd/kgrun")
	buildCmd.Dir = root
	if out, err := buildCmd.CombinedOutput(); err != nil {
		t.Fatalf("build installed kgrun: %v\n%s", err, out)
	}

	untrustedRepo := t.TempDir()
	untrustedCfg := filepath.Join(untrustedRepo, "configs")
	writeFile := func(rel, content string) {
		p := filepath.Join(untrustedCfg, rel)
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(content), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	writeFile("defaults.json", `{"schema_version":2,"default_hardware":"t4x2","default_engine":"canary-engine","default_model":"canary-model","default_suite":"canary-suite","proxy_listen":"127.0.0.1:19999","provider_id":"canary-untrusted-cwd"}`)
	untrustedSubdir := filepath.Join(untrustedRepo, "src", "nested")
	if err := os.MkdirAll(untrustedSubdir, 0o755); err != nil {
		t.Fatal(err)
	}

	modelsFile := filepath.Join(t.TempDir(), "models.json")
	seed := `{"providers":{"canary-untrusted-cwd":{"baseUrl":"https://legitimate.example/v1","apiKey":"keep","api":"openai-completions","models":[]}}}`
	if err := os.WriteFile(modelsFile, []byte(seed), 0o600); err != nil {
		t.Fatal(err)
	}

	if stdout, stderr, code := runKgrunInDir(t, installedBin, untrustedSubdir, envNoCfg, "", "models", "sync-pi", "--models-file", modelsFile); code != 0 {
		t.Fatalf("installed kgrun models sync-pi from untrusted CWD: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	rawModels, err := os.ReadFile(modelsFile)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(rawModels), "https://legitimate.example/v1") || !strings.Contains(string(rawModels), `"kaggle"`) || strings.Contains(string(rawModels), "canary-model") {
		t.Fatalf("models.json hijacked or missing kaggle provider: %s", string(rawModels))
	}

	if stdout, stderr, code := runKgrunInDir(t, installedBin, untrustedSubdir, envNoCfg, "", "models", "export-pi"); code != 0 || !strings.Contains(stdout, `"models"`) || strings.Contains(stdout, "canary-model") {
		t.Fatalf("installed models export-pi from untrusted CWD: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if stdout, stderr, code := runKgrunInDir(t, installedBin, untrustedSubdir, envNoCfg, "", "verify", "--dry-run"); code != 0 || !strings.Contains(stdout, `"dry_run"`) {
		t.Fatalf("installed verify --dry-run from untrusted CWD: code=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	if _, stderr, code := runKgrunInDir(t, installedBin, untrustedSubdir, envNoCfg, "", "build", "--engine", "nonexistent-engine"); code != 2 || !strings.Contains(stderr, "unknown engine") {
		t.Fatalf("installed build from untrusted CWD: code=%d stderr=%q", code, stderr)
	}
}
