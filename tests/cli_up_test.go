package tests

import (
	"encoding/json"
	"fmt"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestCLIUpStdinSkipAndFullBootstrap(t *testing.T) {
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
			return `{"state":"READY","plan_sha256":"staged-alpha","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-alpha","stderr_sink":"file","pid":1234,"pgid":1234}` + "\n" + marker + "0\n", "", 0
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

	// 1) Full bootstrap via stdin pipe using v1 RunPlan + embedded supervisor
	stdout, stderr, code := runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n",
		"up", "--read-stdin", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "15s")
	if code != 0 {
		t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var out struct {
		Ready        bool   `json:"ready"`
		Listen       string `json:"listen"`
		Bootstrapped bool   `json:"bootstrapped"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("invalid JSON %q: %v", stdout, err)
	}
	if !out.Ready || out.Listen != addr || !out.Bootstrapped {
		t.Fatalf("unexpected up JSON: %+v", out)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
	firstPID := readPidfile(t, pidfile)

	// Proxy serves /health and /v1/chat/completions
	resp, err := http.Get("http://" + addr + "/health")
	if err != nil || resp.StatusCode != http.StatusOK {
		t.Fatalf("proxy /health failed: resp=%v err=%v", resp, err)
	}
	resp.Body.Close()

	// 2) Second kgrun up with --skip-bootstrap replaces old kgrun PID
	stdout, stderr, code = runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n",
		"up", "--read-stdin", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("second kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	out = struct {
		Ready        bool   `json:"ready"`
		Listen       string `json:"listen"`
		Bootstrapped bool   `json:"bootstrapped"`
	}{}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil || !out.Ready || out.Bootstrapped {
		t.Fatalf("unexpected second up JSON %q err=%v", stdout, err)
	}
	secondPID := readPidfile(t, pidfile)
	if secondPID == firstPID {
		t.Fatalf("expected new PID to replace old PID %d", firstPID)
	}
	// Old PID should be dead
	if isProcessAlive(firstPID) {
		t.Fatalf("expected old kgrun PID %d to be stopped", firstPID)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
}

func TestCLIUpReconfigureModelAndCtx(t *testing.T) {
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
			return `{"state":"READY","plan_sha256":"staged-rec","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-alpha","stderr_sink":"file","pid":2222,"pgid":2222}` + "\n" + marker + "0\n", "", 0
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

	stdout, stderr, code := runKgrun(t, bin, baseEnvWithoutURL(), rawURL+"\n",
		"up", "--read-stdin", "--configs-dir", cfgDir, "--model", "model-alpha", "--ctx", "65536", "--kv-type", "f16",
		"--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "15s")
	if code != 0 {
		t.Fatalf("kgrun up --model/--ctx/--kv-type failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	var out struct {
		Ready        bool   `json:"ready"`
		Listen       string `json:"listen"`
		Bootstrapped bool   `json:"bootstrapped"`
		PlanSHA256   string `json:"plan_sha256"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &out); err != nil {
		t.Fatalf("invalid JSON %q: %v", stdout, err)
	}
	if !out.Ready || out.Listen != addr || !out.Bootstrapped || out.PlanSHA256 == "" {
		t.Fatalf("unexpected up JSON: %+v", out)
	}
	smu.Lock()
	planJSON := string(stagedFiles["/tmp/kgrun/plan.json"])
	smu.Unlock()
	if !strings.Contains(planJSON, `"65536"`) && !strings.Contains(planJSON, `65536`) {
		t.Fatalf("expected ctx 65536 in staged plan.json, got %q", planJSON)
	}
	if strings.Contains(planJSON, testJWE) || strings.Contains(planJSON, rawURL) {
		t.Fatalf("secret leaked into staged plan.json")
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
}

func TestCLIUpRejectsBadReconfigureFlags(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	rawURL := "http://127.0.0.1:1/k/123/" + testJWE + "/proxy"
	env := append(baseEnvWithoutURL(), secreturl.EnvVar+"="+rawURL)
	cases := []struct {
		args    []string
		wantSub string
	}{
		{args: []string{"up", "--kv-type", "q8_0"}, wantSub: "invalid --kv-type: only f16 is supported"},
		{args: []string{"up", "--ctx", "100"}, wantSub: "invalid --ctx: must be 0 or >= 512"},
		{args: []string{"up", "--ctx", "256"}, wantSub: "invalid --ctx: must be 0 or >= 512"},
		{args: []string{"up", "--ctx", "-1"}, wantSub: "invalid --ctx: must be 0 or >= 512"},
		{args: []string{"up", "--model", "bad model"}, wantSub: "invalid --model: must contain only [A-Za-z0-9._-]"},
		{args: []string{"up", "--model", "../evil"}, wantSub: "invalid --model: must contain only [A-Za-z0-9._-]"},
		{args: []string{"up", "--skip-bootstrap", "--ctx", "65536"}, wantSub: "--skip-bootstrap cannot be combined with --model, --ctx, --kv-type, --force, or --reconfigure"},
		{args: []string{"up", "--skip-bootstrap", "--model", "qwen"}, wantSub: "--skip-bootstrap cannot be combined with --model, --ctx, --kv-type, --force, or --reconfigure"},
		{args: []string{"up", "--skip-bootstrap", "--reconfigure"}, wantSub: "--skip-bootstrap cannot be combined with --model, --ctx, --kv-type, --force, or --reconfigure"},
		{args: []string{"up", "--skip-bootstrap", "--force"}, wantSub: "--skip-bootstrap cannot be combined with --model, --ctx, --kv-type, --force, or --reconfigure"},
		{args: []string{"up", "--listen", "0.0.0.0:18080"}, wantSub: "listen address must be loopback IP:port"},
		{args: []string{"up", "extra-positional"}, wantSub: "unexpected positional arguments"},
		{args: []string{"up", "--unknown-flag"}, wantSub: "flag provided but not defined: -unknown-flag"},
	}
	for _, tc := range cases {
		stdout, stderr, code := runKgrun(t, bin, env, "", tc.args...)
		if code != 2 {
			t.Fatalf("args=%v: expected exit 2, got %d (stdout=%q stderr=%q)", tc.args, code, stdout, stderr)
		}
		if strings.Contains(stderr, "invalid flags or arguments") {
			t.Fatalf("args=%v: expected specific error, got generic stderr=%q", tc.args, stderr)
		}
		if !strings.Contains(stderr, tc.wantSub) {
			t.Fatalf("args=%v: expected stderr to contain %q, got %q", tc.args, tc.wantSub, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
	}
	for _, helpFlag := range []string{"-h", "--help"} {
		stdout, stderr, code := runKgrun(t, bin, env, "", "up", helpFlag)
		if code != 0 {
			t.Fatalf("up %s: expected exit 0, got %d (stdout=%q stderr=%q)", helpFlag, code, stdout, stderr)
		}
		if !strings.Contains(stdout, "Usage: kgrun up") || stderr != "" {
			t.Fatalf("up %s: expected usage on stdout and empty stderr, got stdout=%q stderr=%q", helpFlag, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
	}
}

func TestCLIUpClipboardClearedAndForeignPIDPreserved(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/v1/models") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"demo-model"}]}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	})
	tmp := t.TempDir()
	clipState := filepath.Join(tmp, "clip.txt")
	if err := os.WriteFile(clipState, []byte(rawURL), 0600); err != nil {
		t.Fatal(err)
	}
	mockBin := filepath.Join(tmp, "bin")
	if err := os.MkdirAll(mockBin, 0755); err != nil {
		t.Fatal(err)
	}
	xclipScript := "#!/bin/sh\nif [ \"$1\" = \"-o\" ]; then\n  cat \"" + clipState + "\"\nelse\n  cat > \"" + clipState + "\"\nfi\n"
	if err := os.WriteFile(filepath.Join(mockBin, "xclip"), []byte(xclipScript), 0755); err != nil {
		t.Fatal(err)
	}

	// Start a foreign non-kgrun process (sleep) and put its PID in pidfile.
	sleeper := exec.Command("sleep", "30")
	if err := sleeper.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = sleeper.Process.Kill(); _ = sleeper.Wait() }()

	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	if err := os.WriteFile(pidfile, []byte(strings.TrimSpace(string(mustJSON(sleeper.Process.Pid)))+"\n"), 0600); err != nil {
		t.Fatal(err)
	}
	addr := freeLoopbackAddr(t)
	killPidfileOnCleanup(t, pidfile)

	var env []string
	for _, kv := range baseEnvWithoutURL() {
		if strings.HasPrefix(kv, "PATH=") {
			env = append(env, "PATH="+mockBin+":"+strings.TrimPrefix(kv, "PATH="))
		} else if !strings.HasPrefix(kv, "WAYLAND_DISPLAY=") {
			env = append(env, kv)
		}
	}
	stdout, stderr, code := runKgrun(t, bin, env, "",
		"up", "--from-clipboard", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
	if code != 0 {
		t.Fatalf("kgrun up --from-clipboard failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
	}
	// Clipboard MUST be cleared immediately.
	afterClip, err := os.ReadFile(clipState)
	if err != nil {
		t.Fatal(err)
	}
	if len(strings.TrimSpace(string(afterClip))) != 0 {
		t.Fatalf("expected clipboard cleared, got non-empty (%d bytes)", len(afterClip))
	}
	// Foreign sleep process MUST still be alive.
	if err := sleeper.Process.Signal(syscall.Signal(0)); err != nil {
		t.Fatalf("foreign non-kgrun PID %d was killed: %v", sleeper.Process.Pid, err)
	}
	assertNoSecretLeak(t, rawURL, stdout, stderr)
	assertNoFileLeak(t, rawURL, pidfile, logfile)
}

func writeSystemdMock(t *testing.T, dir, script string) string {
	t.Helper()
	binDir := filepath.Join(dir, "mockbin")
	if err := os.MkdirAll(binDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(binDir, "systemd-run"), []byte(script), 0755); err != nil {
		t.Fatal(err)
	}
	return binDir
}

func envForMockSystemd(t *testing.T, mockBin string, extra ...string) []string {
	t.Helper()
	var env []string
	for _, kv := range baseEnvWithoutURL() {
		switch {
		case strings.HasPrefix(kv, "PATH="):
			env = append(env, "PATH="+mockBin+":"+strings.TrimPrefix(kv, "PATH="))
		case strings.HasPrefix(kv, "KGRUN_NO_SYSTEMD="),
			strings.HasPrefix(kv, "DBUS_SESSION_BUS_ADDRESS="),
			strings.HasPrefix(kv, "XDG_RUNTIME_DIR="):
		default:
			env = append(env, kv)
		}
	}
	return append(env, extra...)
}

func TestCLIUpSystemdScopeEscapeAndFallback(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	_, rawURL := newMockCLIServer(t, func(w http.ResponseWriter, r *http.Request) {
		if strings.HasSuffix(r.URL.Path, "/v1/models") {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"demo-model"}]}`))
			return
		}
		w.WriteHeader(http.StatusOK)
	})

	t.Run("systemd_run_scope_with_stdin_secret", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		argsFile := filepath.Join(tmp, "sd-args")
		envFile := filepath.Join(tmp, "sd-env")
		mockBin := writeSystemdMock(t, tmp, fmt.Sprintf(`#!/bin/sh
printf '%%s\n' "$@" > %q
env > %q
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do shift; done
[ "$1" = "--" ] || exit 97
shift
exec "$@"
`, argsFile, envFile))
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		env := envForMockSystemd(t, mockBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus")
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--read-stdin", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)

		argsRaw, err := os.ReadFile(argsFile)
		if err != nil {
			t.Fatalf("mock systemd-run was not invoked: %v", err)
		}
		assertNoSecretLeak(t, rawURL, string(argsRaw), "")
		args := strings.Split(strings.TrimRight(string(argsRaw), "\n"), "\n")
		if len(args) != 14 || args[0] != "--user" || args[1] != "--scope" ||
			!strings.HasPrefix(args[2], "--unit=kgrun-serve-") || args[3] != "--collect" || args[4] != "--" ||
			!strings.HasSuffix(args[5], "kgrun") || args[6] != "serve" || args[7] != "--read-stdin" || args[8] != "--listen" || args[9] != addr ||
			args[10] != "--ready-file" || !strings.HasPrefix(args[11], tmp) || args[12] != "--ready-nonce" || len(args[13]) == 0 {
			t.Fatalf("unexpected systemd-run argv: %q", args)
		}
		if strings.TrimPrefix(args[2], "--unit=kgrun-serve-") == "" {
			t.Fatalf("missing unit pid suffix in %q", args[2])
		}

		envRaw, err := os.ReadFile(envFile)
		if err != nil {
			t.Fatalf("read mock env: %v", err)
		}
		assertNoSecretLeak(t, rawURL, string(envRaw), "")
		if strings.Contains(string(envRaw), secreturl.EnvVar+"=") {
			t.Fatalf("kgrun serve environment must not contain %s", secreturl.EnvVar)
		}

		pid := readPidfile(t, pidfile)
		p, err := os.FindProcess(pid)
		if err != nil {
			t.Fatal(err)
		}
		if err := p.Signal(syscall.Signal(0)); err != nil {
			t.Fatalf("pidfile process %d is not alive: %v", pid, err)
		}
		cmdline, _ := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
		if !strings.Contains(string(cmdline), "serve") || !strings.Contains(string(cmdline), addr) {
			t.Fatalf("pidfile process %d is not kgrun serve: %q", pid, string(cmdline))
		}
		assertNoSecretLeak(t, rawURL, string(cmdline), "")
		_ = p.Signal(syscall.SIGTERM)
	})

	t.Run("no_systemd_env_falls_back_to_setsid", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		argsFile := filepath.Join(tmp, "sd-args")
		mockBin := writeSystemdMock(t, tmp, fmt.Sprintf("#!/bin/sh\nprintf '%%s\\n' \"$@\" > %q\nexit 0\n", argsFile))
		env := envForMockSystemd(t, mockBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus", "KGRUN_NO_SYSTEMD=1")
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--read-stdin", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		if _, err := os.Stat(argsFile); !os.IsNotExist(err) {
			t.Fatalf("systemd-run must not be called when KGRUN_NO_SYSTEMD=1")
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)
		pid := readPidfile(t, pidfile)
		if p, err := os.FindProcess(pid); err == nil {
			if err := p.Signal(syscall.Signal(0)); err != nil {
				t.Fatalf("fallback pid %d not alive: %v", pid, err)
			}
			_ = p.Signal(syscall.SIGTERM)
		}
	})

	t.Run("failing_systemd_run_falls_back_to_setsid", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		argsFile := filepath.Join(tmp, "sd-args")
		mockBin := writeSystemdMock(t, tmp, fmt.Sprintf("#!/bin/sh\nprintf '%%s\\n' \"$@\" > %q\nexit 1\n", argsFile))
		env := envForMockSystemd(t, mockBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus")
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--read-stdin", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up fallback failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		if _, err := os.Stat(argsFile); err != nil {
			t.Fatalf("expected failing systemd-run attempt before fallback: %v", err)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)
		pid := readPidfile(t, pidfile)
		if p, err := os.FindProcess(pid); err == nil {
			if err := p.Signal(syscall.Signal(0)); err != nil {
				t.Fatalf("fallback pid %d not alive: %v", pid, err)
			}
			_ = p.Signal(syscall.SIGTERM)
		}
	})

	t.Run("missing_systemd_run_falls_back_to_setsid", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		emptyBin := filepath.Join(tmp, "emptybin")
		if err := os.MkdirAll(emptyBin, 0755); err != nil {
			t.Fatal(err)
		}
		env := envForMockSystemd(t, emptyBin, "DBUS_SESSION_BUS_ADDRESS=unix:path=/tmp/kgrun-mock-bus")
		for i, kv := range env {
			if strings.HasPrefix(kv, "PATH=") {
				env[i] = "PATH=" + emptyBin
			}
		}
		pidfile := filepath.Join(tmp, "kgrun.pid")
		logfile := filepath.Join(tmp, "kgrun.log")
		addr := freeLoopbackAddr(t)
		killPidfileOnCleanup(t, pidfile)
		stdout, stderr, code := runKgrun(t, bin, env, rawURL+"\n",
			"up", "--read-stdin", "--skip-bootstrap", "--listen", addr, "--pidfile", pidfile, "--log", logfile)
		if code != 0 {
			t.Fatalf("kgrun up fallback failed exit=%d stdout=%q stderr=%q", code, stdout, stderr)
		}
		assertNoSecretLeak(t, rawURL, stdout, stderr)
		assertNoFileLeak(t, rawURL, pidfile, logfile)
		pid := readPidfile(t, pidfile)
		if p, err := os.FindProcess(pid); err == nil {
			if err := p.Signal(syscall.Signal(0)); err != nil {
				t.Fatalf("fallback pid %d not alive: %v", pid, err)
			}
			_ = p.Signal(syscall.SIGTERM)
		}
	})
}
