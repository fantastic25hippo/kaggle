package tests

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
)

func runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, stdin string, args ...string) (stdout, stderr string, ec int) {
	cmd := exec.Command(bin, args...)
	env := make([]string, 0, len(os.Environ())+5)
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "KAGGLE_JUPYTER_URL=") ||
			strings.HasPrefix(kv, "KGRUN_URL_FILE=") ||
			strings.HasPrefix(kv, "XDG_RUNTIME_DIR=") ||
			strings.HasPrefix(kv, "DBUS_SESSION_BUS_ADDRESS=") ||
			strings.HasPrefix(kv, "KGRUN_NO_SYSTEMD=") ||
			strings.HasPrefix(kv, "XDG_STATE_HOME=") ||
			strings.HasPrefix(kv, "KGRUN_RUNS_DIR=") {
			continue
		}
		env = append(env, kv)
	}
	env = append(env, "KGRUN_NO_SYSTEMD=1")
	if urlFile != "" {
		env = append(env, "KGRUN_URL_FILE="+urlFile)
		env = append(env, "XDG_RUNTIME_DIR="+filepath.Dir(urlFile))
	}
	if stateHome != "" {
		env = append(env, "XDG_STATE_HOME="+stateHome)
	}
	if runsDir != "" {
		env = append(env, "KGRUN_RUNS_DIR="+runsDir)
	}
	cmd.Env = env
	if stdin != "" {
		cmd.Stdin = strings.NewReader(stdin)
	}
	var outBuf, errBuf bytes.Buffer
	cmd.Stdout = &outBuf
	cmd.Stderr = &errBuf
	err := cmd.Run()
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			ec = ee.ExitCode()
		} else {
			ec = -1
		}
	}
	return outBuf.String(), errBuf.String(), ec
}

func assertUpTimingsKeys(t *testing.T, label string, timings map[string]int64) {
	t.Helper()
	wantKeys := []string{
		"ensure_kernel_ms",
		"config_load_ms",
		"collect_gpu_ms",
		"plan_compile_ms",
		"check_existing_ms",
		"stop_existing_ms",
		"stage_files_ms",
		"supervisor_start_ms",
		"local_proxy_ms",
		"v1_models_ready_ms",
		"total_ms",
	}
	for _, k := range wantKeys {
		v, ok := timings[k]
		if !ok {
			t.Fatalf("%s: missing up_timings_ms key %q in %v", label, k, timings)
		}
		if v < 0 {
			t.Fatalf("%s: negative up_timings_ms[%q]=%d", label, k, v)
		}
	}
}

func TestKgrunUpInstrumentationAndRunLogPersistence(t *testing.T) {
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
	booted := false
	stderrCalls := 0
	b64Buf := map[string]string{}
	stagedFiles := map[string][]byte{}
	readyBootJSON := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42","model_size_bytes":21474836480,"timings_ms":{"probe":10,"stage":20,"launch_to_ready":10000,"total":10030}}`

	var srv *fakeJWSServer
	srv = newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if out, ec, _, handled := handleFakeStageScript(script, b64Buf, stagedFiles, &mu); handled {
			return out + marker + strconv.Itoa(ec) + "\n", "", 0
		}
		switch {
		case strings.Contains(script, "supervise start"):
			isForce := strings.Contains(script, "--force")
			mu.Lock()
			isBooted := booted
			if !isForce && isBooted && strings.Contains(string(stagedFiles["/tmp/kgrun/plan.json"]), alphaSHA) {
				mu.Unlock()
				return "__KGRUN_REUSED__\n" + readyBootJSON + "\n" + marker + "0\n", "", 0
			}
			booted = true
			mu.Unlock()
			return readyBootJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "supervise stop"):
			return `{"killed_engine":true,"killed_dmon":true,"pid_absent":false,"vram_used_mib":[0,0],"vram_ok":true}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			mu.Lock()
			isBooted := booted
			mu.Unlock()
			if !isBooted {
				return marker + "1\n", "", 0
			}
			return readyBootJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "engine.stderr.log"):
			mu.Lock()
			stderrCalls++
			mu.Unlock()
			return "flash_attn = on\ncuda graph enabled\nsplit_mode = layer\nleaked=" + srv.secretURL + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi --query-gpu=memory.used"):
			return "128\n128\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			return "0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" + marker + "0\n", "", 0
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

	type upResp struct {
		Ready         bool             `json:"ready"`
		Noop          bool             `json:"noop"`
		Bootstrapped  bool             `json:"bootstrapped"`
		V1ModelsReady bool             `json:"v1_models_ready"`
		UpTimingsMS   map[string]int64 `json:"up_timings_ms"`
		Boot          struct {
			ModelSizeBytes      int64          `json:"model_size_bytes"`
			EffectiveLoadGiBSec float64        `json:"effective_load_gib_s"`
			LogHints            map[string]any `json:"log_hints"`
		} `json:"boot"`
	}

	// Run 1: cold bootstrap with --save-stderr.
	out1, err1, ec1 := runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, "", "up", "--configs-dir", cfgDir, "--model", "model-alpha", "--save-stderr", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	if ec1 != 0 {
		t.Fatalf("up run 1 failed ec=%d out=%q err=%q", ec1, out1, err1)
	}
	assertNoLeak(t, "up run 1", out1+err1)
	if strings.Contains(out1+err1, srv.secretURL) {
		t.Fatalf("up run 1 leaked secretURL")
	}

	var r1 upResp
	if err := json.Unmarshal([]byte(strings.TrimSpace(out1)), &r1); err != nil {
		t.Fatalf("decode up run 1 json: %v (%s)", err, out1)
	}
	if !r1.Ready || !r1.Bootstrapped || !r1.V1ModelsReady {
		t.Fatalf("unexpected run 1 flags: %+v", r1)
	}
	assertUpTimingsKeys(t, "run 1", r1.UpTimingsMS)
	if r1.Boot.ModelSizeBytes != 21474836480 {
		t.Fatalf("boot.model_size_bytes=%d, want 21474836480", r1.Boot.ModelSizeBytes)
	}
	if r1.Boot.EffectiveLoadGiBSec != 2.0 {
		t.Fatalf("boot.effective_load_gib_s=%v, want 2.0", r1.Boot.EffectiveLoadGiBSec)
	}
	if got, ok := r1.Boot.LogHints["cuda_graphs"].(bool); !ok || !got {
		t.Fatalf("boot.log_hints.cuda_graphs=%v, want true", r1.Boot.LogHints["cuda_graphs"])
	}

	// Verify kgrun.log contains up_ready with up_timings_ms.
	klogBytes, err := os.ReadFile(logFile)
	if err != nil {
		t.Fatalf("read kgrun.log: %v", err)
	}
	klog := string(klogBytes)
	if !strings.Contains(klog, "up_ready") || !strings.Contains(klog, "up_timings_ms") {
		t.Fatalf("expected kgrun.log to contain up_ready and up_timings_ms, got:\n%s", klog)
	}

	// Verify KGRUN_RUNS_DIR has 1 run dir (0700) with scrubbed up.json (0600) and engine_startup.log (0600).
	entries1, err := os.ReadDir(runsDir)
	if err != nil {
		t.Fatalf("read runsDir after run 1: %v", err)
	}
	if len(entries1) != 1 || !entries1[0].IsDir() {
		t.Fatalf("expected 1 run dir after run 1, got %d", len(entries1))
	}
	runDir1 := filepath.Join(runsDir, entries1[0].Name())
	if fi, err := os.Lstat(runDir1); err != nil {
		t.Fatalf("lstat runDir1: %v", err)
	} else {
		if fi.Mode()&os.ModeSymlink != 0 {
			t.Fatalf("runDir1 must not be a symlink: mode=%v", fi.Mode())
		}
		if fi.Mode().Perm() != 0o700 {
			t.Fatalf("runDir1 mode=%o, want 0700", fi.Mode().Perm())
		}
	}
	for _, name := range []string{"up.json", "engine_startup.log"} {
		p := filepath.Join(runDir1, name)
		fi, err := os.Lstat(p)
		if err != nil {
			t.Fatalf("lstat %s: %v", p, err)
		}
		if fi.Mode()&os.ModeSymlink != 0 {
			t.Fatalf("%s must not be a symlink: mode=%v", name, fi.Mode())
		}
		if fi.Mode().Perm() != 0o600 {
			t.Fatalf("%s mode=%o, want 0600", name, fi.Mode().Perm())
		}
		data, err := os.ReadFile(p)
		if err != nil {
			t.Fatalf("read %s: %v", p, err)
		}
		text := string(data)
		if strings.Contains(text, srv.secretURL) || strings.Contains(text, sentinelJWE) {
			t.Fatalf("%s leaked secret URL or JWE", name)
		}
		if name == "engine_startup.log" && !strings.Contains(text, "cuda graph enabled") {
			t.Fatalf("engine_startup.log missing 'cuda graph enabled': %q", text)
		}
	}

	// Run 2: idempotent noop with --save-stderr.
	out2, err2, ec2 := runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, "", "up", "--configs-dir", cfgDir, "--model", "model-alpha", "--save-stderr", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	if ec2 != 0 {
		t.Fatalf("up run 2 failed ec=%d out=%q err=%q", ec2, out2, err2)
	}
	assertNoLeak(t, "up run 2", out2+err2)
	if strings.Contains(out2+err2, srv.secretURL) {
		t.Fatalf("up run 2 leaked secretURL")
	}

	var r2 upResp
	if err := json.Unmarshal([]byte(strings.TrimSpace(out2)), &r2); err != nil {
		t.Fatalf("decode up run 2 json: %v (%s)", err, out2)
	}
	if !r2.Noop || r2.Bootstrapped {
		t.Fatalf("expected run 2 noop=true bootstrapped=false, got %+v", r2)
	}
	assertUpTimingsKeys(t, "run 2", r2.UpTimingsMS)
	if got, ok := r2.Boot.LogHints["cuda_graphs"].(bool); !ok || !got {
		t.Fatalf("run 2 boot.log_hints.cuda_graphs=%v, want true", r2.Boot.LogHints["cuda_graphs"])
	}

	entries2, err := os.ReadDir(runsDir)
	if err != nil {
		t.Fatalf("read runsDir after run 2: %v", err)
	}
	if len(entries2) != 2 {
		t.Fatalf("expected 2 run dirs after run 2, got %d", len(entries2))
	}

	// Run 3: clean READY run WITHOUT --save-stderr makes 0 engine.stderr.log JWS calls.
	mu.Lock()
	stderrCalls = 0
	mu.Unlock()
	out3, err3, ec3 := runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, "", "up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	if ec3 != 0 {
		t.Fatalf("up run 3 failed ec=%d out=%q err=%q", ec3, out3, err3)
	}
	var r3 upResp
	if err := json.Unmarshal([]byte(strings.TrimSpace(out3)), &r3); err != nil {
		t.Fatalf("decode up run 3 json: %v (%s)", err, out3)
	}
	if !r3.Ready || !r3.Noop || r3.Bootstrapped {
		t.Fatalf("expected run 3 ready noop, got %+v", r3)
	}
	mu.Lock()
	gotStderrCalls := stderrCalls
	mu.Unlock()
	if gotStderrCalls != 0 {
		t.Fatalf("expected 0 engine.stderr.log calls without --save-stderr, got %d", gotStderrCalls)
	}
}

// Required Executable Test #1: CollectGPU gating by --collect-gpu and non-empty p2p_overrides.
func TestKgrunUpCollectGPUGating(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)

	cases := []struct {
		name               string
		nonEmptyP2P        bool
		collectGPUFlag     bool
		wantCollectGPUCall bool
		wantSingleExecCall bool
	}{
		{
			name:               "default_empty_p2p_skips_collect_gpu",
			nonEmptyP2P:        false,
			collectGPUFlag:     false,
			wantCollectGPUCall: false,
			wantSingleExecCall: true,
		},
		{
			name:               "explicit_collect_gpu_flag_calls_probe",
			nonEmptyP2P:        false,
			collectGPUFlag:     true,
			wantCollectGPUCall: true,
			wantSingleExecCall: false,
		},
		{
			name:               "non_empty_p2p_overrides_calls_probe",
			nonEmptyP2P:        true,
			collectGPUFlag:     false,
			wantCollectGPUCall: true,
			wantSingleExecCall: false,
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfgDir, alphaSHA := writePR3TestConfigs(t)
			if tc.nonEmptyP2P {
				engPath := filepath.Join(cfgDir, "engines", "eng-test.json")
				raw, err := os.ReadFile(engPath)
				if err != nil {
					t.Fatalf("read eng-test.json: %v", err)
				}
				updated := strings.Replace(
					string(raw),
					`"p2p_overrides": {"true": {}, "false": {}}`,
					`"p2p_overrides": {"true": {"extra_args": ["--p2p-on"]}, "false": {}}`,
					1,
				)
				if updated == string(raw) {
					t.Fatalf("failed to patch p2p_overrides in %s", engPath)
				}
				if err := os.WriteFile(engPath, []byte(updated), 0o644); err != nil {
					t.Fatalf("write eng-test.json: %v", err)
				}
			}

			rtDir := t.TempDir()
			stateHome := t.TempDir()
			runsDir := filepath.Join(t.TempDir(), "runs")
			urlFile := filepath.Join(rtDir, "kgrun.url")
			pidFile := filepath.Join(rtDir, "kgrun.pid")
			logFile := filepath.Join(rtDir, "kgrun.log")
			listen := freeLoopbackAddr(t)

			var mu sync.Mutex
			execShellCalls := 0
			gpuCalls := 0
			stderrCalls := 0
			readyBootJSON := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`

			srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
				script, marker := decodeExecShellScript(code)
				mu.Lock()
				if marker != "" {
					execShellCalls++
				}
				if strings.Contains(script, "nvidia-smi") || strings.Contains(code, "cudaDeviceCanAccessPeer") {
					gpuCalls++
				}
				if strings.Contains(script, "engine.stderr.log") {
					stderrCalls++
				}
				mu.Unlock()

				switch {
				case strings.Contains(script, "supervise start"):
					return readyBootJSON + "\n" + marker + "0\n", "", 0
				case strings.Contains(script, "nvidia-smi"):
					return "0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" + marker + "0\n", "", 0
				case strings.Contains(code, "cudaDeviceCanAccessPeer"):
					return `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864,"cuda_pinned_max_mib":128}` + "\n", "", 0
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

			args := []string{"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile}
			if tc.collectGPUFlag {
				args = append(args, "--collect-gpu")
			}
			out, errOut, ec := runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, "", args...)
			if ec != 0 {
				t.Fatalf("up failed ec=%d out=%q err=%q", ec, out, errOut)
			}

			mu.Lock()
			gotExec, gotGPU, gotStderr := execShellCalls, gpuCalls, stderrCalls
			mu.Unlock()

			if tc.wantCollectGPUCall && gotGPU < 1 {
				t.Fatalf("expected CollectGPU to be called (>=1), got %d (execShell=%d)", gotGPU, gotExec)
			}
			if !tc.wantCollectGPUCall && gotGPU != 0 {
				t.Fatalf("expected 0 CollectGPU calls, got %d", gotGPU)
			}
			if tc.wantSingleExecCall && gotExec != 1 {
				t.Fatalf("expected 1 total JWS ExecShell call (StageAndStart single-shot), got %d", gotExec)
			}
			if gotStderr != 0 {
				t.Fatalf("expected 0 engine.stderr.log calls without --save-stderr, got %d", gotStderr)
			}
		})
	}
}
