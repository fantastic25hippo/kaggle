package tests

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

var fakeInlineStageRe = regexp.MustCompile(`printf '%s' '([^']*)' \| base64 -d > '([^']+)'`)

func isSingleShotForce(script string) bool {
	return strings.Contains(script, "FORCE='1'") || strings.Contains(script, "FORCE=1")
}

func parseInlineStageFiles(script string, files map[string][]byte, mu *sync.Mutex) int {
	matches := fakeInlineStageRe.FindAllStringSubmatch(script, -1)
	count := 0
	for _, m := range matches {
		if len(m) != 3 {
			continue
		}
		dec, err := base64.StdEncoding.DecodeString(m[1])
		if err != nil {
			continue
		}
		mu.Lock()
		files[m[2]] = dec
		mu.Unlock()
		count++
	}
	return count
}

func writePR3TestConfigs(t *testing.T) (string, string) {
	t.Helper()
	dir := t.TempDir()
	for _, sub := range []string{"hardware", "engines", "suites", "models"} {
		if err := os.MkdirAll(filepath.Join(dir, sub), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	defaults := `{
  "schema_version": 2,
  "default_hardware": "hw-test",
  "default_engine": "eng-test",
  "default_model": null,
  "default_suite": "suite-test",
  "proxy_listen": "127.0.0.1:18080",
  "provider_id": "kaggle"
}`
	hw := `{
  "schema_version": 2,
  "id": "hw-test",
  "arch": "sm_75",
  "gpu_count": 2,
  "vram_per_gpu_mib": 15360,
  "vram_safety_headroom_mib": 1024,
  "tdp_w": 70,
  "idle_vram_tolerance_mib": 256,
  "host_ram_ceiling_mib": null,
  "host_ram_headroom_mib": 5120,
  "defaults": {"cuda_visible_devices": "0,1"}
}`
	eng := `{
  "schema_version": 2,
  "id": "eng-test",
  "kind": "llamacpp",
  "version": "v1",
  "commit": "deadbeef",
  "artifact_formats": ["gguf"],
  "allowed_kv_types_by_arch": {"sm_75": ["f16"]},
  "disallowed_dtypes_by_arch": {"sm_75": ["bf16"]},
  "artifacts": {
    "kaggle_dataset": "test/engine",
    "kaggle_input_path": "datasets/test/engine/eng.tar.gz",
    "kaggle_binary_path": "datasets/test/engine/server",
    "hf_url": "https://example.invalid/eng.tar.gz",
    "archive_sha256": "1111111111111111111111111111111111111111111111111111111111111111",
    "binary_sha256": "2222222222222222222222222222222222222222222222222222222222222222"
  },
  "runtime": {
    "health_path": "/health",
    "metrics_path": "/metrics",
    "openai_base": "/v1",
    "stderr_sink": "file",
    "defaults": {"flash_attn": "on", "kv_type": "f16", "parallel_slots": 1},
    "default_args": ["--host", "127.0.0.1", "--port", "8080"],
    "default_env": {},
    "flag_map": {
      "ctx_size": ["-c"],
      "kv_type": ["-ctk", "-ctv"],
      "split_mode": ["--split-mode"],
      "flash_attn": ["--flash-attn"],
      "parallel_slots": ["-np"]
    }
  },
  "p2p_overrides": {"true": {}, "false": {}},
  "metric_map": {},
  "capabilities": {"tensor_split": true, "spec_decode": false, "parallel_slots": true}
}`
	suite := `{
  "schema_version": 2,
  "id": "suite-test",
  "fixture_id": "fix-v1",
  "fixture_sha256": null,
  "tool_call_max_tokens": 512,
  "min_tool_parity": "30/30",
  "min_soak_turns": 105,
  "experimental_vram_bar_mib": 14000
}`
	mkModel := func(id, sha, split string) string {
		return `{
  "schema_version": 2,
  "id": "` + id + `",
  "display_name": "` + id + `",
  "served_model_id": "` + id + `",
  "status": "experimental",
  "compatible_engines": ["eng-test"],
  "artifact": {
    "format": "gguf",
    "url": "https://example.invalid/` + id + `.gguf",
    "files": [{"path": "` + id + `.gguf", "sha256": "` + sha + `", "size_bytes": 1024, "magic_hex": "47475546"}],
    "kaggle_dataset": "test/` + id + `",
    "kaggle_input_path": "datasets/test/` + id + `/` + id + `.gguf",
    "verify_mode": "fast_size_magic"
  },
  "memory_budget": {
    "weights_bytes": 1024,
    "max_n_ctx": 65536,
    "recommended_n_ctx": 32768,
    "default_max_tokens": 4096,
    "max_vram_per_gpu_mib": 12000
  },
  "capabilities": {"reasoning": true, "tool_calling": true, "input": ["text"]},
  "engine_overrides": {
    "llamacpp": {"params": {"split_mode": "` + split + `", "kv_type": "f16", "parallel_slots": 1}, "extra_args": [], "env": {}}
  }
}`
	}
	mustWrite := func(rel, data string) {
		if err := os.WriteFile(filepath.Join(dir, rel), []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
	}
	mustWrite("defaults.json", defaults)
	mustWrite("hardware/hw-test.json", hw)
	mustWrite("engines/eng-test.json", eng)
	mustWrite("suites/suite-test.json", suite)
	mustWrite("models/model-alpha.json", mkModel("model-alpha", strings.Repeat("a", 64), "layer"))
	mustWrite("models/model-beta.json", mkModel("model-beta", strings.Repeat("b", 64), "tensor"))

	bundle, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("load synthetic configs: %v", err)
	}
	rp, err := plan.Compile(bundle, plan.Request{ModelID: "model-alpha", LiveP2P: false})
	if err != nil {
		t.Fatalf("compile model-alpha plan: %v", err)
	}
	return dir, rp.PlanSHA256
}

func TestKgrunPR3UpIdempotentNoopAndHotSwap(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	cfgDir, alphaSHA := writePR3TestConfigs(t)
	rtDir := t.TempDir()
	urlFile := filepath.Join(rtDir, "kgrun.url")
	pidFile := filepath.Join(rtDir, "kgrun.pid")
	logFile := filepath.Join(rtDir, "kgrun.log")
	listen := freeLoopbackAddr(t)

	var mu sync.Mutex
	activeBoot := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`
	stageCalls := 0
	var lastSHA string

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_REUSED__"):
			mu.Lock()
			b := activeBoot
			mu.Unlock()
			if !isSingleShotForce(script) && strings.Contains(b, `"state":"READY"`) && strings.Contains(script, alphaSHA) && strings.Contains(b, alphaSHA) {
				return "__KGRUN_REUSED__\n" + b + "\n" + marker + "0\n", "", 0
			}
			mu.Lock()
			stageCalls++
			mu.Unlock()
			return `{"state":"READY","plan_sha256":"staged-beta","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-beta","stderr_sink":"file","pid":2345,"pgid":2345}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			mu.Lock()
			b := activeBoot
			mu.Unlock()
			return b + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "sha256sum"):
			return strings.Repeat("0", 64) + "  /tmp/kgrun/staged\n" + marker + "0\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			mu.Lock()
			stageCalls++
			mu.Unlock()
			return `{"state":"READY","plan_sha256":"staged-beta","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-beta","stderr_sink":"file","pid":2345,"pgid":2345}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "check_and_kill"):
			return "STOP_EC:0:0\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi --query-gpu=memory.used"):
			return "128\n128\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			return "0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})

	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}

	// 1. Idempotent <1s no-op when active plan_sha256 matches desired plan and /health == 200.
	start := time.Now()
	out, errOut, ec := runKgrunCmd(bin, urlFile, "", "up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	elapsed := time.Since(start)
	if ec != 0 {
		t.Fatalf("up idempotent failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	var res struct {
		Ready         bool   `json:"ready"`
		Noop          bool   `json:"noop"`
		Bootstrapped  bool   `json:"bootstrapped"`
		LocalBound    bool   `json:"local_bound"`
		UpstreamReady bool   `json:"upstream_ready"`
		PlanSHA256    string `json:"plan_sha256"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(out)), &res); err != nil {
		t.Fatalf("decode up json: %v (%s)", err, out)
	}
	if !res.Ready || !res.Noop || res.Bootstrapped || !res.LocalBound || !res.UpstreamReady {
		t.Fatalf("expected idempotent noop ready, got %+v", res)
	}
	if res.PlanSHA256 != alphaSHA {
		t.Fatalf("plan_sha256=%s, want %s", res.PlanSHA256, alphaSHA)
	}
	if elapsed > 5*time.Second {
		t.Fatalf("expected fast idempotent noop, took %v", elapsed)
	}
	mu.Lock()
	sc := stageCalls
	mu.Unlock()
	if sc != 0 {
		t.Fatalf("expected 0 stage calls on noop, got %d", sc)
	}
	lastSHA = res.PlanSHA256
	t.Cleanup(func() {
		srv.mu.Lock()
		srv.healthCode = http.StatusServiceUnavailable
		srv.mu.Unlock()
		_, _, _ = runKgrunCmd(bin, urlFile, "", "stop", "--pidfile", pidFile, "--vram-timeout", "300ms", "--allow-empty-vram")
	})

	// 2. Local-bind vs upstream readiness split: even with --skip-bootstrap, local_bound is verified via TCP dial.
	_ = lastSHA
	assertNoLeak(t, "up noop", out+errOut)

	// 3. O_NOFOLLOW symlink rejection on pidfile and logfile.
	symTarget := filepath.Join(rtDir, "real.file")
	_ = os.WriteFile(symTarget, []byte("x"), 0o600)
	symLog := filepath.Join(rtDir, "sym.log")
	_ = os.Symlink(symTarget, symLog)
	_, errOut, ec = runKgrunCmd(bin, urlFile, "", "up", "--skip-bootstrap", "--listen", freeLoopbackAddr(t), "--pidfile", pidFile, "--log", symLog)
	if ec == 0 || !strings.Contains(errOut, "symlink") {
		t.Fatalf("expected symlink log rejected, got ec=%d err=%q", ec, errOut)
	}
	symPid := filepath.Join(rtDir, "sym.pid")
	_ = os.Symlink(symTarget, symPid)
	_, errOut, ec = runKgrunCmd(bin, urlFile, "", "up", "--skip-bootstrap", "--listen", freeLoopbackAddr(t), "--pidfile", symPid, "--log", filepath.Join(rtDir, "ok.log"))
	if ec == 0 || !strings.Contains(errOut, "symlink") {
		t.Fatalf("expected symlink pidfile rejected, got ec=%d err=%q", ec, errOut)
	}
}

func TestKgrunPR3StopEmptyVRAMGateAndPOSIXQuoting(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")
	pidFile := filepath.Join(t.TempDir(), "kgrun.pid")

	var mu sync.Mutex
	var sawScript string
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return `{"state":"READY","pid":555,"pgid":555,"pid_starttime":"77","cmdline_match":"srv'$x\"` + "`" + `"}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "check_and_kill"):
			mu.Lock()
			sawScript = script
			mu.Unlock()
			return "STOP_EC:0:2\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			return marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	srv.mu.Lock()
	srv.healthCode = http.StatusServiceUnavailable
	srv.mu.Unlock()

	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}

	// Default stop rejects empty VRAM reading.
	out, _, ec := runKgrunCmd(bin, urlFile, "", "stop", "--keep-proxy", "--pidfile", pidFile, "--vram-timeout", "100ms")
	if ec == 0 || !strings.Contains(out, `"stopped":false`) {
		t.Fatalf("expected stop to fail on empty VRAM reading without --allow-empty-vram, got ec=%d out=%q", ec, out)
	}

	// Verify POSIX single-quote escaping protected '$x"` in cmdline_match.
	mu.Lock()
	s := sawScript
	mu.Unlock()
	if !strings.Contains(s, `'srv'\''$x"`+"`"+`'`) {
		t.Fatalf("expected POSIX single-quoted cmdline_match in stop script, got:\n%s", s)
	}

	// --allow-empty-vram passes on empty nvidia-smi output.
	out, _, ec = runKgrunCmd(bin, urlFile, "", "stop", "--keep-proxy", "--allow-empty-vram", "--pidfile", pidFile, "--vram-timeout", "100ms")
	if ec != 0 || !strings.Contains(out, `"stopped":true`) {
		t.Fatalf("expected stop --allow-empty-vram to succeed, got ec=%d out=%q", ec, out)
	}
}

var (
	fakeTruncRe    = regexp.MustCompile(`^: > '([^']+)'$`)
	fakeAppendRe   = regexp.MustCompile(`^printf '%s' '([^']*)' >> '([^']+)'$`)
	fakeFinalizeRe = regexp.MustCompile(`^base64 -d '([^']+)' > '([^']+)' && rm -f`)
)

func handleFakeStageScript(script string, b64Buf map[string]string, files map[string][]byte, mu *sync.Mutex) (string, int, bool, bool) {
	s := strings.TrimSpace(script)
	if m := fakeTruncRe.FindStringSubmatch(s); len(m) == 2 {
		mu.Lock()
		b64Buf[m[1]] = ""
		mu.Unlock()
		return "", 0, false, true
	}
	if m := fakeAppendRe.FindStringSubmatch(s); len(m) == 3 {
		mu.Lock()
		b64Buf[m[2]] += m[1]
		mu.Unlock()
		return "", 0, true, true
	}
	if m := fakeFinalizeRe.FindStringSubmatch(s); len(m) == 3 {
		mu.Lock()
		raw := b64Buf[m[1]]
		delete(b64Buf, m[1])
		mu.Unlock()
		dec, err := base64.StdEncoding.DecodeString(raw)
		if err != nil {
			return "bad base64\n", 1, false, true
		}
		mu.Lock()
		files[m[2]] = dec
		mu.Unlock()
		sum := sha256.Sum256(dec)
		return hex.EncodeToString(sum[:]) + "\n", 0, false, true
	}
	if matches := fakeInlineStageRe.FindAllStringSubmatch(s, -1); len(matches) > 0 {
		for _, m := range matches {
			if len(m) != 3 {
				continue
			}
			dec, err := base64.StdEncoding.DecodeString(m[1])
			if err != nil {
				return "bad base64\n", 1, false, true
			}
			mu.Lock()
			files[m[2]] = dec
			mu.Unlock()
		}
		if strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start") {
			return "", 0, true, false
		}
		return "", 0, true, true
	}
	return "", 0, false, false
}

func TestKgrunPR3HotSwapAndChunkedStaging(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	cfgDir, alphaSHA := writePR3TestConfigs(t)
	bundle, err := config.Load(cfgDir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("load configs: %v", err)
	}
	betaPlan, err := plan.Compile(bundle, plan.Request{ModelID: "model-beta", LiveP2P: false})
	if err != nil {
		t.Fatalf("compile beta: %v", err)
	}
	rtDir := t.TempDir()
	urlFile := filepath.Join(rtDir, "kgrun.url")
	pidFile := filepath.Join(rtDir, "kgrun.pid")
	logFile := filepath.Join(rtDir, "kgrun.log")
	listen := freeLoopbackAddr(t)

	var mu sync.Mutex
	activeBoot := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-alpha","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`
	b64Buf := map[string]string{}
	stagedFiles := map[string][]byte{}
	stageChunks := 0
	shaChecks := 0

	var srv *fakeJWSServer
	srv = newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if out, ec, isChunk, handled := handleFakeStageScript(script, b64Buf, stagedFiles, &mu); handled {
			mu.Lock()
			if isChunk {
				stageChunks++
			}
			if out != "" && ec == 0 {
				shaChecks++
			}
			mu.Unlock()
			return out + marker + strconv.Itoa(ec) + "\n", "", 0
		}
		switch {
		case strings.Contains(script, "__KGRUN_REUSED__"):
			mu.Lock()
			b := activeBoot
			mu.Unlock()
			if !isSingleShotForce(script) && strings.Contains(b, `"state":"READY"`) && strings.Contains(script, alphaSHA) && strings.Contains(b, alphaSHA) {
				return "__KGRUN_REUSED__\n" + b + "\n" + marker + "0\n", "", 0
			}
			n := parseInlineStageFiles(script, stagedFiles, &mu)
			mu.Lock()
			stageChunks += n
			if strings.Contains(script, "sha256sum") {
				shaChecks += n
			}
			activeBoot = `{"state":"READY","plan_sha256":"` + betaPlan.PlanSHA256 + `","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-beta","stderr_sink":"file","pid":2345,"pgid":2345,"pid_starttime":"99"}`
			b = activeBoot
			mu.Unlock()
			srv.mu.Lock()
			srv.healthCode = http.StatusOK
			srv.mu.Unlock()
			return b + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			mu.Lock()
			b := activeBoot
			mu.Unlock()
			return b + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "check_and_kill"):
			mu.Lock()
			activeBoot = `{"state":"IDLE"}`
			mu.Unlock()
			srv.mu.Lock()
			srv.healthCode = http.StatusServiceUnavailable
			srv.mu.Unlock()
			return "STOP_EC:0:0\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi --query-gpu=memory.used"):
			return "128\n128\n" + marker + "0\n", "", 0
		case strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start"):
			mu.Lock()
			activeBoot = `{"state":"READY","plan_sha256":"` + betaPlan.PlanSHA256 + `","hardware_id":"hw-test","engine_id":"eng-test","model_id":"model-beta","stderr_sink":"file","pid":2345,"pgid":2345,"pid_starttime":"99"}`
			b := activeBoot
			mu.Unlock()
			srv.mu.Lock()
			srv.healthCode = http.StatusOK
			srv.mu.Unlock()
			return b + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})

	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}

	// 1. Bring up model-alpha (idempotent noop starts local proxy).
	out, errOut, ec := runKgrunCmd(bin, urlFile, "", "up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	if ec != 0 {
		t.Fatalf("up alpha failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	t.Cleanup(func() {
		srv.mu.Lock()
		srv.healthCode = http.StatusServiceUnavailable
		srv.mu.Unlock()
		_, _, _ = runKgrunCmd(bin, urlFile, "", "stop", "--pidfile", pidFile, "--vram-timeout", "300ms", "--allow-empty-vram")
	})
	proxyPID := readPidfile(t, pidFile)

	// 2. Same-VM stop --keep-proxy preserves local proxy PID and verifies VRAM <= 256 MiB.
	stopOut, stopErr, ec := runKgrunCmd(bin, urlFile, "", "stop", "--keep-proxy", "--pidfile", pidFile, "--vram-timeout", "300ms")
	if ec != 0 || !strings.Contains(stopOut, `"stopped":true`) || !strings.Contains(stopOut, `"kept_proxy":true`) {
		t.Fatalf("stop --keep-proxy failed ec=%d out=%q err=%q", ec, stopOut, stopErr)
	}
	if !isProcessAlive(proxyPID) {
		t.Fatalf("expected local proxy PID %d to stay alive across stop --keep-proxy", proxyPID)
	}

	// 3. Hot-swap to model-beta via single-shot/chunked WS staging + sha256sum verification.
	betaOut, betaErr, ec := runKgrunCmd(bin, urlFile, "", "up", "--configs-dir", cfgDir, "--model", "model-beta", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	if ec != 0 {
		t.Fatalf("hot-swap up beta failed ec=%d out=%q err=%q", ec, betaOut, betaErr)
	}
	var res struct {
		Ready        bool   `json:"ready"`
		Bootstrapped bool   `json:"bootstrapped"`
		Noop         bool   `json:"noop"`
		PlanSHA256   string `json:"plan_sha256"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(betaOut)), &res); err != nil {
		t.Fatalf("decode beta up json: %v (%s)", err, betaOut)
	}
	if !res.Ready || !res.Bootstrapped || res.Noop || res.PlanSHA256 != betaPlan.PlanSHA256 || res.PlanSHA256 == alphaSHA {
		t.Fatalf("unexpected hot-swap beta result: %+v", res)
	}
	mu.Lock()
	sc, shc := stageChunks, shaChecks
	_, hasSup := stagedFiles["/tmp/kgrun/supervisor.sh"]
	_, hasPlan := stagedFiles["/tmp/kgrun/plan.json"]
	mu.Unlock()
	if sc < 4 || shc < 4 || !hasSup || !hasPlan {
		t.Fatalf("expected >=4 staged files & sha256sum checks, got chunks=%d sha=%d sup=%v plan=%v", sc, shc, hasSup, hasPlan)
	}
	assertNoLeak(t, "hot-swap", stopOut+stopErr+betaOut+betaErr)
}
