package tests

import (
	"crypto/sha256"
	"encoding/base64"
	"encoding/hex"
	"encoding/json"
	"net/http"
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
		case strings.Contains(script, "__KGRUN_STOP_"):
			mu.Lock()
			sawScript = script
			mu.Unlock()
			si := strings.Index(script, "__KGRUN_STOP_")
			pfx := script[si : si+strings.Index(script[si:], "VRAM_BEGIN")]
			return "STOP_EC:0:2\n" + pfx + "VRAM_BEGIN\n\n" + pfx + "VRAM_END\n" + marker + "0\n", "", 0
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

	// Verify atomic stop script reads boot.json safely via base64 + grep -qF -- "$kwant_cmd".
	mu.Lock()
	s := sawScript
	mu.Unlock()
	if !strings.Contains(s, "base64.b64encode") || !strings.Contains(s, `grep -qF -- "$kwant_cmd"`) {
		t.Fatalf("expected injection-safe base64 boot.json extraction and fixed-string grep in atomic stop script, got:\n%s", s)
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
		case strings.Contains(script, "__KGRUN_STOP_"):
			si := strings.Index(script, "__KGRUN_STOP_")
			pfx := script[si : si+strings.Index(script[si:], "VRAM_BEGIN")]
			mu.Lock()
			activeBoot = `{"state":"IDLE"}`
			mu.Unlock()
			srv.mu.Lock()
			srv.healthCode = http.StatusServiceUnavailable
			srv.mu.Unlock()
			return "STOP_EC:0:0\n" + pfx + "VRAM_BEGIN\n128\n128\n" + pfx + "VRAM_END\n" + marker + "0\n", "", 0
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
