package tests

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestCLIUpCleansUpOverlappedProxyOnBootFailure(t *testing.T) {
	t.Parallel()
	bin := buildKgrun(t)
	cfgDir, _ := writePR3TestConfigs(t)
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		if strings.Contains(script, "supervisor.sh") && strings.Contains(script, "start") {
			// Delay slightly so overlapped local proxy binds before remote boot fails.
			return `{"state":"FAILED","error":"simulated engine boot failure"}` + "\n" + marker + "1\n", "", 150 * time.Millisecond
		}
		return marker + "0\n", "", 0
	})

	tmp := t.TempDir()
	pidfile := filepath.Join(tmp, "kgrun.pid")
	logfile := filepath.Join(tmp, "kgrun.log")
	addr := freeLoopbackAddr(t)

	_, _, code := runKgrun(t, bin, baseEnvWithoutURL(), srv.secretURL+"\n",
		"up", "--read-stdin", "--configs-dir", cfgDir, "--model", "model-alpha",
		"--listen", addr, "--pidfile", pidfile, "--log", logfile, "--bootstrap-timeout", "10s")
	if code == 0 {
		t.Fatalf("expected non-zero exit when remote boot fails")
	}
	if b, err := os.ReadFile(pidfile); err == nil {
		if pid, perr := strconv.Atoi(strings.TrimSpace(string(b))); perr == nil && isProcessAlive(pid) {
			t.Fatalf("overlapped local proxy PID %d was not cleaned up on remote boot failure", pid)
		}
	}
}

func TestLifecycleLatencyBenchmark150msRTT(t *testing.T) {
	const rtt = 150 * time.Millisecond
	bin := buildKgrunBin(t)
	cfgDir, alphaSHA := writePR3TestConfigs(t)

	// Fake kgrun-vm binary alongside kgrun (via KGRUN_VM_BIN).
	vmBinDir := t.TempDir()
	vmBinPath := filepath.Join(vmBinDir, "kgrun-vm")
	if err := os.WriteFile(vmBinPath, []byte("#!/bin/sh\necho kgrun-vm\n"), 0o755); err != nil {
		t.Fatal(err)
	}

	var (
		mu             sync.Mutex
		vmStaged       bool
		booted         bool
		wsDials        atomic.Int32
		httpKernelsGet atomic.Int32
		httpHealthGet  atomic.Int32
		httpModelsGet  atomic.Int32
		httpPutCount   atomic.Int32
		httpDelCount   atomic.Int32
		httpShutCount  atomic.Int32
	)

	readyBootJSON := `{"state":"READY","plan_sha256":"` + alphaSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","pid":1234,"pgid":1234,"pid_starttime":"42"}`

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		wsDials.Add(1)
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_STOP_"):
			si := strings.Index(script, "__KGRUN_STOP_")
			pfx := script[si : si+strings.Index(script[si:], "VRAM_BEGIN")]
			return "STOP_EC:0:0\n" + pfx + "VRAM_BEGIN\n0\n0\n" + pfx + "VRAM_END\n" + pfx + "HEALTH:7:000\n" + marker + "0\n", "", rtt
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return readyBootJSON + "\n" + marker + "0\n", "", rtt
		case strings.Contains(script, "__KGRUN_VM_MISSING__"):
			mu.Lock()
			if strings.Contains(script, "gunzip -c") {
				vmStaged = true
			}
			staged := vmStaged
			isBooted := booted
			if !staged {
				mu.Unlock()
				return "__KGRUN_VM_MISSING__\n" + marker + "0\n", "", rtt
			}
			if isBooted {
				mu.Unlock()
				return "__KGRUN_REUSED__\n" + readyBootJSON + "\n__KGRUN_V1_MODELS__\n{\"data\":[{\"id\":\"model-alpha\"}]}\n" + marker + "0\n", "", rtt
			}
			booted = true
			mu.Unlock()
			return readyBootJSON + "\n__KGRUN_V1_MODELS__\n{\"data\":[{\"id\":\"model-alpha\"}]}\n" + marker + "0\n", "", rtt
		default:
			return marker + "0\n", "", rtt
		}
	})

	// Wrap srv's handler with 150ms RTT injection and per-endpoint call counting.
	origHandler := srv.srv.Config.Handler
	srv.srv.Config.Handler = http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		isWS := strings.Contains(r.URL.Path, "/channels")
		if !isWS {
			time.Sleep(rtt)
		}
		switch {
		case r.Method == http.MethodGet && strings.HasSuffix(r.URL.Path, "/api/kernels"):
			httpKernelsGet.Add(1)
		case strings.HasSuffix(r.URL.Path, "/proxy/8080/health"):
			httpHealthGet.Add(1)
		case strings.HasSuffix(r.URL.Path, "/proxy/8080/v1/models"):
			httpModelsGet.Add(1)
		case r.Method == http.MethodPut && strings.Contains(r.URL.Path, "/api/contents/"):
			httpPutCount.Add(1)
			w.WriteHeader(http.StatusCreated)
			_, _ = w.Write([]byte(`{"type":"file"}`))
			return
		case r.Method == http.MethodDelete && strings.Contains(r.URL.Path, "/api/kernels/"):
			httpDelCount.Add(1)
			w.WriteHeader(http.StatusNoContent)
			return
		case r.Method == http.MethodPost && strings.HasSuffix(r.URL.Path, "/api/shutdown"):
			httpShutCount.Add(1)
			w.WriteHeader(http.StatusOK)
			return
		}
		origHandler.ServeHTTP(w, r)
	})

	rtDir := t.TempDir()
	stateHome := t.TempDir()
	runsDir := filepath.Join(t.TempDir(), "runs")
	urlFile := filepath.Join(rtDir, "kgrun.url")
	pidFile := filepath.Join(rtDir, "kgrun.pid")
	logFile := filepath.Join(rtDir, "kgrun.log")
	listen := freeLoopbackAddr(t)

	if _, _, ec := runKgrunCmdWithState(bin, urlFile, stateHome, runsDir, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}
	t.Cleanup(func() {
		if b, err := os.ReadFile(pidFile); err == nil {
			if pid, perr := strconv.Atoi(strings.TrimSpace(string(b))); perr == nil {
				if p, ferr := os.FindProcess(pid); ferr == nil {
					_ = p.Kill()
				}
			}
		}
	})

	resetCounts := func() {
		wsDials.Store(0)
		httpKernelsGet.Store(0)
		httpHealthGet.Store(0)
		httpModelsGet.Store(0)
		httpPutCount.Store(0)
		httpDelCount.Store(0)
		httpShutCount.Store(0)
	}

	envWithVMBin := append(baseEnvWithoutURL(),
		"KGRUN_NO_SYSTEMD=1",
		"KGRUN_URL_FILE="+urlFile,
		"XDG_RUNTIME_DIR="+filepath.Dir(urlFile),
		"XDG_STATE_HOME="+stateHome,
		"KGRUN_RUNS_DIR="+runsDir,
		"KGRUN_VM_BIN="+vmBinPath,
	)

	// 1. Cold `kgrun up` (kgrun-vm cache miss via REST PUT + folded finalize + overlapped proxy + loopback /v1/models).
	resetCounts()
	t0 := time.Now()
	outCold, errCold, ecCold := runKgrun(t, bin, envWithVMBin, "",
		"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	coldDur := time.Since(t0)
	if ecCold != 0 {
		t.Fatalf("cold up failed ec=%d out=%q err=%q", ecCold, outCold, errCold)
	}
	if wsDials.Load() != 2 || httpPutCount.Load() != 1 || httpModelsGet.Load() != 0 {
		t.Fatalf("cold up unexpected call counts: ws=%d put=%d v1_models_http=%d (want ws=2 put=1 v1_models_http=0)",
			wsDials.Load(), httpPutCount.Load(), httpModelsGet.Load())
	}
	t.Logf("BENCH[150ms RTT] cold_up: wall=%v ws_dials=%d rest_puts=%d kernels_get=%d v1_models_http=%d",
		coldDur.Round(time.Millisecond), wsDials.Load(), httpPutCount.Load(), httpKernelsGet.Load(), httpModelsGet.Load())

	// 2. Noop `kgrun up` (cached kgrun-vm + reuse preamble + overlapped proxy + loopback /v1/models).
	resetCounts()
	t0 = time.Now()
	outNoop, errNoop, ecNoop := runKgrun(t, bin, envWithVMBin, "",
		"up", "--configs-dir", cfgDir, "--model", "model-alpha", "--listen", listen, "--pidfile", pidFile, "--log", logFile)
	noopDur := time.Since(t0)
	if ecNoop != 0 {
		t.Fatalf("noop up failed ec=%d out=%q err=%q", ecNoop, outNoop, errNoop)
	}
	var noopResp struct {
		Ready         bool `json:"ready"`
		Noop          bool `json:"noop"`
		V1ModelsReady bool `json:"v1_models_ready"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(outNoop)), &noopResp); err != nil || !noopResp.Ready || !noopResp.Noop || !noopResp.V1ModelsReady {
		t.Fatalf("unexpected noop up JSON: %q (err=%v)", outNoop, err)
	}
	if wsDials.Load() != 1 || httpPutCount.Load() != 0 || httpModelsGet.Load() != 0 {
		t.Fatalf("noop up unexpected call counts: ws=%d put=%d v1_models_http=%d (want ws=1 put=0 v1_models_http=0)",
			wsDials.Load(), httpPutCount.Load(), httpModelsGet.Load())
	}
	t.Logf("BENCH[150ms RTT] noop_up: wall=%v ws_dials=%d rest_puts=%d kernels_get=%d v1_models_http=%d",
		noopDur.Round(time.Millisecond), wsDials.Load(), httpPutCount.Load(), httpKernelsGet.Load(), httpModelsGet.Load())

	// 3. `kgrun probe` (RunWithBoot: concurrent /api/kernels + /proxy/8080/health + single GET /api/kernels).
	resetCounts()
	sec, err := secreturl.Parse(srv.secretURL)
	if err != nil {
		t.Fatal(err)
	}
	hc := sec.HTTPClient(nil, 5*time.Second)
	jc := jws.New(sec, hc)
	t0 = time.Now()
	rep := probe.RunWithBoot(context.Background(), sec, hc, jc)
	probeDur := time.Since(t0)
	if !rep.OK || rep.Boot == nil || rep.Boot.State != "READY" {
		t.Fatalf("unexpected probe report: %+v", rep)
	}
	if httpKernelsGet.Load() != 1 || httpHealthGet.Load() != 1 || wsDials.Load() != 1 {
		t.Fatalf("probe unexpected call counts: kernels_get=%d health_get=%d ws=%d (want 1/1/1)",
			httpKernelsGet.Load(), httpHealthGet.Load(), wsDials.Load())
	}
	t.Logf("BENCH[150ms RTT] probe: wall=%v kernels_get=%d health_get=%d ws_dials=%d",
		probeDur.Round(time.Millisecond), httpKernelsGet.Load(), httpHealthGet.Load(), wsDials.Load())

	// 4. `kgrun stop` (fast exit polling + loopback health + overlapped proxy stop + kernel teardown).
	resetCounts()
	t0 = time.Now()
	outStop, errStop, ecStop := runKgrun(t, bin, envWithVMBin, "",
		"stop", "--keep-kernel", "--pidfile", pidFile, "--vram-timeout", "500ms")
	stopDur := time.Since(t0)
	if ecStop != 0 {
		t.Fatalf("stop failed ec=%d out=%q err=%q", ecStop, outStop, errStop)
	}
	if wsDials.Load() != 1 || httpHealthGet.Load() != 0 {
		t.Fatalf("stop unexpected call counts: ws=%d remote_health=%d (want ws=1 remote_health=0)",
			wsDials.Load(), httpHealthGet.Load())
	}
	t.Logf("BENCH[150ms RTT] stop: wall=%v kernels_get=%d ws_dials=%d remote_health=%d",
		stopDur.Round(time.Millisecond), httpKernelsGet.Load(), wsDials.Load(), httpHealthGet.Load())
}
