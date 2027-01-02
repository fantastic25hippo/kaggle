package main

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestExecuteStopEmptySessionNoPostKernel(t *testing.T) {
	const secPath = "/k/55555555/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..EMP_IV.EMP_CT.EMP_TAG/proxy"
	for _, keepKernel := range []bool{false, true} {
		name := "teardown_server"
		if keepKernel {
			name = "keep_kernel"
		}
		t.Run(name, func(t *testing.T) {
			var postKernels, wsDials, shutCalls atomic.Int32
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				switch {
				case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
					w.Header().Set("Content-Type", "application/json")
					_, _ = w.Write([]byte(`[]`))
				case r.Method == http.MethodPost && r.URL.Path == secPath+"/api/kernels":
					postKernels.Add(1)
					w.WriteHeader(http.StatusCreated)
					_, _ = w.Write([]byte(`{"id":"unexpected"}`))
				case strings.Contains(r.URL.Path, "/channels"):
					wsDials.Add(1)
					w.WriteHeader(http.StatusInternalServerError)
				case r.Method == http.MethodPost && r.URL.Path == secPath+"/api/shutdown":
					shutCalls.Add(1)
					w.WriteHeader(http.StatusOK)
				case r.URL.Path == secPath+"/proxy/8080/health":
					w.WriteHeader(http.StatusBadGateway)
				default:
					w.WriteHeader(http.StatusNotFound)
				}
			}))
			defer srv.Close()

			sec, err := secreturl.Parse(srv.URL + secPath)
			if err != nil {
				t.Fatal(err)
			}
			tmp := t.TempDir()
			pidPath := filepath.Join(tmp, "kgrun.pid")
			idlePath := idleStatePath(pidPath)
			_ = os.WriteFile(idlePath, []byte(`{"idle_timeout":"20m","last_activity":"2027-01-02T00:00:00Z"}`+"\n"), 0o600)

			res := executeStop(context.Background(), sec, stopOptions{
				keepKernel:  keepKernel,
				timeout:     5 * time.Second,
				vramTimeout: 2 * time.Second,
				baselineMiB: 256,
				pidPath:     pidPath,
			})
			if !res.Stopped || !res.HealthDown || res.Error != "" {
				t.Fatalf("expected clean empty-session stop, got %+v", res)
			}
			if postKernels.Load() != 0 {
				t.Fatalf("empty-session stop issued %d POST /api/kernels calls, want 0", postKernels.Load())
			}
			if wsDials.Load() != 0 {
				t.Fatalf("empty-session stop issued %d WS dials, want 0", wsDials.Load())
			}
			if !keepKernel && shutCalls.Load() != 1 {
				t.Fatalf("expected 1 POST /api/shutdown call, got %d", shutCalls.Load())
			}
			if keepKernel && shutCalls.Load() != 0 {
				t.Fatalf("expected 0 POST /api/shutdown calls with --keep-kernel, got %d", shutCalls.Load())
			}
			if _, err := os.Stat(idlePath); !os.IsNotExist(err) {
				t.Fatalf("expected %s to be removed on stop, err=%v", idlePath, err)
			}
		})
	}
}

func TestStopAtomicScriptExitsPromptlyBeforeOneSecond(t *testing.T) {
	cmd := exec.Command("bash", "-c", "sleep 30; :", "fast-exit-engine")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
	})
	dcmd := exec.Command("sleep", "30")
	if err := dcmd.Start(); err != nil {
		t.Fatal(err)
	}
	dpid := dcmd.Process.Pid
	t.Cleanup(func() {
		_ = dcmd.Process.Kill()
		_ = dcmd.Wait()
	})

	dir := t.TempDir()
	bootPath := filepath.Join(dir, "boot.json")
	dmonPath := filepath.Join(dir, "dmon.pid")
	boot := stopTestBoot{
		PID:              pid,
		PGID:             pid,
		PIDStartTime:     testProcStarttime(t, pid),
		CmdlineMatch:     "fast-exit-engine",
		DmonPID:          dpid,
		DmonStart:        testProcStarttime(t, dpid),
		DmonCmdlineMatch: "sleep",
	}
	raw, _ := json.Marshal(boot)
	if err := os.WriteFile(bootPath, raw, 0o600); err != nil {
		t.Fatal(err)
	}

	opts := stopOptions{vramTimeout: 100 * time.Millisecond, baselineMiB: 256, allowEmptyVRAM: true}
	nonce := "fastexit01"
	script := strings.ReplaceAll(stopAtomicScript(opts, nonce), "/tmp/kgrun/state/boot.json", bootPath)
	script = strings.ReplaceAll(script, "/tmp/kgrun/state/dmon.pid", dmonPath)

	start := time.Now()
	out, err := exec.Command("bash", "-c", script).CombinedOutput()
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("stopAtomicScript failed: %v\n%s", err, out)
	}
	ke, kd, refused, _, _, vramOK := parseStopAtomicOutput(string(out), nonce, opts)
	if !ke || !kd || refused || !vramOK {
		t.Fatalf("unexpected stop parse: ke=%v kd=%v refused=%v vramOK=%v\n%s", ke, kd, refused, vramOK, out)
	}
	// Previously two unconditional sleep 1 calls took >= 2.0s; polling should finish well under 1s.
	if elapsed >= 900*time.Millisecond {
		t.Fatalf("check_and_kill took %v, expected < 900ms (no unconditional 2s sleep)", elapsed)
	}
}

func TestExecuteStopNoSpinOnStaleVRAM(t *testing.T) {
	const secPath = "/k/44444444/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..ST_IV.ST_CT.ST_TAG/proxy"
	var healthCalls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[{"id":"k-1"}]`))
		case r.URL.Path == secPath+"/proxy/8080/health":
			healthCalls.Add(1)
			w.WriteHeader(http.StatusBadGateway)
		case strings.Contains(r.URL.Path, "/channels"):
			hj, ok := w.(http.Hijacker)
			if !ok {
				return
			}
			conn, rw, err := hj.Hijack()
			if err != nil {
				return
			}
			defer conn.Close()
			// Non-zero pid so pidAbsent=false, and high VRAM (500 MiB > 256 baseline) so vramOK=false.
			handleMockStopWS(conn, rw, r.Header.Get("Sec-WebSocket-Key"), `{"pid":42,"dmon_pid":0}`, "500\n500\n")
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer srv.Close()

	sec, err := secreturl.Parse(srv.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	res := executeStop(context.Background(), sec, stopOptions{
		keepProxy:   true,
		keepKernel:  true,
		timeout:     5 * time.Second,
		vramTimeout: 4 * time.Second,
		baselineMiB: 256,
		pidPath:     filepath.Join(t.TempDir(), "kgrun.pid"),
	})
	elapsed := time.Since(start)
	if res.Stopped {
		t.Fatalf("expected Stopped=false when VRAM remains above baseline, got %+v", res)
	}
	if !res.HealthDown {
		t.Fatalf("expected HealthDown=true, got %+v", res)
	}
	if elapsed > 1*time.Second {
		t.Fatalf("executeStop spun for %v on stale vramOK=false (healthCalls=%d)", elapsed, healthCalls.Load())
	}
	if got := healthCalls.Load(); got != 1 {
		t.Fatalf("expected 1 health check when vramOK=false, got %d", got)
	}
}
