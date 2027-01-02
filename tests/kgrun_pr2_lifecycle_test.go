package tests

import (
	"bytes"
	"encoding/json"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestKgrunPR2StopStatusProbeAndModels(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")
	pidFile := filepath.Join(t.TempDir(), "kgrun.pid")

	var stateMu sync.Mutex
	mode := "valid_stop"
	bootJSON := `{"state":"READY","plan_sha256":"abc123","pid":1111,"pgid":1111,"pid_starttime":"99","cmdline_match":"llama-server","dmon_pid":2222,"dmon_starttime":"100"}`
	gpuJSON := `{"topology":{"p2p_0_to_1":true}}`

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_STATUS_"):
			si := strings.Index(script, "__KGRUN_STATUS_")
			pfx := script[si : si+strings.Index(script[si:], "BOOT_BEGIN")]
			out := pfx + "BOOT_BEGIN\n" + bootJSON + "\n" + pfx + "BOOT_END\n" +
				pfx + "GPU_BEGIN\n" + gpuJSON + "\n" + pfx + "GPU_END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_STOP_"):
			si := strings.Index(script, "__KGRUN_STOP_")
			pfx := script[si : si+strings.Index(script[si:], "VRAM_BEGIN")]
			stateMu.Lock()
			m := mode
			stateMu.Unlock()
			ecLine := "STOP_EC:0:0\n"
			if m == "mismatch" {
				ecLine = "STOP_EC:3:3\n"
			}
			return ecLine + pfx + "VRAM_BEGIN\n128\n64\n" + pfx + "VRAM_END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return bootJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/gpu.json"):
			return gpuJSON + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}

	// probe --json ok with boot plan_sha256
	out, errOut, ec := runKgrunCmd(bin, urlFile, "", "probe", "--json", "--timeout", "5s")
	if ec != 0 || !strings.Contains(out, `"class":"ok"`) || !strings.Contains(out, `"plan_sha256":"abc123"`) {
		t.Fatalf("probe ok failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	assertNoLeak(t, "probe ok", out+errOut)

	// probe 401/403/404 -> session_expired
	for _, code := range []int{http.StatusUnauthorized, http.StatusForbidden, http.StatusNotFound} {
		srv.mu.Lock()
		srv.kernelsCode = code
		srv.mu.Unlock()
		out, _, ec = runKgrunCmd(bin, urlFile, "", "probe", "--json")
		if ec == 0 || !strings.Contains(out, `"class":"session_expired"`) {
			t.Fatalf("probe code=%d expected session_expired, got ec=%d out=%q", code, ec, out)
		}
	}
	srv.mu.Lock()
	srv.kernelsCode = http.StatusOK
	srv.healthCode = http.StatusBadGateway
	srv.mu.Unlock()

	// probe upstream_unavailable
	out, _, ec = runKgrunCmd(bin, urlFile, "", "probe", "--json")
	if ec == 0 || !strings.Contains(out, `"class":"upstream_unavailable"`) {
		t.Fatalf("probe 502 expected upstream_unavailable, got ec=%d out=%q", ec, out)
	}

	// status with local missing + remote boot/gpu exits 1 because local proxy is unhealthy
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "status", "--pidfile", pidFile, "--json")
	if ec != 1 || !strings.Contains(out, `"plan_sha256":"abc123"`) || !strings.Contains(out, `"p2p_0_to_1":true`) || !strings.Contains(out, `"remote_kernels_count":1`) {
		t.Fatalf("status expected ec=1 with remote boot/gpu, got ec=%d out=%q err=%q", ec, out, errOut)
	}

	// stop mismatch refusal (engine and dmon both mismatched)
	stateMu.Lock()
	mode = "mismatch"
	stateMu.Unlock()
	out, _, ec = runKgrunCmd(bin, urlFile, "", "stop", "--keep-proxy", "--pidfile", pidFile, "--vram-timeout", "500ms")
	if ec == 0 || !strings.Contains(out, `"refused_mismatch":true`) || !strings.Contains(out, `"stopped":false`) || !strings.Contains(out, `"killed_dmon":false`) {
		t.Fatalf("stop mismatch expected refusal, got ec=%d out=%q", ec, out)
	}

	// stop valid with VRAM poll, --keep-proxy, and full Jupyter REST teardown
	stateMu.Lock()
	mode = "valid_stop"
	stateMu.Unlock()
	out, errOut, ec = runKgrunCmd(bin, urlFile, "", "stop", "--keep-proxy", "--pidfile", pidFile, "--vram-timeout", "300ms")
	if ec != 0 || !strings.Contains(out, `"stopped":true`) || !strings.Contains(out, `"kept_proxy":true`) || !strings.Contains(out, `"killed_engine":true`) || !strings.Contains(out, `"killed_dmon":true`) || !strings.Contains(out, `"kernels_deleted":1`) || !strings.Contains(out, `"kernels_remaining":0`) || !strings.Contains(out, `"server_shutdown":true`) || !strings.Contains(out, `"kernel_kept":false`) {
		t.Fatalf("stop valid failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	assertNoLeak(t, "stop", out+errOut)

	// models export-pi excludes archived by default, includes with flag
	cfgDir := filepath.Join(repoRoot(t), "configs")
	out, errOut, ec = runKgrunCmd(bin, "", "", "models", "export-pi", "--configs-dir", cfgDir)
	if ec != 0 || !strings.Contains(out, `"baseUrl":"http://127.0.0.1:18080/v1"`) {
		t.Fatalf("models export-pi failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	var piDef struct {
		Models []struct {
			ID string `json:"id"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(out), &piDef); err != nil {
		t.Fatalf("decode export-pi: %v", err)
	}
	defCount := len(piDef.Models)
	outArc, errOut, ec := runKgrunCmd(bin, "", "", "models", "export-pi", "--configs-dir", cfgDir, "--include-archived")
	if ec != 0 {
		t.Fatalf("models export-pi --include-archived failed ec=%d err=%q", ec, errOut)
	}
	var piArc struct {
		Models []struct {
			ID string `json:"id"`
		} `json:"models"`
	}
	if err := json.Unmarshal([]byte(outArc), &piArc); err != nil {
		t.Fatalf("decode export-pi archived: %v", err)
	}
	if len(piArc.Models) <= defCount {
		t.Fatalf("expected archived models to increase count: default=%d archived=%d", defCount, len(piArc.Models))
	}
}

func TestKgrunPR2ProxyGuardrails(t *testing.T) {
	t.Parallel()
	// Malformed tool_calls does not panic, returns 502 invalid_upstream_json
	_, uMalformed := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"choices":[{"message":{"tool_calls":["not-an-object"]}}]}`))
	})
	var logBuf bytes.Buffer
	h, err := proxy.New(proxy.Config{Secret: uMalformed, Logger: slog.New(slog.NewTextHandler(&logBuf, nil))})
	if err != nil {
		t.Fatal(err)
	}
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", strings.NewReader(`{"stream":true,"messages":[]}`))
	req.Header.Set("Content-Type", "application/json")
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadGateway || !strings.Contains(rec.Body.String(), "invalid_upstream_json") {
		t.Fatalf("expected 502 invalid_upstream_json, got %d: %s", rec.Code, rec.Body.String())
	}

	// 401/403 return kaggle_session_expired
	for _, code := range []int{http.StatusUnauthorized, http.StatusForbidden} {
		_, uExp := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(code)
		})
		hp, _ := proxy.New(proxy.Config{Secret: uExp})
		rr := httptest.NewRecorder()
		hp.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/models", nil))
		if rr.Code != http.StatusServiceUnavailable || !strings.Contains(rr.Body.String(), "kaggle_session_expired") {
			t.Fatalf("status %d expected 503 kaggle_session_expired, got %d: %s", code, rr.Code, rr.Body.String())
		}
		assertNoLeak(t, "proxy expiry", rr.Body.String())
	}

	// upstream_timings logged on 200 OK
	_, uOK := newMockKaggle(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"data":[]}`))
	})
	logBuf.Reset()
	hp, _ := proxy.New(proxy.Config{Secret: uOK, Logger: slog.New(slog.NewTextHandler(&logBuf, nil))})
	rr := httptest.NewRecorder()
	hp.ServeHTTP(rr, httptest.NewRequest(http.MethodGet, "http://127.0.0.1:18080/v1/models", nil))
	if rr.Code != http.StatusOK || !strings.Contains(logBuf.String(), "upstream_timings") {
		t.Fatalf("expected 200 + upstream_timings log, got %d log=%q", rr.Code, logBuf.String())
	}

	// >16 MiB request rejected with 413
	bigReq := bytes.NewReader(make([]byte, (16<<20)+16))
	rr = httptest.NewRecorder()
	reqBig := httptest.NewRequest(http.MethodPost, "http://127.0.0.1:18080/v1/chat/completions", bigReq)
	reqBig.Header.Set("Content-Type", "application/json")
	hp.ServeHTTP(rr, reqBig)
	if rr.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 on >16 MiB request, got %d", rr.Code)
	}

	// Sanity check unused import
	_ = secreturl.Redacted
}
