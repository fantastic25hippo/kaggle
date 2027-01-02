package qualify

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/jws"
)

func TestRunProxyE2EFailsClosedOnEmpty200(t *testing.T) {
	badCases := []struct {
		name string
		body string
	}{
		{"empty_object", `{}`},
		{"empty_choices", `{"choices":[]}`},
		{"blank_content", `{"choices":[{"message":{"role":"assistant","content":"   "}}]}`},
		{"empty_tool_name", `{"choices":[{"message":{"tool_calls":[{"function":{"name":"","arguments":"{}"}}]}}]}`},
		{"invalid_json", `not-json`},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()
			got := runProxyE2E(context.Background(), srv.Client(), srv.URL, 10)
			if got.OK || got.ToolCallsOK {
				t.Fatalf("%s: expected fail-closed (OK=false, ToolCallsOK=false), got %+v", tc.name, got)
			}
		})
	}

	goodCases := []struct {
		name string
		body string
	}{
		{"valid_content", `{"choices":[{"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}`},
		{"valid_tool_call", `{"choices":[{"message":{"tool_calls":[{"function":{"name":"read_file","arguments":"{\"path\":\"a.go\"}"}}]},"finish_reason":"tool_calls"}]}`},
	}
	for _, tc := range goodCases {
		t.Run(tc.name, func(t *testing.T) {
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "application/json")
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write([]byte(tc.body))
			}))
			defer srv.Close()
			got := runProxyE2E(context.Background(), srv.Client(), srv.URL, 10)
			if !got.OK || !got.ToolCallsOK {
				t.Fatalf("%s: expected OK=true and ToolCallsOK=true, got %+v", tc.name, got)
			}
		})
	}
}

func TestRunPropagatesCollectGPUError(t *testing.T) {
	orig := collectGPUFn
	t.Cleanup(func() { collectGPUFn = orig })
	collectGPUFn = func(context.Context, *jws.Client, string, collect.GPUCollectOptions) (*collect.GPUArtifact, error) {
		return nil, fmt.Errorf("nvidia-smi transport failed")
	}

	client, kid := newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		_, marker := verifyDecodeShell(code)
		return marker + "0\n", "", 0
	})
	_, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		NsysMode:   "off",
	})
	if err == nil || !strings.Contains(err.Error(), "collect GPU telemetry") || !strings.Contains(err.Error(), "nvidia-smi transport failed") {
		t.Fatalf("expected propagated CollectGPU error, got %v", err)
	}
}

func TestRunWiresSoakOOMAndHangCounts(t *testing.T) {
	client, kid := newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		script, marker := verifyDecodeShell(code)
		switch {
		case strings.Contains(script, "__KGRUN_POSTBENCH_"):
			pi := strings.Index(script, "__KGRUN_POSTBENCH_")
			pfx := script[pi : pi+strings.Index(script[pi:], "VRAM")]
			return pfx + "VRAM\n11000,11500\n" + pfx + "DMON\n" + pfx + "END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "bench-suite"):
			return benchSuiteUsedMarker + "\n" + `{"cold":{"ms":1,"timings":{"prompt_per_second":1000,"predicted_per_second":60}},"warm":{"ms":1,"timings":{"predicted_per_second":60}},"tools":[],"soak_ok":105,"soak_oom":1,"soak_hang":2,"soak_http_err":0,"soak_timeout":0}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/vram_peak.log"):
			return "11000,11500\n" + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_BOOTLOG_"):
			// Batched boot+log fetch (#54): reply in nonce-delimited sections.
			i := strings.Index(script, "__KGRUN_BOOTLOG_")
			j := strings.Index(script[i:], "_BOOT_BEGIN")
			pfx := script[i : i+j+1]
			boot := `{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}`
			return pfx + "BOOT_BEGIN\n" + boot + "\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "/tmp/kgrun/state/boot.json"):
			return `{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			return "0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" + marker + "0\n", "", 0
		case strings.Contains(code, "can_device_access_peer"):
			return `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n", "", 0
		case strings.Contains(script, "bench-suite"):
			return benchSuiteUsedMarker + "\n" + `{"cold":{"ms":1,"timings":{"prompt_per_second":1000,"predicted_per_second":60}},"warm":{"ms":1,"timings":{"predicted_per_second":60}},"tools":[],"soak_ok":105,"soak_oom":1,"soak_hang":2,"soak_http_err":0,"soak_timeout":0}` + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	res, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		NsysMode:   "off",
	})
	if err != nil {
		t.Fatalf("Run live: %v", err)
	}
	soak := res.Workload.Gates.MultiTurnSoak
	if soak.OOMCount != 1 || soak.HangCount != 2 {
		t.Fatalf("expected OOMCount=1 HangCount=2, got %+v", soak)
	}
	if soak.Pass || res.Workload.Gates.OverallPass {
		t.Fatalf("expected soak and overall gate to fail on non-zero OOM/hang counts: %+v", res.Workload.Gates)
	}
}
