package qualify

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

func passingToolResponses(t *testing.T, fx *Fixture) []ToolResponse {
	t.Helper()
	out := make([]ToolResponse, len(fx.ToolCases))
	for i, tc := range fx.ToolCases {
		args, err := json.Marshal(tc.RequiredArgs)
		if err != nil {
			t.Fatalf("marshal required args for %s: %v", tc.ID, err)
		}
		out[i] = ToolResponse{
			FinishReason: tc.ExpectedFinishReason,
			ToolCalls:    []ToolCallPayload{{Name: tc.ExpectedTool, Arguments: string(args)}},
		}
	}
	return out
}

func TestToolCallParityDiagnosticsInWorkloadJSON(t *testing.T) {
	fx, _, err := LoadFixture()
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	passing := passingToolResponses(t, fx)

	passGate := evaluateToolCallParity(fx.ToolCases, passing)
	if passGate.Passed != len(fx.ToolCases) || passGate.Total != len(fx.ToolCases) || passGate.Failures != nil {
		t.Fatalf("expected all-pass parity with nil failures, got %+v", passGate)
	}
	passDir := t.TempDir()
	if err := writeArtifacts(passDir, &VerifyResult{Workload: &WorkloadArtifact{
		SchemaVersion: 2,
		Gates:         WorkloadGates{ToolCallParity: passGate},
	}}); err != nil {
		t.Fatalf("writeArtifacts pass: %v", err)
	}
	passRaw, err := os.ReadFile(filepath.Join(passDir, "workload.json"))
	if err != nil {
		t.Fatalf("read pass workload.json: %v", err)
	}
	if strings.Contains(string(passRaw), `"failures"`) {
		t.Fatalf("30/30 pass workload.json must omit failures: %s", passRaw)
	}

	bad := append([]ToolResponse(nil), passing...)
	tc0 := fx.ToolCases[0]
	wrongArgs := map[string]any{}
	for k := range tc0.RequiredArgs {
		wrongArgs[k] = "wrong-" + k
	}
	wrongJSON, err := json.Marshal(wrongArgs)
	if err != nil {
		t.Fatalf("marshal wrong args: %v", err)
	}
	bad[0] = ToolResponse{
		FinishReason: tc0.ExpectedFinishReason,
		ToolCalls:    []ToolCallPayload{{Name: tc0.ExpectedTool, Arguments: string(wrongJSON)}},
	}
	failGate := evaluateToolCallParity(fx.ToolCases, bad)
	if failGate.Passed != len(fx.ToolCases)-1 || failGate.ArgFailures != 1 || len(failGate.Failures) != 1 {
		t.Fatalf("expected 29/30 with 1 arg failure, got %+v", failGate)
	}
	ff := failGate.Failures[0]
	if ff.CaseID != tc0.ID || ff.FailureKind != "arg" || !reflect.DeepEqual(ff.ExpectedArgs, tc0.RequiredArgs) {
		t.Fatalf("unexpected failure record: %+v", ff)
	}
	for k := range tc0.RequiredArgs {
		if ff.ActualArgs[k] != "wrong-"+k {
			t.Fatalf("actual_args[%q]=%v, want %q", k, ff.ActualArgs[k], "wrong-"+k)
		}
	}
	failDir := t.TempDir()
	if err := writeArtifacts(failDir, &VerifyResult{Workload: &WorkloadArtifact{
		SchemaVersion: 2,
		Gates:         WorkloadGates{ToolCallParity: failGate},
	}}); err != nil {
		t.Fatalf("writeArtifacts fail: %v", err)
	}
	failRaw, err := os.ReadFile(filepath.Join(failDir, "workload.json"))
	if err != nil {
		t.Fatalf("read fail workload.json: %v", err)
	}
	var doc struct {
		Gates struct {
			ToolCallParity struct {
				Passed      int               `json:"passed"`
				ArgFailures int               `json:"arg_failures"`
				Failures    []ToolCallFailure `json:"failures"`
			} `json:"tool_call_parity"`
		} `json:"gates"`
	}
	if err := json.Unmarshal(failRaw, &doc); err != nil {
		t.Fatalf("decode fail workload.json: %v", err)
	}
	tp := doc.Gates.ToolCallParity
	if tp.Passed != len(fx.ToolCases)-1 || tp.ArgFailures != 1 || len(tp.Failures) != 1 {
		t.Fatalf("unexpected workload.json parity gate: %+v", tp)
	}
	if tp.Failures[0].CaseID != tc0.ID || tp.Failures[0].FailureKind != "arg" ||
		!reflect.DeepEqual(tp.Failures[0].ExpectedArgs, tc0.RequiredArgs) {
		t.Fatalf("unexpected workload.json failure record: %+v", tp.Failures[0])
	}
	for k := range tc0.RequiredArgs {
		if tp.Failures[0].ActualArgs[k] != "wrong-"+k {
			t.Fatalf("workload.json actual_args[%q]=%v, want %q", k, tp.Failures[0].ActualArgs[k], "wrong-"+k)
		}
	}

	partialGate := evaluateToolCallParity(fx.ToolCases, passing[:len(passing)-1])
	if partialGate.Passed != len(fx.ToolCases)-1 || partialGate.SchemaFailures != 1 ||
		len(partialGate.Failures) != 1 || partialGate.Failures[0].FailureKind != "schema" ||
		partialGate.Failures[0].CaseID != fx.ToolCases[len(fx.ToolCases)-1].ID {
		t.Fatalf("unexpected missing-response diagnostics: %+v", partialGate)
	}
}

func TestRunLiveRefreshesDmonAfterBench(t *testing.T) {
	idleDmon := strings.Join([]string{
		"# gpu   pwr gtemp mtemp    sm   mem   enc   dec   jpg   ofa  mclk  pclk rxpci txpci",
		"# Idx     W     C     C     %     %     %     %     %     %   MHz   MHz  MB/s  MB/s",
		"    0    20    40     -     0     0     0     0     0     0  5000  1470    10    20",
		"    1    22    41     -     0     0     0     0     0     0  5000  1500    10    20",
	}, "\n")
	activeDmon := strings.Join([]string{
		"    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140",
		"    1    68    66     -    80    59     0     0     0     0  5000  1500   100   160",
	}, "\n")
	var mu sync.Mutex
	dmonReads := 0
	bootReads := 0
	client, kid := newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		script, marker := verifyDecodeShell(code)
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/vram_peak.log"):
			return "11000,11500\n" + marker + "0\n", "", 0
		case strings.Contains(script, "vram_peak.pid") && strings.Contains(script, "kill"):
			return marker + "0\n", "", 0
		case strings.Contains(script, "nohup") && strings.Contains(script, "vram_peak.log"):
			return marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_GPU_"):
			mu.Lock()
			dmonReads++
			mu.Unlock()
			gi := strings.Index(script, "__KGRUN_GPU_")
			pfx := script[gi : gi+strings.Index(script[gi:], "SMI")]
			out := pfx + "SMI\n" +
				"0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" +
				pfx + "CUDA\n" + `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n" +
				pfx + "DMON\n" + idleDmon + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_BOOTLOG_"):
			mu.Lock()
			bootReads++
			n := bootReads
			mu.Unlock()
			bi := strings.Index(script, "__KGRUN_BOOTLOG_")
			pfx := script[bi : bi+strings.Index(script[bi:], "BOOT_BEGIN")]
			if n == 1 {
				return pfx + "BOOT_BEGIN\n\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\n\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0
			}
			return pfx + "BOOT_BEGIN\n" + `{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}` + "\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\nengine log line\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "/tmp/kgrun/state/dmon.log"):
			mu.Lock()
			dmonReads++
			n := dmonReads
			mu.Unlock()
			if n == 1 {
				return idleDmon + "\n" + marker + "0\n", "", 0
			}
			return idleDmon + "\n" + activeDmon + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			return "0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" + marker + "0\n", "", 0
		case strings.Contains(code, "can_device_access_peer"):
			return `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n", "", 0
		case strings.Contains(script, "bench-suite"):
			return benchSuiteUsedMarker + "\n" + `{"cold":{"ms":100,"ttft_ms":25,"timings":{"prompt_per_second":1656.8,"predicted_per_second":65.69}},"warm":{"ms":80,"ttft_ms":15,"timings":{"predicted_per_second":65.69}},"prefill_smi":"1020, 5000, 69.5, Active\n990, 5000, 70.5, Not Active","decode_smi":"1450, 5000, 52.0, Not Active","tools":[],"soak_ok":0,"soak_http_err":0,"soak_timeout":0}` + "\n" + marker + "0\n", "", 0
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
	if res.GPU == nil {
		t.Fatal("nil GPU artifact")
	}
	if res.Boot == nil || res.Boot.State != "READY" || res.Boot.EngineSource != "kaggle_input" {
		t.Fatalf("expected live boot.json retry to recover READY artifact, got %+v", res.Boot)
	}
	if res.GPU.DmonActive.Samples != 2 || res.GPU.DmonActive.SM.Peak != 90 ||
		res.GPU.DmonOverall.Samples != 4 || res.GPU.DmonOverall.ActiveDutyPct != 50 {
		t.Fatalf("expected post-bench dmon refresh: active=%+v overall=%+v", res.GPU.DmonActive, res.GPU.DmonOverall)
	}
	if !reflect.DeepEqual(res.GPU.StartTempC, []int{45}) {
		t.Fatalf("unexpected start_temp_c: %v", res.GPU.StartTempC)
	}
	if res.GPU.PrefillSMI == nil || res.GPU.PrefillSMI.Samples != 2 || res.GPU.PrefillSMI.SWPowerCapPct != 50 {
		t.Fatalf("unexpected prefill_smi: %+v", res.GPU.PrefillSMI)
	}
	if res.GPU.DecodeSMI == nil || res.GPU.DecodeSMI.Samples != 1 || res.GPU.DecodeSMI.SMClockAvgMHz != 1450 {
		t.Fatalf("unexpected decode_smi: %+v", res.GPU.DecodeSMI)
	}
	mu.Lock()
	reads := dmonReads
	breads := bootReads
	mu.Unlock()
	if reads < 2 {
		t.Fatalf("expected dmon.log read before and after bench, got %d reads", reads)
	}
	if breads != 2 {
		t.Fatalf("expected boot.json transient first-read failure to retry once, got %d reads", breads)
	}
}

func newLiveVerifyMockJWS(t *testing.T, bootJSON, benchJSON string) (*jws.Client, string) {
	t.Helper()
	return newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		script, marker := verifyDecodeShell(code)
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/vram_peak.log"):
			return "11000,11500\n" + marker + "0\n", "", 0
		case strings.Contains(script, "vram_peak.pid") && strings.Contains(script, "kill"):
			return marker + "0\n", "", 0
		case strings.Contains(script, "nohup") && strings.Contains(script, "vram_peak.log"):
			return marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_GPU_"):
			gi := strings.Index(script, "__KGRUN_GPU_")
			pfx := script[gi : gi+strings.Index(script[gi:], "SMI")]
			out := pfx + "SMI\n" +
				"0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" +
				pfx + "CUDA\n" + `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_BOOTLOG_"):
			bi := strings.Index(script, "__KGRUN_BOOTLOG_")
			pfx := script[bi : bi+strings.Index(script[bi:], "BOOT_BEGIN")]
			return pfx + "BOOT_BEGIN\n" + bootJSON + "\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\nengine log\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "bench-suite"):
			return benchSuiteUsedMarker + "\n" + benchJSON + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
}

func TestRunLiveWiresTTFTMSAndProxyDelta(t *testing.T) {
	proxySrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"pong"},"finish_reason":"stop"}]}`))
	}))
	defer proxySrv.Close()

	const (
		coldMS     = 1450.0
		coldTTFTMS = 312.5
		warmMS     = 920.0
		warmTTFTMS = 48.25
	)
	benchJSON := fmt.Sprintf(
		`{"cold":{"ms":%v,"ttft_ms":%v,"timings":{"prompt_per_second":1656.8,"predicted_per_second":65.69}},"warm":{"ms":%v,"ttft_ms":%v,"timings":{"predicted_per_second":65.69}},"tools":[],"soak_ok":105,"soak_oom":0,"soak_hang":0,"soak_http_err":0,"soak_timeout":0}`,
		coldMS, coldTTFTMS, warmMS, warmTTFTMS,
	)
	bootJSON := `{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}`
	client, kid := newLiveVerifyMockJWS(t, bootJSON, benchJSON)

	res, err := Run(context.Background(), RunDeps{
		JWS:        client,
		KernelID:   kid,
		HTTPClient: proxySrv.Client(),
	}, RunOptions{
		ConfigsDir:   filepath.Join("..", "..", "configs"),
		NsysMode:     "off",
		ProxyBaseURL: proxySrv.URL,
	})
	if err != nil {
		t.Fatalf("Run live: %v", err)
	}
	if res.Workload.Metrics.Cold16KTTFTMS != coldTTFTMS {
		t.Fatalf("Cold16KTTFTMS=%v, want %v (must not use total ms=%v)", res.Workload.Metrics.Cold16KTTFTMS, coldTTFTMS, coldMS)
	}
	if res.Workload.Metrics.Warm16KTTFTMS != warmTTFTMS {
		t.Fatalf("Warm16KTTFTMS=%v, want %v (must not use total ms=%v)", res.Workload.Metrics.Warm16KTTFTMS, warmTTFTMS, warmMS)
	}
	pi := res.Workload.Gates.PiE2E
	if !pi.OK {
		t.Fatalf("expected PiE2E OK=true, got %+v", pi)
	}
	wantDelta := round2(pi.WarmMS - warmTTFTMS)
	if pi.ProxyTTFTDeltaMS != wantDelta {
		t.Fatalf("ProxyTTFTDeltaMS=%v, want round2(%v - %v)=%v (not total warm ms=%v)", pi.ProxyTTFTDeltaMS, pi.WarmMS, warmTTFTMS, wantDelta, warmMS)
	}
}

func TestRunLiveRejectsNonPositiveTTFTMS(t *testing.T) {
	bootJSON := `{"state":"READY","stderr_sink":"file"}`
	cases := []struct {
		name      string
		benchJSON string
	}{
		{
			name:      "missing_ttft_ms",
			benchJSON: `{"cold":{"ms":100},"warm":{"ms":80},"tools":[],"soak_ok":105}`,
		},
		{
			name:      "zero_cold_ttft_ms",
			benchJSON: `{"cold":{"ms":100,"ttft_ms":0},"warm":{"ms":80,"ttft_ms":12},"tools":[],"soak_ok":105}`,
		},
		{
			name:      "negative_warm_ttft_ms",
			benchJSON: `{"cold":{"ms":100,"ttft_ms":25},"warm":{"ms":80,"ttft_ms":-1},"tools":[],"soak_ok":105}`,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			client, kid := newLiveVerifyMockJWS(t, bootJSON, tc.benchJSON)
			_, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
				ConfigsDir: filepath.Join("..", "..", "configs"),
				NsysMode:   "off",
			})
			if err == nil || !strings.Contains(err.Error(), "ttft_ms") {
				t.Fatalf("%s: expected non-positive ttft_ms error, got %v", tc.name, err)
			}
		})
	}
}

func TestRunLiveSoakFailsClosedOnBadOrOmittedStderrSink(t *testing.T) {
	fx, _, err := LoadFixture()
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	toolsJSON, err := json.Marshal(passingToolResponses(t, fx))
	if err != nil {
		t.Fatalf("marshal passing tools: %v", err)
	}
	benchJSON := fmt.Sprintf(
		`{"cold":{"ms":100,"ttft_ms":25},"warm":{"ms":80,"ttft_ms":15},"tools":%s,"soak_ok":%d,"soak_oom":0,"soak_hang":0,"soak_http_err":0,"soak_timeout":0}`,
		string(toolsJSON), len(fx.SoakTurns),
	)

	cases := []struct {
		name     string
		bootJSON string
		wantSink string
		wantPass bool
	}{
		{
			name:     "file_sink_passes",
			bootJSON: `{"state":"READY","stderr_sink":"file"}`,
			wantSink: "file",
			wantPass: true,
		},
		{
			name:     "pipe_sink_fails",
			bootJSON: `{"state":"READY","stderr_sink":"pipe"}`,
			wantSink: "pipe",
			wantPass: false,
		},
		{
			name:     "omitted_sink_fails",
			bootJSON: `{"state":"READY"}`,
			wantSink: "",
			wantPass: false,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			client, kid := newLiveVerifyMockJWS(t, tc.bootJSON, benchJSON)
			res, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
				ConfigsDir: filepath.Join("..", "..", "configs"),
				NsysMode:   "off",
			})
			if err != nil {
				t.Fatalf("Run live: %v", err)
			}
			soak := res.Workload.Gates.MultiTurnSoak
			if soak.StderrSink != tc.wantSink {
				t.Fatalf("soak.StderrSink=%q, want %q", soak.StderrSink, tc.wantSink)
			}
			if soak.Pass != tc.wantPass {
				t.Fatalf("soak.Pass=%v, want %v (soak=%+v)", soak.Pass, tc.wantPass, soak)
			}
		})
	}
}

func TestFetchRemoteBootJSONRetriesTransientFailure(t *testing.T) {
	const want = `{"state":"READY","engine_source":"kaggle_input"}`
	cases := []struct {
		name string
		outs []string
		errs []error
	}{
		{name: "jws_error_then_ok", outs: []string{"", want}, errs: []error{fmt.Errorf("transient ws failure"), nil}},
		{name: "empty_then_ok", outs: []string{"\n  \n", want + "\n"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			exec := func(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
				if !strings.Contains(script, "/tmp/kgrun/state/boot.json") {
					t.Fatalf("unexpected boot script: %q", script)
				}
				i := calls
				calls++
				var out string
				if i < len(tc.outs) {
					out = tc.outs[i]
				}
				var err error
				if i < len(tc.errs) {
					err = tc.errs[i]
				}
				return out, err
			}
			got, err := fetchRemoteBootJSONWith(context.Background(), exec, "kern-test")
			if err != nil {
				t.Fatalf("fetchRemoteBootJSONWith: %v", err)
			}
			if got != want || calls != 2 {
				t.Fatalf("got=%q calls=%d, want %q calls=2", got, calls, want)
			}
		})
	}

	calls := 0
	_, err := fetchRemoteBootJSONWith(context.Background(), func(context.Context, string, string, time.Duration) (string, error) {
		calls++
		return "", fmt.Errorf("ws down")
	}, "kern-test")
	if err == nil || calls != 2 {
		t.Fatalf("expected error after 2 failed boot reads, err=%v calls=%d", err, calls)
	}
}

func TestFetchRemoteBootAndLogSingleCall(t *testing.T) {
	calls := 0
	exec := func(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
		calls++
		bi := strings.Index(script, "__KGRUN_BOOTLOG_")
		if bi < 0 || !strings.Contains(script, "/tmp/kgrun/state/boot.json") || !strings.Contains(script, "/tmp/kgrun/state/engine.stdout.log") {
			t.Fatalf("expected batched boot+log script, got: %q", script)
		}
		pfx := script[bi : bi+strings.Index(script[bi:], "BOOT_BEGIN")]
		return pfx + "BOOT_BEGIN\n" + `{"state":"READY"}` + "\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\nstdout tail\n" + pfx + "LOG_END\n", nil
	}
	bootRaw, logTail, err := fetchRemoteBootAndLogWith(context.Background(), exec, "kern-test")
	if err != nil {
		t.Fatalf("fetchRemoteBootAndLogWith: %v", err)
	}
	if calls != 1 || bootRaw != `{"state":"READY"}` || strings.TrimSpace(logTail) != "stdout tail" {
		t.Fatalf("calls=%d boot=%q log=%q", calls, bootRaw, logTail)
	}
}
