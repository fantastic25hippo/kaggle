package qualify

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net"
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
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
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
		case strings.Contains(script, "__KGRUN_POSTBENCH_"):
			mu.Lock()
			dmonReads++
			mu.Unlock()
			pi := strings.Index(script, "__KGRUN_POSTBENCH_")
			pfx := script[pi : pi+strings.Index(script[pi:], "VRAM")]
			out := pfx + "VRAM\n11000,11500\n" +
				pfx + "DMON\n" + idleDmon + "\n" + activeDmon + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "bench-suite"):
			return benchSuiteUsedMarker + "\n" + `{"cold":{"ms":1,"timings":{"prompt_per_second":1656.8,"predicted_per_second":65.69}},"warm":{"ms":1,"timings":{"predicted_per_second":65.69}},"prefill_smi":"1020, 5000, 69.5, Active\n990, 5000, 70.5, Not Active","decode_smi":"1450, 5000, 52.0, Not Active","tools":[],"soak_ok":0,"soak_http_err":0,"soak_timeout":0}` + "\n" + marker + "0\n", "", 0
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
			return benchSuiteUsedMarker + "\n" + `{"cold":{"ms":1,"timings":{"prompt_per_second":1656.8,"predicted_per_second":65.69}},"warm":{"ms":1,"timings":{"predicted_per_second":65.69}},"prefill_smi":"1020, 5000, 69.5, Active\n990, 5000, 70.5, Not Active","decode_smi":"1450, 5000, 52.0, Not Active","tools":[],"soak_ok":0,"soak_http_err":0,"soak_timeout":0}` + "\n" + marker + "0\n", "", 0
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

func verifyTestWSAccept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func readVerifyTestClientFrame(br *bufio.Reader) ([]byte, error) {
	var h [2]byte
	if _, err := io.ReadFull(br, h[:]); err != nil {
		return nil, err
	}
	op := h[0] & 0x0f
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		var ext [2]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(ext[:]))
	} else if ln == 127 {
		var ext [8]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return nil, err
		}
		ln = binary.BigEndian.Uint64(ext[:])
	}
	var mask [4]byte
	if masked {
		if _, err := io.ReadFull(br, mask[:]); err != nil {
			return nil, err
		}
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= mask[i%4]
		}
	}
	if op == 0x8 {
		return nil, io.EOF
	}
	return d, nil
}

func writeVerifyTestServerFrame(conn net.Conn, v any) {
	b, _ := json.Marshal(v)
	hdr := []byte{0x81}
	switch {
	case len(b) <= 125:
		hdr = append(hdr, byte(len(b)))
	case len(b) <= 65535:
		hdr = append(hdr, 126, byte(len(b)>>8), byte(len(b)))
	default:
		hdr = append(hdr, 127, 0, 0, 0, 0, byte(len(b)>>24), byte(len(b)>>16), byte(len(b)>>8), byte(len(b)))
	}
	_, _ = conn.Write(append(hdr, b...))
}

func verifyDecodeShell(code string) (script, marker string) {
	if i := strings.Index(code, "b64decode('"); i >= 0 {
		rest := code[i+len("b64decode('"):]
		if j := strings.IndexByte(rest, '\''); j >= 0 {
			if raw, err := base64.StdEncoding.DecodeString(rest[:j]); err == nil {
				script = string(raw)
			}
		}
	}
	if i := strings.Index(code, "__KGRUN_EXIT_"); i >= 0 {
		rest := code[i:]
		if j := strings.IndexByte(rest, ':'); j >= 0 {
			marker = rest[:j+1]
		}
	}
	return script, marker
}

func newVerifyTestJWS(t *testing.T, fn func(code string) (string, string, time.Duration)) (*jws.Client, string) {
	t.Helper()
	const (
		jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
		kid = "kern-verify-test"
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/api/kernels/"+kid+"/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		hj, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "no hijack", http.StatusInternalServerError)
			return
		}
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + verifyTestWSAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
		_ = rw.Flush()
		for {
			raw, err := readVerifyTestClientFrame(rw.Reader)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID   string `json:"msg_id"`
					MsgType string `json:"msg_type"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
			}
			if json.Unmarshal(raw, &req) != nil || req.Header.MsgType != "execute_request" {
				continue
			}
			stdout, stderr, delay := fn(req.Content.Code)
			if delay > 0 {
				time.Sleep(delay)
			}
			if stdout != "" {
				writeVerifyTestServerFrame(conn, map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stdout", "text": stdout},
				})
			}
			if stderr != "" {
				writeVerifyTestServerFrame(conn, map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stderr", "text": stderr},
				})
			}
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "shell",
				"header":        map[string]any{"msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"status": "ok"},
			})
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "status"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
		}
	}))
	t.Cleanup(srv.Close)
	sec, err := secreturl.Parse(srv.URL + "/k/12345678/" + jwe + "/proxy")
	if err != nil {
		t.Fatalf("parse fake secret URL: %v", err)
	}
	return jws.New(sec, sec.HTTPClient(nil, 10*time.Second)), kid
}
