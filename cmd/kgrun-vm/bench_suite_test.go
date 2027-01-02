package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

type benchMock struct {
	soakStatus  int
	soakDelay   time.Duration
	alwaysFail  bool
	plainJSON   bool
	soakCalls   atomic.Int32
	coldTemp    float64
	sawStream   atomic.Int32
	sawCacheLow atomic.Int32
}

func sseWrite(t *testing.T, w http.ResponseWriter, chunks ...string) {
	t.Helper()
	w.Header().Set("Content-Type", "text/event-stream")
	fl, _ := w.(http.Flusher)
	for _, c := range chunks {
		fmt.Fprintf(w, "data: %s\n\n", c)
		if fl != nil {
			fl.Flush()
		}
	}
	fmt.Fprint(w, "data: [DONE]\n\n")
	if fl != nil {
		fl.Flush()
	}
}

func (m *benchMock) handler(t *testing.T) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.NotFound(w, r)
			return
		}
		var req map[string]any
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "bad json", http.StatusBadRequest)
			return
		}
		if req["stream"] == true {
			m.sawStream.Add(1)
		}
		if m.alwaysFail {
			http.Error(w, "boom", http.StatusInternalServerError)
			return
		}
		maxTok, _ := req["max_tokens"].(float64)
		if m.plainJSON && maxTok == 32 {
			w.Header().Set("Content-Type", "application/json")
			pps := 42.5
			if req["cache_prompt"] == true {
				pps = 43.5
			}
			fmt.Fprintf(w, `{"choices":[{"message":{"content":"plain"},"finish_reason":"stop"}],"timings":{"predicted_per_second":%v,"prompt_per_second":100}}`, pps)
			return
		}
		switch {
		case maxTok == 32 && req["cache_prompt"] == false:
			time.Sleep(25 * time.Millisecond)
			sseWrite(t, w,
				`{"choices":[{"delta":{"content":"Hello"}}]}`,
				`{"choices":[{"delta":{"content":" world"}}]}`,
				`{"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"predicted_per_second":42.5,"prompt_per_second":100},"usage":{"completion_tokens":17}}`,
			)
		case maxTok == 32 && req["cache_prompt"] == true:
			m.sawCacheLow.Add(1)
			sseWrite(t, w,
				`{"choices":[{"delta":{"content":"warm!"}}]}`,
				`{"choices":[{"delta":{},"finish_reason":"stop"}],"timings":{"predicted_per_second":43.5},"usage":{"completion_tokens":9}}`,
			)
		case req["tools"] != nil:
			sseWrite(t, w,
				`{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"get_","arguments":""}}]}}]}`,
				`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"weather","arguments":"{\"ci"}}]}}]}`,
				`{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"ty\":\"X\"}"}}]}}]}`,
				`{"choices":[{"delta":{"tool_calls":[{"index":1,"id":"call_2","function":{"name":"get_time","arguments":"{}"}}]}}]}`,
				`{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}`,
			)
		case maxTok == 64:
			m.soakCalls.Add(1)
			if m.soakDelay > 0 {
				time.Sleep(m.soakDelay)
			}
			if m.soakStatus != 0 {
				http.Error(w, "soak boom", m.soakStatus)
				return
			}
			sseWrite(t, w,
				`{"choices":[{"delta":{"content":"reply"}}]}`,
				`{"choices":[{"delta":{},"finish_reason":"stop"}]}`,
			)
		default:
			http.Error(w, "unexpected payload", http.StatusBadRequest)
		}
	}
}

func fakeSMIStarter(counter *atomic.Int32) smiStarter {
	return func() (func() string, error) {
		n := counter.Add(1)
		return func() string {
			return fmt.Sprintf("SMI-SAMPLE-%d\n1020, 5000, 69.5, Active\n", n)
		}, nil
	}
}

func testBenchConfig() benchConfig {
	return benchConfig{
		ColdPrompt: "cold prompt",
		ToolCases:  []benchToolCaseIn{{Prompt: "weather in X?", Tools: []json.RawMessage{json.RawMessage(`{"type":"function","function":{"name":"get_weather"}}`)}}},
		SoakTurns:  []string{"turn-1", "turn-2"},
	}
}

func TestBenchSuiteFullRun(t *testing.T) {
	mock := &benchMock{}
	srv := httptest.NewServer(mock.handler(t))
	defer srv.Close()
	var smiStarts atomic.Int32
	runner := newBenchRunner(srv.URL)
	runner.startSMI = fakeSMIStarter(&smiStarts)
	res, err := runner.runBenchSuiteWith(context.Background(), testBenchConfig())
	if err != nil {
		t.Fatalf("runBenchSuiteWith: %v", err)
	}
	if res.Cold.MS <= 0 || res.Cold.TTFTMS <= 0 || res.Cold.TokS != 42.5 {
		t.Fatalf("cold phase wrong: %+v", res.Cold)
	}
	if res.Cold.Timings["prompt_per_second"] != 100 {
		t.Fatalf("cold timings wrong: %+v", res.Cold.Timings)
	}
	if res.Warm.TokS != 43.5 || res.Warm.TTFTMS <= 0 {
		t.Fatalf("warm phase wrong: %+v", res.Warm)
	}
	if !strings.Contains(res.PrefillSMI, "SMI-SAMPLE-1") || !strings.Contains(res.DecodeSMI, "SMI-SAMPLE-2") {
		t.Fatalf("smi brackets wrong: prefill=%q decode=%q starts=%d", res.PrefillSMI, res.DecodeSMI, smiStarts.Load())
	}
	if smiStarts.Load() != 2 {
		t.Fatalf("smi must bracket exactly cold+warm, starts=%d", smiStarts.Load())
	}
	if len(res.Tools) != 1 || res.Tools[0].FinishReason != "tool_calls" {
		t.Fatalf("tools wrong: %+v", res.Tools)
	}
	got := res.Tools[0].ToolCalls
	if len(got) != 2 || got[0].Name != "get_weather" || got[0].Arguments != `{"city":"X"}` || got[1].Name != "get_time" {
		t.Fatalf("assembled tool calls wrong: %+v", got)
	}
	if res.SoakOK != 2 || res.SoakHTTPErr != 0 || res.SoakTimeout != 0 {
		t.Fatalf("soak counters wrong: ok=%d http=%d timeout=%d", res.SoakOK, res.SoakHTTPErr, res.SoakTimeout)
	}
	if mock.sawStream.Load() < 5 {
		t.Fatalf("expected >=5 streaming requests, saw %d", mock.sawStream.Load())
	}
}

func TestBenchSuiteCLIStdinAndConfigFile(t *testing.T) {
	mock := &benchMock{}
	srv := httptest.NewServer(mock.handler(t))
	defer srv.Close()
	cfgJSON := `{"cold_prompt":"cold","tool_cases":[],"soak_turns":["only-turn"]}`

	var out, errb strings.Builder
	code := runBenchSuite([]string{"--base-url", srv.URL}, strings.NewReader(cfgJSON), &out, &errb)
	if code != 0 {
		t.Fatalf("stdin CLI exit=%d stderr=%s", code, errb.String())
	}
	var res benchResult
	if err := json.Unmarshal([]byte(out.String()), &res); err != nil {
		t.Fatalf("stdout JSON: %v (%q)", err, out.String())
	}
	if res.Cold.TokS != 42.5 || res.SoakOK != 1 || len(res.Tools) != 0 {
		t.Fatalf("stdin result wrong: %+v", res)
	}

	cfgPath := filepath.Join(t.TempDir(), "cfg.json")
	if err := os.WriteFile(cfgPath, []byte(cfgJSON), 0o644); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	errb.Reset()
	code = runBenchSuite([]string{"--config", cfgPath, "--base-url=" + srv.URL}, strings.NewReader(""), &out, &errb)
	if code != 0 {
		t.Fatalf("--config CLI exit=%d stderr=%s", code, errb.String())
	}
	if err := json.Unmarshal([]byte(out.String()), &res); err != nil || res.Warm.TokS != 43.5 {
		t.Fatalf("--config result wrong: %v %+v", err, res)
	}

	// Invalid config JSON -> usage-style exit 2.
	out.Reset()
	if code := runBenchSuite([]string{"--base-url", srv.URL}, strings.NewReader("{nope"), &out, &errb); code != 2 {
		t.Fatalf("bad config exit=%d, want 2", code)
	}
}

func TestBenchSuiteSoakErrors(t *testing.T) {
	// HTTP 500 on soak turns -> soak_http_err, history popped, suite continues.
	mock := &benchMock{soakStatus: http.StatusInternalServerError}
	srv := httptest.NewServer(mock.handler(t))
	defer srv.Close()
	runner := newBenchRunner(srv.URL)
	runner.startSMI = fakeSMIStarter(&atomic.Int32{})
	res, err := runner.runBenchSuiteWith(context.Background(), testBenchConfig())
	if err != nil {
		t.Fatalf("soak-http suite: %v", err)
	}
	if res.SoakOK != 0 || res.SoakHTTPErr != 2 || res.SoakTimeout != 0 {
		t.Fatalf("soak http counters: %+v", res)
	}

	// Slow soak handler past client timeout -> soak_timeout.
	mock2 := &benchMock{soakDelay: 400 * time.Millisecond}
	srv2 := httptest.NewServer(mock2.handler(t))
	defer srv2.Close()
	runner2 := newBenchRunner(srv2.URL)
	runner2.startSMI = fakeSMIStarter(&atomic.Int32{})
	runner2.timeout = 60 * time.Millisecond
	res2, err := runner2.runBenchSuiteWith(context.Background(), testBenchConfig())
	if err != nil {
		t.Fatalf("soak-timeout suite: %v", err)
	}
	if res2.SoakOK != 0 || res2.SoakTimeout != 2 || res2.SoakHTTPErr != 0 {
		t.Fatalf("soak timeout counters: %+v", res2)
	}
}

func TestBenchSuiteColdFailureFatal(t *testing.T) {
	mock := &benchMock{alwaysFail: true}
	srv := httptest.NewServer(mock.handler(t))
	defer srv.Close()
	runner := newBenchRunner(srv.URL)
	runner.startSMI = fakeSMIStarter(&atomic.Int32{})
	if _, err := runner.runBenchSuiteWith(context.Background(), testBenchConfig()); err == nil {
		t.Fatal("cold HTTP 500 must be fatal")
	}
	var out, errb strings.Builder
	code := runBenchSuite([]string{"--base-url", srv.URL}, strings.NewReader(`{"cold_prompt":"x"}`), &out, &errb)
	if code != 1 {
		t.Fatalf("CLI cold failure exit=%d, want 1 (stderr=%s)", code, errb.String())
	}
}

func TestBenchSMIArgsMatchPythonQuery(t *testing.T) {
	// collect.ParseSMIWindow expects exactly this 4-column output.
	want := "nvidia-smi --query-gpu=clocks.current.sm,clocks.current.memory,power.draw,clocks_event_reasons.sw_power_cap --format=csv,noheader,nounits -lms 250"
	if got := strings.Join(benchSMIArgs, " "); got != want {
		t.Fatalf("benchSMIArgs = %q, want %q", got, want)
	}
}

func TestBenchSuitePlainJSONFallback(t *testing.T) {
	mock := &benchMock{plainJSON: true}
	srv := httptest.NewServer(mock.handler(t))
	defer srv.Close()
	runner := newBenchRunner(srv.URL)
	runner.startSMI = fakeSMIStarter(&atomic.Int32{})
	cfg := testBenchConfig()
	cfg.ToolCases = nil
	cfg.SoakTurns = nil
	res, err := runner.runBenchSuiteWith(context.Background(), cfg)
	if err != nil {
		t.Fatalf("plain JSON suite: %v", err)
	}
	if res.Cold.TokS != 42.5 || res.Warm.TokS != 43.5 {
		t.Fatalf("plain JSON tok/s wrong: cold=%+v warm=%+v", res.Cold, res.Warm)
	}
}

func TestBenchSuiteOnVMVRAMNsysAndDmon(t *testing.T) {
	mock := &benchMock{plainJSON: true}
	srv := httptest.NewServer(mock.handler(t))
	defer srv.Close()
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "nsys_gpu_trace.csv")
	apiPath := filepath.Join(dir, "nsys_api_sum.csv")
	memPath := filepath.Join(dir, "nsys_mem_size.csv")
	dmonPath := filepath.Join(dir, "dmon.log")
	if err := os.WriteFile(tracePath, []byte("Start (ns),Duration (ns),Device Id,Memory Op,Name\n0,100,0,,gemm_allreduce\n50,100,1,,gemm_compute\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(apiPath, []byte("Time (%),Total Time (ns),Num Calls,Name\n50,500,10,cudaEventSynchronize\n30,300,64,cudaGraphLaunch\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(memPath, []byte("Operation,Total (MB)\n[CUDA memcpy HtoD],8\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(dmonPath, []byte("    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140\n"), 0o644); err != nil {
		t.Fatal(err)
	}

	runner := newBenchRunner(srv.URL)
	runner.startSMI = fakeSMIStarter(&atomic.Int32{})
	runner.gpuQueryFn = func() map[int]gpuRow {
		return map[int]gpuRow{
			0: {UsedMiB: 11200, TotalMiB: 15360},
			1: {UsedMiB: 11800, TotalMiB: 15360},
		}
	}
	cfg := benchConfig{
		ColdPrompt:      "cold",
		SampleVRAM:      true,
		CollectNsys:     true,
		NsysTracePath:   tracePath,
		NsysAPIPath:     apiPath,
		NsysMemPath:     memPath,
		NsysDecodeSteps: 32,
		DmonLogPath:     dmonPath,
	}
	res, err := runner.runBenchSuiteWith(context.Background(), cfg)
	if err != nil {
		t.Fatalf("runBenchSuiteWith: %v", err)
	}
	if len(res.PeakVRAMPerGPUMiB) != 2 || res.PeakVRAMPerGPUMiB[0] != 11200 || res.PeakVRAMPerGPUMiB[1] != 11800 {
		t.Fatalf("PeakVRAMPerGPUMiB=%v want [11200 11800]", res.PeakVRAMPerGPUMiB)
	}
	if res.Nsys == nil || !res.Nsys.Available || res.Nsys.EventSyncCalls != 10 || res.Nsys.GraphLaunchCalls != 64 || res.Nsys.MicroGraphsPerStep != 2 {
		t.Fatalf("Nsys=%+v", res.Nsys)
	}
	if res.Nsys.MemSizeBytes["[CUDA memcpy HtoD]"] != 8*1024*1024 {
		t.Fatalf("MemSizeBytes=%v", res.Nsys.MemSizeBytes)
	}
	if !strings.Contains(res.DmonLog, "1470") {
		t.Fatalf("DmonLog=%q", res.DmonLog)
	}
}
