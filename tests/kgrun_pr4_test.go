package tests

import (
	"bytes"
	"compress/gzip"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func TestKgrunPR4VerifyDryRun(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	root := repoRoot(t)
	outDir := t.TempDir()
	cfgDir := filepath.Join(root, "configs")

	if _, err := os.Stat(filepath.Join(root, "kaggle", "profile.sh")); !os.IsNotExist(err) {
		t.Fatalf("kaggle/profile.sh must be deleted")
	}

	out, errOut, ec := runKgrunCmd(bin, "", "", "qualify", "--dry-run", "--configs-dir", cfgDir, "--out", outDir)
	if ec != 0 {
		t.Fatalf("qualify --dry-run failed ec=%d out=%q err=%q", ec, out, errOut)
	}

	// Verify pinned fixture_sha256 in configs/suites/interactive-coding.json matches embedded fixture.
	_, fxSHA, err := qualify.LoadFixture()
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	suiteRaw, err := os.ReadFile(filepath.Join(cfgDir, "suites", "interactive-coding.json"))
	if err != nil {
		t.Fatalf("read suite: %v", err)
	}
	var suiteObj struct {
		FixtureSHA256 string `json:"fixture_sha256"`
	}
	if err := json.Unmarshal(suiteRaw, &suiteObj); err != nil {
		t.Fatalf("decode suite: %v", err)
	}
	if suiteObj.FixtureSHA256 != fxSHA {
		t.Fatalf("suite fixture_sha256=%s, embedded=%s", suiteObj.FixtureSHA256, fxSHA)
	}

	// Check all 3 schema v2 artifacts written to outDir.
	for _, name := range []string{"boot.json", "gpu.json", "workload.json"} {
		raw, err := os.ReadFile(filepath.Join(outDir, name))
		if err != nil {
			t.Fatalf("missing artifact %s: %v", name, err)
		}
		var hdr struct {
			SchemaVersion int    `json:"schema_version"`
			FixtureSHA256 string `json:"fixture_sha256"`
			DryRun        bool   `json:"dry_run"`
		}
		if err := json.Unmarshal(raw, &hdr); err != nil {
			t.Fatalf("invalid json in %s: %v", name, err)
		}
		if hdr.SchemaVersion != 2 {
			t.Fatalf("%s schema_version=%d, want 2", name, hdr.SchemaVersion)
		}
		if name == "workload.json" && (!hdr.DryRun || hdr.FixtureSHA256 != fxSHA) {
			t.Fatalf("workload.json dry_run=%t fixture_sha256=%s (want true, %s)", hdr.DryRun, hdr.FixtureSHA256, fxSHA)
		}
	}

	// Reject non-loopback --proxy-url.
	_, errOut, ec = runKgrunCmd(bin, "", "", "verify", "--dry-run", "--proxy-url", "https://example.invalid")
	if ec == 0 {
		t.Fatalf("expected non-loopback --proxy-url rejected, got ec=0")
	}
}

func TestKgrunPR4VerifyFakeE2E(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	cfgDir, _ := writePR3TestConfigs(t)
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")
	outDir := t.TempDir()

	bundle, err := config.Load(cfgDir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("load configs: %v", err)
	}
	livePlan, err := plan.Compile(bundle, plan.Request{ModelID: "model-alpha", LiveP2P: true})
	if err != nil {
		t.Fatalf("compile live plan: %v", err)
	}
	livePlanSHA := livePlan.PlanSHA256

	fx, _, err := qualify.LoadFixture()
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	// Build exact passing tool_calls output matching all fixture cases.
	toolsResp := make([]map[string]any, 0, len(fx.ToolCases))
	for _, tc := range fx.ToolCases {
		argsJSON, _ := json.Marshal(tc.RequiredArgs)
		toolsResp = append(toolsResp, map[string]any{
			"finish_reason": tc.ExpectedFinishReason,
			"tool_calls":    []map[string]any{{"name": tc.ExpectedTool, "arguments": string(argsJSON)}},
		})
	}
	localBenchJSON, _ := json.Marshal(map[string]any{
		"cold":          map[string]any{"ms": 120.0, "timings": map[string]any{"prompt_per_second": 1800.0, "predicted_per_second": 75.0, "cache_n": 0, "prompt_n": 16000}},
		"warm":          map[string]any{"ms": 40.0, "timings": map[string]any{"prompt_per_second": 1200.0, "predicted_per_second": 80.0, "cache_n": 15900, "prompt_n": 100}},
		"tools":         toolsResp,
		"soak_ok":       len(fx.SoakTurns),
		"soak_http_err": 0,
		"soak_timeout":  0,
	})

	nsysTraceCSV := strings.Join([]string{
		"Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),Bytes (MB),Throughput (MBps),SrcMemKd,DstMemKd,Device,Ctx,Strm,Name",
		"0,1000000,1,1,1,1,1,1,1,32,0,0,0,0,,,0,1,7,mul_mat_q",
		"200000,1000000,2,1,1,1,1,1,1,32,0,0,0,0,,,1,1,8,mul_mat_q",
		"1200000,100000,3,1,1,1,1,1,1,32,0,0,0,0,,,0,1,7,allreduce_nccl",
		"1300000,50000,4,1,1,1,1,1,1,0,0,0,1,20,Pageable,Device,0,1,7,[CUDA memcpy HtoD]",
		"1350000,40000,5,1,1,1,1,1,1,0,0,0,1,25,Device,Pageable,0,1,7,[CUDA memcpy DtoH]",
		"1390000,30000,6,1,1,1,1,1,1,0,0,0,1,30,Device,Device,0,1,7,[CUDA memcpy DtoD]",
	}, "\n")
	nsysAPICSV := "Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name\n" +
		"50.0,1000000,40,25000,25000,20000,30000,0,cudaEventSynchronize\n" +
		"50.0,1000000,10,100000,100000,90000,110000,0,cudaGraphLaunch\n"
	nsysMemCSV := "Operation,Total (KB)\n[CUDA memcpy HtoD],1024\n[CUDA memcpy DtoD],512\n"
	gzipB64 := func(raw string) string {
		var buf bytes.Buffer
		zw := gzip.NewWriter(&buf)
		_, _ = zw.Write([]byte(raw))
		_ = zw.Close()
		return base64.URLEncoding.EncodeToString(buf.Bytes())
	}
	nsysB64 := map[string]string{
		"nsys_gpu_trace.csv": gzipB64(nsysTraceCSV + "\n"),
		"nsys_api_sum.csv":   gzipB64(nsysAPICSV),
		"nsys_mem_size.csv":  gzipB64(nsysMemCSV),
	}
	var nsysMu sync.Mutex
	nsysBatches := 0
	dmonRaw := strings.Join([]string{
		"# gpu   pwr gtemp mtemp    sm   mem   enc   dec   jpg   ofa  mclk  pclk rxpci txpci",
		"# Idx     W     C     C     %     %     %     %     %     %   MHz   MHz  MB/s  MB/s",
		"    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140",
		"    1    68    66     -    80    59     0     0     0     0  5000  1500   100   160",
	}, "\n")

	fakeProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl, _ := w.(http.Flusher)
		_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n")
		if fl != nil {
			fl.Flush()
		}
		time.Sleep(5 * time.Millisecond)
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer fakeProxy.Close()

	var mu sync.Mutex
	samplerStarts, samplerStops := 0, 0
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_NSYS_"):
			ni := strings.Index(script, "__KGRUN_NSYS_")
			pfx := script[ni : ni+strings.Index(script[ni:], "TRACE")]
			nsysMu.Lock()
			nsysBatches++
			nsysMu.Unlock()
			out := pfx + "TRACE\nNSYS_GZ_B64_INLINE:" + nsysB64["nsys_gpu_trace.csv"] + "\n" +
				pfx + "API\nNSYS_GZ_B64_INLINE:" + nsysB64["nsys_api_sum.csv"] + "\n" +
				pfx + "MEM\nNSYS_GZ_B64_INLINE:" + nsysB64["nsys_mem_size.csv"] + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_POSTBENCH_"):
			mu.Lock()
			samplerStops++
			mu.Unlock()
			pi := strings.Index(script, "__KGRUN_POSTBENCH_")
			pfx := script[pi : pi+strings.Index(script[pi:], "VRAM")]
			out := pfx + "VRAM\n11000,11500\n12500,12400\n12300,12600\n" +
				pfx + "DMON\n" + dmonRaw + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "bench-suite"):
			if strings.Contains(script, "nohup") && strings.Contains(script, "vram_peak.log") {
				mu.Lock()
				samplerStarts++
				mu.Unlock()
			}
			return "__KGRUN_BENCH_SUITE_USED__\n" + string(localBenchJSON) + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/vram_peak.log"):
			return "11000,11500\n12500,12400\n12300,12600\n" + marker + "0\n", "", 0
		case strings.Contains(script, "vram_peak.pid") && strings.Contains(script, "kill"):
			mu.Lock()
			samplerStops++
			mu.Unlock()
			return marker + "0\n", "", 0
		case strings.Contains(script, "nohup") && strings.Contains(script, "vram_peak.log"):
			mu.Lock()
			samplerStarts++
			mu.Unlock()
			return marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_GPU_"):
			gi := strings.Index(script, "__KGRUN_GPU_")
			pfx := script[gi : gi+strings.Index(script[gi:], "SMI")]
			out := pfx + "SMI\n" +
				"0, Tesla T4, 580.178.04, 00000000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" +
				pfx + "CUDA\n" + `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864,"cuda_pinned_max_mib":128}` + "\n" +
				pfx + "DMON\n" + dmonRaw + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_BOOTLOG_"):
			bi := strings.Index(script, "__KGRUN_BOOTLOG_")
			pfx := script[bi : bi+strings.Index(script[bi:], "BOOT_BEGIN")]
			bootBody := `{"state":"READY","plan_sha256":"` + livePlanSHA + `","hardware_id":"hw-test","engine_id":"eng-test","engine_version":"v1","model_id":"model-alpha","engine_source":"kaggle_input","model_source":"kaggle_input","verify_mode":"fast_size_magic","stderr_sink":"file","vram_pre_mib":[0,0],"vram_post_mib":[12000,12000],"timings_ms":{"probe":100,"stage":200,"launch_to_ready":300,"total":600}}`
			logBody := "llama_model_loader: flash_attn enabled\nCUDA graph enabled\nsplit_mode = layer\ntype_k = f16"
			return pfx + "BOOT_BEGIN\n" + bootBody + "\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\n" + logBody + "\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "/tmp/kgrun/state/dmon.log"):
			return dmonRaw + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})

	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}

	out, errOut, ec := runKgrunCmd(bin, urlFile, "", "verify",
		"--configs-dir", cfgDir,
		"--model", "model-alpha",
		"--nsys", "on",
		"--out", outDir,
		"--proxy-url", fakeProxy.URL,
	)
	if ec != 0 {
		t.Fatalf("verify fake e2e failed ec=%d out=%q err=%q", ec, out, errOut)
	}
	assertNoLeak(t, "verify e2e", out+errOut)

	wlRaw, err := os.ReadFile(filepath.Join(outDir, "workload.json"))
	if err != nil {
		t.Fatalf("read workload.json: %v", err)
	}
	var wl qualify.WorkloadArtifact
	if err := json.Unmarshal(wlRaw, &wl); err != nil {
		t.Fatalf("decode workload.json: %v", err)
	}
	if !wl.Gates.OverallPass {
		t.Fatalf("expected OverallPass=true, got gates=%+v", wl.Gates)
	}
	if wl.Gates.ToolCallParity.Passed != len(fx.ToolCases) {
		t.Fatalf("tool parity=%d/%d", wl.Gates.ToolCallParity.Passed, len(fx.ToolCases))
	}
	if wl.Gates.ToolCallParity.Total != len(fx.ToolCases) || len(wl.Gates.ToolCallParity.Failures) != 0 {
		t.Fatalf("unexpected tool parity diagnostics: %+v", wl.Gates.ToolCallParity)
	}
	if strings.Contains(string(wlRaw), `"failures"`) {
		t.Fatalf("passing workload.json must omit tool parity failures diagnostics")
	}
	if wl.Gates.MultiTurnSoak.Passed != len(fx.SoakTurns) || wl.Gates.MultiTurnSoak.StderrSink != "file" {
		t.Fatalf("soak=%+v", wl.Gates.MultiTurnSoak)
	}
	if wl.Nsys == nil || !wl.Nsys.Available || wl.Nsys.HTODNS != 50000 || wl.Nsys.DTOHNS != 40000 || wl.Nsys.DTODNS != 30000 {
		t.Fatalf("unexpected nsys summary: %+v", wl.Nsys)
	}
	if wl.Nsys.ComputeOverlapPct <= 0 {
		t.Fatalf("expected positive compute_overlap_pct, got %+v", wl.Nsys)
	}
	if wl.Nsys.EventSyncCalls != 40 || wl.Nsys.GraphLaunchCalls != 10 {
		t.Fatalf("unexpected nsys api summary: %+v", wl.Nsys)
	}
	if wl.Nsys.MemSizeBytes["[CUDA memcpy HtoD]"] != 1024*1024 || wl.Nsys.MemSizeBytes["[CUDA memcpy DtoD]"] != 512*1024 {
		t.Fatalf("unexpected nsys mem_size_bytes: %+v", wl.Nsys.MemSizeBytes)
	}
	nsysMu.Lock()
	batches := nsysBatches
	nsysMu.Unlock()
	if batches != 1 {
		t.Fatalf("expected 1 batched inline nsys transfer for trace/api/mem, got %d", batches)
	}
	if wl.Metrics.Cold16KTGTokS != 75.0 {
		t.Fatalf("cold_16k_tg_tok_s=%v, want 75", wl.Metrics.Cold16KTGTokS)
	}
	if len(wl.Metrics.PeakVRAMPerGPUMiB) != 2 || wl.Metrics.PeakVRAMPerGPUMiB[0] != 12500 || wl.Metrics.PeakVRAMPerGPUMiB[1] != 12600 {
		t.Fatalf("peak_vram_per_gpu_mib=%v, want [12500 12600]", wl.Metrics.PeakVRAMPerGPUMiB)
	}
	if wl.Gates.VRAMHeadroom.PeakMiB != 12600 || !wl.Gates.VRAMHeadroom.SafetyOK {
		t.Fatalf("unexpected VRAM headroom gate: %+v", wl.Gates.VRAMHeadroom)
	}
	if wl.PlanSHA256 != livePlanSHA {
		t.Fatalf("workload plan_sha256=%s, want live plan %s", wl.PlanSHA256, livePlanSHA)
	}

	bootRaw, err := os.ReadFile(filepath.Join(outDir, "boot.json"))
	if err != nil {
		t.Fatalf("read boot.json: %v", err)
	}
	var boot collect.BootArtifact
	if err := json.Unmarshal(bootRaw, &boot); err != nil {
		t.Fatalf("decode boot.json: %v", err)
	}
	if boot.State != "READY" || boot.EngineSource != "kaggle_input" || boot.ModelSource != "kaggle_input" || boot.StderrSink != "file" {
		t.Fatalf("unexpected live boot artifact: %+v", boot)
	}
	if boot.PlanSHA256 != livePlanSHA || boot.TimingsMS["total"] != 600 || boot.TimingsMS["launch_to_ready"] != 300 {
		t.Fatalf("unexpected live boot plan/timings: %+v", boot)
	}
	if boot.LogHints["cuda_graphs"] != true || boot.LogHints["split_mode"] != "layer" || boot.LogHints["kv_type"] != "f16" {
		t.Fatalf("unexpected live boot log_hints: %+v", boot.LogHints)
	}
	hasEnvKey := false
	for _, k := range boot.ResolvedEnvKeys {
		if k == "CUDA_VISIBLE_DEVICES" {
			hasEnvKey = true
		}
	}
	if !hasEnvKey {
		t.Fatalf("expected resolved_env_keys to contain CUDA_VISIBLE_DEVICES, got %v", boot.ResolvedEnvKeys)
	}
	if strings.Contains(string(bootRaw), `"CUDA_VISIBLE_DEVICES":"0,1"`) {
		t.Fatalf("boot.json must store env keys only, not env values")
	}

	gpuRaw, err := os.ReadFile(filepath.Join(outDir, "gpu.json"))
	if err != nil {
		t.Fatalf("read gpu.json: %v", err)
	}
	var gpu collect.GPUArtifact
	if err := json.Unmarshal(gpuRaw, &gpu); err != nil {
		t.Fatalf("decode gpu.json: %v", err)
	}
	if gpu.PlanSHA256 != livePlanSHA {
		t.Fatalf("gpu plan_sha256=%s, want live plan %s", gpu.PlanSHA256, livePlanSHA)
	}
	if gpu.DmonOverall.Samples != 2 || gpu.DmonActive.Samples != 2 || gpu.DmonActive.SM.Peak != 90 {
		t.Fatalf("unexpected live dmon summary: active=%+v overall=%+v", gpu.DmonActive, gpu.DmonOverall)
	}

	mu.Lock()
	starts, stops := samplerStarts, samplerStops
	mu.Unlock()
	if starts == 0 || stops == 0 {
		t.Fatalf("expected VRAM sampler start/stop calls, got starts=%d stops=%d", starts, stops)
	}
}

func TestKgrunPR4VerifyLiveZeroVRAMSamplesFailsAndStopsSampler(t *testing.T) {
	t.Parallel()
	bin := buildKgrunBin(t)
	cfgDir, _ := writePR3TestConfigs(t)
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")
	localBenchJSON := `{"cold":{"ms":1,"timings":{}},"warm":{"ms":1,"timings":{}},"tools":[],"soak_ok":0,"soak_http_err":0,"soak_timeout":0}`

	var mu sync.Mutex
	samplerStarts, samplerStops := 0, 0
	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "__KGRUN_POSTBENCH_"):
			mu.Lock()
			samplerStops++
			mu.Unlock()
			pi := strings.Index(script, "__KGRUN_POSTBENCH_")
			pfx := script[pi : pi+strings.Index(script[pi:], "VRAM")]
			return pfx + "VRAM\n\n" + pfx + "DMON\n\n" + pfx + "END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "bench-suite"):
			if strings.Contains(script, "nohup") && strings.Contains(script, "vram_peak.log") {
				mu.Lock()
				samplerStarts++
				mu.Unlock()
			}
			return "__KGRUN_BENCH_SUITE_USED__\n" + localBenchJSON + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cat /tmp/kgrun/state/vram_peak.log"):
			return "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "vram_peak.pid") && strings.Contains(script, "kill"):
			mu.Lock()
			samplerStops++
			mu.Unlock()
			return marker + "0\n", "", 0
		case strings.Contains(script, "nohup") && strings.Contains(script, "vram_peak.log"):
			mu.Lock()
			samplerStarts++
			mu.Unlock()
			return marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_GPU_"):
			gi := strings.Index(script, "__KGRUN_GPU_")
			pfx := script[gi : gi+strings.Index(script[gi:], "SMI")]
			out := pfx + "SMI\n" +
				"0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" +
				pfx + "CUDA\n" + `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n" +
				pfx + "END\n"
			return out + marker + "0\n", "", 0
		case strings.Contains(script, "__KGRUN_BOOTLOG_"):
			bi := strings.Index(script, "__KGRUN_BOOTLOG_")
			pfx := script[bi : bi+strings.Index(script[bi:], "BOOT_BEGIN")]
			return pfx + "BOOT_BEGIN\n" + `{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}` + "\n" + pfx + "BOOT_END\n" + pfx + "LOG_BEGIN\n\n" + pfx + "LOG_END\n" + marker + "0\n", "", 0
		case strings.Contains(script, "bench-suite"):
			return "__KGRUN_BENCH_SUITE_USED__\n" + localBenchJSON + "\n" + marker + "0\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	if _, _, ec := runKgrunCmd(bin, urlFile, srv.secretURL+"\n", "save-url"); ec != 0 {
		t.Fatalf("save-url failed")
	}
	out, errOut, ec := runKgrunCmd(bin, urlFile, "", "verify",
		"--configs-dir", cfgDir,
		"--model", "model-alpha",
		"--nsys", "off",
	)
	if ec == 0 {
		t.Fatalf("expected verify to fail on zero VRAM samples, out=%q err=%q", out, errOut)
	}
	if !strings.Contains(errOut, "VRAM") {
		t.Fatalf("expected VRAM sample error, got err=%q", errOut)
	}
	assertNoLeak(t, "verify zero vram", out+errOut)
	mu.Lock()
	starts, stops := samplerStarts, samplerStops
	mu.Unlock()
	if starts == 0 || stops == 0 {
		t.Fatalf("expected VRAM sampler cleanup on error, got starts=%d stops=%d", starts, stops)
	}
}
