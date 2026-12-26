package tests

import (
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/verify"
)

func TestKgrunPR4VerifyDryRun(t *testing.T) {
	bin := buildKgrunBin(t)
	root := repoRoot(t)
	outDir := t.TempDir()
	cfgDir := filepath.Join(root, "configs")

	if _, err := os.Stat(filepath.Join(root, "kaggle", "profile.sh")); !os.IsNotExist(err) {
		t.Fatalf("kaggle/profile.sh must be deleted")
	}

	out, errOut, ec := runKgrunCmd(bin, "", "", "verify", "--dry-run", "--configs-dir", cfgDir, "--out", outDir)
	if ec != 0 {
		t.Fatalf("verify --dry-run failed ec=%d out=%q err=%q", ec, out, errOut)
	}

	// Verify pinned fixture_sha256 in configs/suites/interactive-coding.json matches embedded fixture.
	_, fxSHA, err := verify.LoadFixture()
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
	bin := buildKgrunBin(t)
	cfgDir, _ := writePR3TestConfigs(t)
	urlFile := filepath.Join(t.TempDir(), "kgrun.url")
	outDir := t.TempDir()

	fx, _, err := verify.LoadFixture()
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

	srv := newFakeJWSServer(t, func(code string) (string, string, time.Duration) {
		script, marker := decodeExecShellScript(code)
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/boot.json"):
			return `{"state":"READY","stderr_sink":"file","vram_post_mib":[12000,12000]}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			return "0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nsys_gpu_trace.csv") || strings.Contains(script, "cuda_gpu_trace"):
			return nsysTraceCSV + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "cuda_api_sum"):
			return nsysAPICSV + "\n" + marker + "0\n", "", 0
		case strings.Contains(code, "127.0.0.1:8080"):
			return string(localBenchJSON) + "\n", "", 0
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
	var wl verify.WorkloadArtifact
	if err := json.Unmarshal(wlRaw, &wl); err != nil {
		t.Fatalf("decode workload.json: %v", err)
	}
	if !wl.Gates.OverallPass {
		t.Fatalf("expected OverallPass=true, got gates=%+v", wl.Gates)
	}
	if wl.Gates.ToolCallParity.Passed != len(fx.ToolCases) {
		t.Fatalf("tool parity=%d/%d", wl.Gates.ToolCallParity.Passed, len(fx.ToolCases))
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
}
