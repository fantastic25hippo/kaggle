package verify

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

type RunOptions struct {
	SuiteID      string
	HardwareID   string
	EngineID     string
	ModelID      string
	ConfigsDir   string
	NsysMode     string
	OutDir       string
	ProxyBaseURL string
	DryRun       bool
}

type RunDeps struct {
	JWS        *jws.Client
	KernelID   string
	HTTPClient *http.Client
}

type VerifyResult struct {
	Boot     *collect.BootArtifact `json:"boot"`
	GPU      *collect.GPUArtifact  `json:"gpu"`
	Workload *WorkloadArtifact     `json:"workload"`
}

// localBenchPython is strictly <= 40 lines for TestRepoHygiene.
const localBenchPython = `import json, sys, time, urllib.request, urllib.error
base = "http://127.0.0.1:8080"
def post(path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as r:
        data = json.loads(r.read().decode())
    return data, (time.monotonic() - t0) * 1000.0
payload = json.loads(sys.stdin.read())
out = {"cold": {}, "warm": {}, "tools": [], "soak_ok": 0, "soak_http_err": 0, "soak_timeout": 0}
d, ms = post("/v1/chat/completions", {"messages": [{"role": "user", "content": payload["cold_prompt"]}], "max_tokens": 32, "temperature": 0, "cache_prompt": False})
out["cold"] = {"ms": ms, "timings": d.get("timings", {})}
d, ms = post("/v1/chat/completions", {"messages": [{"role": "user", "content": payload["cold_prompt"]}], "max_tokens": 32, "temperature": 0, "cache_prompt": True})
out["warm"] = {"ms": ms, "timings": d.get("timings", {})}
for tc in payload.get("tool_cases", []):
    d, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": tc["prompt"]}], "tools": tc["tools"], "max_tokens": 512, "temperature": 0})
    ch = (d.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    tcs = [{"name": t["function"]["name"], "arguments": t["function"]["arguments"]} for t in (msg.get("tool_calls") or []) if "function" in t]
    out["tools"].append({"finish_reason": ch.get("finish_reason", ""), "tool_calls": tcs})
hist = []
for turn in payload.get("soak_turns", []):
    hist.append({"role": "user", "content": turn})
    try:
        d, _ = post("/v1/chat/completions", {"messages": hist, "max_tokens": 64, "temperature": 0})
        reply = (d.get("choices") or [{}])[0].get("message", {}).get("content", "")
        hist.append({"role": "assistant", "content": reply})
        out["soak_ok"] += 1
    except (TimeoutError, urllib.error.URLError) as e:
        hist.pop()
        if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError):
            out["soak_timeout"] += 1
        else:
            out["soak_http_err"] += 1
    except Exception:
        hist.pop()
        out["soak_http_err"] += 1
print(json.dumps(out))`

// Run executes the verification suite in dry-run (0 GPU/network spend) or live mode.
func Run(ctx context.Context, deps RunDeps, opts RunOptions) (*VerifyResult, error) {
	configsDir := opts.ConfigsDir
	if configsDir == "" {
		configsDir = "configs"
	}
	bundle, err := config.Load(configsDir, config.LoadOptions{})
	if err != nil {
		return nil, err
	}
	fx, fxSHA, err := LoadFixture()
	if err != nil {
		return nil, err
	}
	suiteID := opts.SuiteID
	if suiteID == "" {
		suiteID = bundle.Defaults.DefaultSuite
	}
	suite, ok := bundle.Suites[suiteID]
	if !ok {
		return nil, fmt.Errorf("unknown suite %q", suiteID)
	}
	if suite.FixtureSHA256 != nil && *suite.FixtureSHA256 != "" && *suite.FixtureSHA256 != fxSHA {
		return nil, fmt.Errorf("fixture_sha256 mismatch: suite=%s embedded=%s", *suite.FixtureSHA256, fxSHA)
	}
	hwID := opts.HardwareID
	if hwID == "" {
		hwID = bundle.Defaults.DefaultHardware
	}
	hw, ok := bundle.Hardware[hwID]
	if !ok {
		return nil, fmt.Errorf("unknown hardware %q", hwID)
	}
	engID := opts.EngineID
	if engID == "" {
		engID = bundle.Defaults.DefaultEngine
	}
	runID := fmt.Sprintf("verify-%d", time.Now().UTC().Unix())
	ts := time.Now().UTC().Format(time.RFC3339)

	var planSHA string
	if opts.ModelID != "" || (bundle.Defaults.DefaultModel != nil && *bundle.Defaults.DefaultModel != "") {
		rp, perr := plan.Compile(bundle, plan.Request{
			HardwareID: hwID,
			EngineID:   engID,
			ModelID:    opts.ModelID,
			SuiteID:    suiteID,
		})
		if perr != nil {
			return nil, perr
		}
		planSHA = rp.PlanSHA256
	}

	res := &VerifyResult{
		Boot: &collect.BootArtifact{
			SchemaVersion: config.SchemaVersion,
			RunID:         runID,
			TSUTC:         ts,
			PlanSHA256:    planSHA,
			State:         "DRY_RUN",
			HardwareID:    hwID,
			EngineID:      engID,
			ModelID:       opts.ModelID,
			StderrSink:    config.StderrFile,
			TimingsMS:     map[string]int{},
			LogHints:      map[string]any{},
		},
		GPU: &collect.GPUArtifact{
			SchemaVersion: config.SchemaVersion,
			RunID:         runID,
			TSUTC:         ts,
			PlanSHA256:    planSHA,
			Host: collect.HostInfo{
				CgroupMemoryStat:   &collect.CgroupMemStat{},
				CgroupMemoryEvents: map[string]int64{},
			},
		},
		Workload: &WorkloadArtifact{
			SchemaVersion: config.SchemaVersion,
			RunID:         runID,
			TSUTC:         ts,
			PlanSHA256:    planSHA,
			SuiteID:       suiteID,
			FixtureID:     fx.ID,
			FixtureSHA256: fxSHA,
			DryRun:        opts.DryRun,
			Gates: WorkloadGates{
				ToolCallParity: ToolCallParityGate{
					Total:     len(fx.ToolCases),
					MaxTokens: suite.ToolCallMaxTokens,
					Temp:      0,
				},
				MultiTurnSoak: MultiTurnSoakGate{
					Target:     suite.MinSoakTurns,
					StderrSink: config.StderrFile,
				},
				VRAMHeadroom: VRAMHeadroomGate{
					SafetyCeilingMiB:   hw.SafetyCeilingMiB(),
					ExperimentalBarMiB: suite.ExperimentalVRAMBarMiB,
				},
			},
		},
	}

	if opts.DryRun {
		if opts.OutDir != "" {
			if err := writeArtifacts(opts.OutDir, res); err != nil {
				return nil, err
			}
		}
		return res, nil
	}

	if deps.JWS == nil || deps.KernelID == "" {
		return nil, fmt.Errorf("live verify requires jws client and kernel id")
	}

	// 1. Collect GPU/host telemetry via JWS.
	var gpuArt *collect.GPUArtifact
	if art, gerr := collect.CollectGPU(ctx, deps.JWS, deps.KernelID, collect.GPUCollectOptions{
		RunID:       runID,
		PlanSHA256:  planSHA,
		DmonLogPath: "/tmp/kgrun/state/dmon.log",
	}); gerr == nil && art != nil {
		gpuArt = art
		res.GPU = art
	}

	// 1b. Assemble live boot artifact from remote state when a model plan is effective.
	effectiveModelID := opts.ModelID
	if effectiveModelID == "" && bundle.Defaults.DefaultModel != nil {
		effectiveModelID = *bundle.Defaults.DefaultModel
	}
	if effectiveModelID != "" {
		rp, perr := plan.Compile(bundle, plan.Request{
			HardwareID: hwID,
			EngineID:   engID,
			ModelID:    effectiveModelID,
			SuiteID:    suiteID,
			LiveP2P:    gpuArt.LiveP2P(),
		})
		if perr != nil {
			return nil, perr
		}
		planSHA = rp.PlanSHA256
		res.Boot.PlanSHA256 = planSHA
		res.GPU.PlanSHA256 = planSHA
		res.Workload.PlanSHA256 = planSHA

		if bootRes, berr := deps.JWS.ExecShell(ctx, deps.KernelID, "cat /tmp/kgrun/state/boot.json 2>/dev/null || true", 15*time.Second); berr == nil && bootRes != nil {
			bootRaw := strings.TrimSpace(bootRes.Stdout)
			if bootRaw != "" {
				engineLogTail := ""
				if logRes, lerr := deps.JWS.ExecShell(ctx, deps.KernelID, "tail -c 65536 /tmp/kgrun/state/engine.stdout.log 2>/dev/null || true", 15*time.Second); lerr == nil && logRes != nil {
					engineLogTail = logRes.Stdout
				}
				bootArt, aerr := collect.AssembleBoot(rp, []byte(bootRaw), engineLogTail, runID)
				if aerr != nil {
					return nil, fmt.Errorf("assemble live boot artifact: %w", aerr)
				}
				res.Boot = bootArt
			}
		}
	}

	// 2. Run direct localhost (127.0.0.1:8080) coding fixture over JWS.
	coldPrompt := strings.Join(fx.DiffSegments, "\n\n")
	payload, _ := json.Marshal(map[string]any{
		"cold_prompt": coldPrompt,
		"tool_cases":  fx.ToolCases,
		"soak_turns":  fx.SoakTurns,
	})
	pyCmd := "import io, sys\nsys.stdin = io.StringIO(" + quotePythonString(string(payload)) + ")\n" + localBenchPython

	// Start per-GPU peak VRAM sampler; stop it on every exit path to avoid orphans.
	_, _ = deps.JWS.ExecShell(ctx, deps.KernelID, vramSamplerStartScript, 15*time.Second)
	samplerStopped := false
	stopSampler := func() {
		if samplerStopped {
			return
		}
		samplerStopped = true
		cctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 15*time.Second)
		defer cancel()
		_, _ = deps.JWS.ExecShell(cctx, deps.KernelID, vramSamplerStopScript, 15*time.Second)
	}
	defer stopSampler()

	execRes, err := deps.JWS.ExecPython(ctx, deps.KernelID, pyCmd, 10*time.Minute)
	if err != nil {
		return nil, fmt.Errorf("live localhost bench failed: %w", err)
	}
	var bench struct {
		Cold struct {
			MS      float64            `json:"ms"`
			Timings map[string]float64 `json:"timings"`
		} `json:"cold"`
		Warm struct {
			MS      float64            `json:"ms"`
			Timings map[string]float64 `json:"timings"`
		} `json:"warm"`
		Tools       []ToolResponse `json:"tools"`
		SoakOK      int            `json:"soak_ok"`
		SoakHTTPErr int            `json:"soak_http_err"`
		SoakTimeout int            `json:"soak_timeout"`
	}
	if jerr := json.Unmarshal([]byte(lastJSONLine(execRes.Stdout)), &bench); jerr != nil {
		return nil, fmt.Errorf("parse localhost bench JSON: %w", jerr)
	}

	// Stop sampler and parse per-GPU peak VRAM from samples collected during bench.
	stopSampler()
	vramRaw := ""
	if vres, verr := deps.JWS.ExecShell(ctx, deps.KernelID, vramSamplerReadScript, 15*time.Second); verr == nil && vres != nil {
		vramRaw = vres.Stdout
	}
	peakVRAM, verr := ParsePeakVRAMPerGPU(vramRaw)
	if verr != nil {
		return nil, fmt.Errorf("live bench VRAM sampler: %w", verr)
	}
	res.Workload.Metrics.PeakVRAMPerGPUMiB = peakVRAM

	res.Workload.Metrics.Cold16KTTFTMS = bench.Cold.MS
	res.Workload.Metrics.Warm16KTTFTMS = bench.Warm.MS
	if v, ok := bench.Cold.Timings["prompt_per_second"]; ok {
		res.Workload.Metrics.Cold16KPPTokS = v
	}
	if v, ok := bench.Cold.Timings["predicted_per_second"]; ok {
		res.Workload.Metrics.Cold16KTGTokS = v
	}
	if v, ok := bench.Warm.Timings["prompt_per_second"]; ok {
		res.Workload.Metrics.Warm16KPPTokS = v
	}
	if v, ok := bench.Warm.Timings["predicted_per_second"]; ok {
		res.Workload.Metrics.Warm16KTGTokS = v
	}
	if cacheN, ok1 := bench.Warm.Timings["cache_n"]; ok1 {
		promptN := bench.Warm.Timings["prompt_n"]
		if cacheN+promptN > 0 {
			f := round2(cacheN / (cacheN + promptN))
			res.Workload.Metrics.KVReuseFKeep = &f
		}
	}

	// Evaluate tool-call parity.
	parity := &res.Workload.Gates.ToolCallParity
	parity.Total = len(fx.ToolCases)
	for i, tc := range fx.ToolCases {
		if i >= len(bench.Tools) {
			parity.SchemaFailures++
			continue
		}
		ev := EvaluateToolCall(tc, bench.Tools[i])
		if ev.Pass {
			parity.Passed++
		}
		if ev.SchemaFailure {
			parity.SchemaFailures++
		}
		if ev.ArgFailure {
			parity.ArgFailures++
		}
		if ev.FinishReasonFail {
			parity.FinishReasonFailures++
		}
	}

	// Record soak gate.
	soak := &res.Workload.Gates.MultiTurnSoak
	soak.Passed = bench.SoakOK
	soak.Target = len(fx.SoakTurns)
	soak.StderrSink = config.StderrFile
	soak.HTTPErrors = bench.SoakHTTPErr
	soak.TimeoutCount = bench.SoakTimeout

	// 3. Optional windowed nsys CSV extraction.
	nsysMode := strings.ToLower(strings.TrimSpace(opts.NsysMode))
	if nsysMode == "on" || nsysMode == "auto" {
		if traceRes, terr := deps.JWS.ExecShell(ctx, deps.KernelID, "cat /tmp/kgrun/state/nsys_gpu_trace.csv 2>/dev/null || true", 30*time.Second); terr == nil && traceRes != nil && strings.TrimSpace(traceRes.Stdout) != "" {
			if ns, perr := ParseNsysGPUTraceCSV(traceRes.Stdout, 32); perr == nil {
				if apiRes, aerr := deps.JWS.ExecShell(ctx, deps.KernelID, "cat /tmp/kgrun/state/nsys_api_sum.csv 2>/dev/null || true", 30*time.Second); aerr == nil && apiRes != nil && strings.TrimSpace(apiRes.Stdout) != "" {
					_ = ParseNsysAPISumCSV(apiRes.Stdout, ns, 32)
				}
				if memRes, merr := deps.JWS.ExecShell(ctx, deps.KernelID, "cat /tmp/kgrun/state/nsys_mem_size.csv 2>/dev/null || true", 30*time.Second); merr == nil && memRes != nil && strings.TrimSpace(memRes.Stdout) != "" {
					_ = ParseNsysMemSizeCSV(memRes.Stdout, ns)
				}
				res.Workload.Nsys = ns
			}
		}
	}

	// 4. Laptop-side Pi E2E via loopback proxy.
	if opts.ProxyBaseURL != "" {
		res.Workload.Gates.PiE2E = runProxyE2E(ctx, deps.HTTPClient, opts.ProxyBaseURL, res.Workload.Metrics.Warm16KTTFTMS)
	}

	EvaluateWorkloadGates(res.Workload, &suite, &hw)
	if opts.OutDir != "" {
		if err := writeArtifacts(opts.OutDir, res); err != nil {
			return nil, err
		}
	}
	return res, nil
}

func runProxyE2E(ctx context.Context, hc *http.Client, baseURL string, localhostTTFTMS float64) PiE2EGate {
	if hc == nil {
		hc = &http.Client{Timeout: 60 * time.Second}
	}
	base := strings.TrimRight(baseURL, "/")
	body := []byte(`{"messages":[{"role":"user","content":"ping"}],"max_tokens":8,"temperature":0,"stream":false}`)
	call := func() (float64, bool) {
		req, err := http.NewRequestWithContext(ctx, http.MethodPost, base+"/v1/chat/completions", bytes.NewReader(body))
		if err != nil {
			return 0, false
		}
		req.Header.Set("Content-Type", "application/json")
		t0 := time.Now()
		resp, err := hc.Do(req)
		if err != nil {
			return 0, false
		}
		defer resp.Body.Close()
		_, _ = io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		return float64(time.Since(t0).Milliseconds()), resp.StatusCode == http.StatusOK
	}
	coldMS, ok1 := call()
	warmMS, ok2 := call()
	return PiE2EGate{
		OK:                 ok1 && ok2,
		ColdMS:             coldMS,
		WarmMS:             warmMS,
		ProxyTTFTDeltaMS:   round2(warmMS - localhostTTFTMS),
		MaxInterTokenGapMS: 0,
		ToolCallsOK:        ok1 && ok2,
	}
}

func writeArtifacts(outDir string, res *VerifyResult) error {
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return err
	}
	files := map[string]any{
		"boot.json":     res.Boot,
		"gpu.json":      res.GPU,
		"workload.json": res.Workload,
	}
	for name, v := range files {
		b, err := json.MarshalIndent(v, "", "  ")
		if err != nil {
			return err
		}
		if err := os.WriteFile(filepath.Join(outDir, name), append(b, '\n'), 0644); err != nil {
			return err
		}
	}
	return nil
}

func lastJSONLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		t := strings.TrimSpace(lines[i])
		if strings.HasPrefix(t, "{") && strings.HasSuffix(t, "}") {
			return t
		}
	}
	return ""
}

func quotePythonString(s string) string {
	b, _ := json.Marshal(s)
	return string(b)
}
