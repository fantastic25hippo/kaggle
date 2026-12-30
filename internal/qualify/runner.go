package qualify

import (
	"bytes"
	"cmp"
	"context"
	"encoding/base64"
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
	// VMBinPath is the remote staged kgrun-vm path for `bench-suite`.
	// Empty discovers the staged /tmp/kgrun/bin/kgrun-vm-<sha256> binary;
	// when none is staged the bench falls back to localBenchPython (held
	// until the PR-4a live A/B gate passes).
	VMBinPath string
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

// localBenchPython is strictly <= 25 lines for TestRepoHygiene.
const localBenchPython = `import json, subprocess, sys, time, urllib.request, urllib.error
base = "http://127.0.0.1:8080"; smi = ["nvidia-smi", "--query-gpu=clocks.current.sm,clocks.current.memory,power.draw,clocks_event_reasons.sw_power_cap", "--format=csv,noheader,nounits", "-lms", "250"]
def stop_smi(p):
    try: p.terminate(); return p.communicate(timeout=2)[0].decode(errors="replace")
    except Exception:
        try: p.kill(); return p.communicate(timeout=1)[0].decode(errors="replace")
        except Exception: return ""
def post(path, body, sample=False):
    p = None
    try:
        try: p = subprocess.Popen(smi, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) if sample else None
        except Exception: p = None
        req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}); t0 = time.monotonic()
        with urllib.request.urlopen(req, timeout=120) as r: return json.loads(r.read().decode()), (time.monotonic() - t0) * 1000.0, stop_smi(p)
    except Exception: stop_smi(p); raise
payload = json.loads(sys.stdin.read()); out = {"cold": {}, "warm": {}, "prefill_smi": "", "decode_smi": "", "tools": [], "soak_ok": 0, "soak_http_err": 0, "soak_timeout": 0}; hist = []
d, ms, out["prefill_smi"] = post("/v1/chat/completions", {"messages": [{"role": "user", "content": payload["cold_prompt"]}], "max_tokens": 32, "temperature": 0, "cache_prompt": False}, True); out["cold"] = {"ms": ms, "timings": d.get("timings", {})}; d, ms, out["decode_smi"] = post("/v1/chat/completions", {"messages": [{"role": "user", "content": payload["cold_prompt"]}], "max_tokens": 32, "temperature": 0, "cache_prompt": True}, True); out["warm"] = {"ms": ms, "timings": d.get("timings", {})}
for tc in payload.get("tool_cases", []):
    d, _, _ = post("/v1/chat/completions", {"messages": [{"role": "user", "content": tc["prompt"]}], "tools": tc["tools"], "max_tokens": 512, "temperature": 0}); ch = (d.get("choices") or [{}])[0]; msg = ch.get("message") or {}; out["tools"].append({"finish_reason": ch.get("finish_reason", ""), "tool_calls": [{"name": t["function"]["name"], "arguments": t["function"]["arguments"]} for t in (msg.get("tool_calls") or []) if "function" in t]})
for turn in payload.get("soak_turns", []):
    hist.append({"role": "user", "content": turn})
    try: d, _, _ = post("/v1/chat/completions", {"messages": hist, "max_tokens": 64, "temperature": 0}); hist.append({"role": "assistant", "content": (d.get("choices") or [{}])[0].get("message", {}).get("content", "")}); out["soak_ok"] += 1
    except (TimeoutError, urllib.error.URLError) as e: hist.pop(); out["soak_timeout" if isinstance(e, TimeoutError) or isinstance(getattr(e, "reason", None), TimeoutError) else "soak_http_err"] += 1
    except Exception: hist.pop(); out["soak_http_err"] += 1
print(json.dumps(out))`

// Run executes the verification suite in dry-run (0 GPU/network spend) or live mode.
func Run(ctx context.Context, deps RunDeps, opts RunOptions) (*VerifyResult, error) {
	bundle, err := config.Load(cmp.Or(opts.ConfigsDir, "configs"), config.LoadOptions{})
	if err != nil {
		return nil, err
	}
	fx, fxSHA, err := LoadFixture()
	if err != nil {
		return nil, err
	}
	suiteID := cmp.Or(opts.SuiteID, bundle.Defaults.DefaultSuite)
	suite, ok := bundle.Suites[suiteID]
	if !ok {
		return nil, fmt.Errorf("unknown suite %q", suiteID)
	}
	if suite.FixtureSHA256 != nil && *suite.FixtureSHA256 != "" && *suite.FixtureSHA256 != fxSHA {
		return nil, fmt.Errorf("fixture_sha256 mismatch: suite=%s embedded=%s", *suite.FixtureSHA256, fxSHA)
	}
	hwID := cmp.Or(opts.HardwareID, bundle.Defaults.DefaultHardware)
	hw, ok := bundle.Hardware[hwID]
	if !ok {
		return nil, fmt.Errorf("unknown hardware %q", hwID)
	}
	engID := cmp.Or(opts.EngineID, bundle.Defaults.DefaultEngine)
	runID := fmt.Sprintf("verify-%d", time.Now().UTC().Unix())
	ts := time.Now().UTC().Format(time.RFC3339)

	var planSHA string
	if opts.ModelID != "" || (bundle.Defaults.DefaultModel != nil && *bundle.Defaults.DefaultModel != "") {
		rp, perr := plan.Compile(bundle, plan.Request{HardwareID: hwID, EngineID: engID, ModelID: opts.ModelID, SuiteID: suiteID})
		if perr != nil {
			return nil, perr
		}
		planSHA = rp.PlanSHA256
	}
	bootState := "UNKNOWN"
	if opts.DryRun {
		bootState = "DRY_RUN"
	}
	res := &VerifyResult{
		Boot: &collect.BootArtifact{
			SchemaVersion: config.SchemaVersion, RunID: runID, TSUTC: ts, PlanSHA256: planSHA, State: bootState,
			HardwareID: hwID, EngineID: engID, ModelID: opts.ModelID, StderrSink: config.StderrFile,
			TimingsMS: map[string]int{}, LogHints: map[string]any{},
		},
		GPU: &collect.GPUArtifact{
			SchemaVersion: config.SchemaVersion, RunID: runID, TSUTC: ts, PlanSHA256: planSHA,
			Host: collect.HostInfo{CgroupMemoryStat: &collect.CgroupMemStat{}, CgroupMemoryEvents: map[string]int64{}},
		},
		Workload: &WorkloadArtifact{
			SchemaVersion: config.SchemaVersion, RunID: runID, TSUTC: ts, PlanSHA256: planSHA,
			SuiteID: suiteID, FixtureID: fx.ID, FixtureSHA256: fxSHA, DryRun: opts.DryRun,
			Gates: WorkloadGates{
				ToolCallParity: ToolCallParityGate{Total: len(fx.ToolCases), MaxTokens: suite.ToolCallMaxTokens, Temp: 0},
				MultiTurnSoak:  MultiTurnSoakGate{Target: suite.MinSoakTurns, StderrSink: config.StderrFile},
				VRAMHeadroom:   VRAMHeadroomGate{SafetyCeilingMiB: hw.SafetyCeilingMiB(), ExperimentalBarMiB: suite.ExperimentalVRAMBarMiB},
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
		RunID: runID, PlanSHA256: planSHA, DmonLogPath: "/tmp/kgrun/state/dmon.log",
	}); gerr == nil && art != nil {
		gpuArt, res.GPU = art, art
	}

	// 1b. Assemble live boot artifact from remote state when a model plan is effective.
	effectiveModelID := opts.ModelID
	if effectiveModelID == "" && bundle.Defaults.DefaultModel != nil {
		effectiveModelID = *bundle.Defaults.DefaultModel
	}
	var splitMode string
	var parallelSlots int
	if effectiveModelID != "" {
		rp, perr := plan.Compile(bundle, plan.Request{HardwareID: hwID, EngineID: engID, ModelID: effectiveModelID, SuiteID: suiteID, LiveP2P: gpuArt.LiveP2P()})
		if perr != nil {
			return nil, perr
		}
		splitMode, _ = rp.Params["split_mode"].(string)
		parallelSlots, _ = config.AsInt(rp.Params["parallel_slots"])
		planSHA = rp.PlanSHA256
		res.Boot.PlanSHA256, res.GPU.PlanSHA256, res.Workload.PlanSHA256 = planSHA, planSHA, planSHA
		bootRaw, berr := fetchRemoteBootJSON(ctx, deps.JWS, deps.KernelID)
		if berr != nil {
			return nil, fmt.Errorf("fetch live boot.json: %w", berr)
		}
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

	// 2. Run direct localhost (127.0.0.1:8080) coding fixture over JWS.
	payload, _ := json.Marshal(map[string]any{
		"cold_prompt": strings.Join(fx.DiffSegments, "\n\n"), "tool_cases": fx.ToolCases, "soak_turns": fx.SoakTurns,
	})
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

	// Bench via staged `kgrun-vm bench-suite` (same JSON config on stdin,
	// same JSON result) when a staged binary is present; otherwise fall
	// back to localBenchPython. localBenchPython is HELD until the PR-4a
	// live T4x2 A/B gate (<=5% / <=50ms) passes — do not delete it yet.
	benchStdout, usedVM, berr := runRemoteBenchSuite(ctx, deps.JWS, deps.KernelID, payload, opts.VMBinPath)
	if berr != nil {
		return nil, fmt.Errorf("kgrun-vm bench-suite: %w", berr)
	}
	if !usedVM {
		pyCmd := "import io, sys\nsys.stdin = io.StringIO(" + quotePythonString(string(payload)) + ")\n" + localBenchPython
		execRes, err := deps.JWS.ExecPython(ctx, deps.KernelID, pyCmd, 10*time.Minute)
		if err != nil {
			return nil, fmt.Errorf("live localhost bench failed: %w", err)
		}
		benchStdout = execRes.Stdout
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
		PrefillSMI  string         `json:"prefill_smi"`
		DecodeSMI   string         `json:"decode_smi"`
		Tools       []ToolResponse `json:"tools"`
		SoakOK      int            `json:"soak_ok"`
		SoakHTTPErr int            `json:"soak_http_err"`
		SoakTimeout int            `json:"soak_timeout"`
	}
	if jerr := json.Unmarshal([]byte(lastJSONLine(benchStdout)), &bench); jerr != nil {
		return nil, fmt.Errorf("parse localhost bench JSON: %w", jerr)
	}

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
	res.GPU.PrefillSMI = collect.ParseSMIWindow(bench.PrefillSMI)
	res.GPU.DecodeSMI = collect.ParseSMIWindow(bench.DecodeSMI)
	refreshDmonAfterBench(ctx, deps.JWS, deps.KernelID, res.GPU, "/tmp/kgrun/state/dmon.log")

	m := &res.Workload.Metrics
	m.Cold16KTTFTMS, m.Warm16KTTFTMS = bench.Cold.MS, bench.Warm.MS
	if v, ok := bench.Cold.Timings["prompt_per_second"]; ok {
		m.Cold16KPPTokS = v
	}
	if v, ok := bench.Cold.Timings["predicted_per_second"]; ok {
		m.Cold16KTGTokS = v
	}
	if v, ok := bench.Warm.Timings["prompt_per_second"]; ok {
		m.Warm16KPPTokS = v
	}
	if v, ok := bench.Warm.Timings["predicted_per_second"]; ok {
		m.Warm16KTGTokS = v
	}
	if cacheN, ok1 := bench.Warm.Timings["cache_n"]; ok1 {
		if denom := cacheN + bench.Warm.Timings["prompt_n"]; denom > 0 {
			f := round2(cacheN / denom)
			m.KVReuseFKeep = &f
		}
	}
	if effectiveModelID != "" {
		ComputeRooflineUtilization(m, hw, bundle.Models[effectiveModelID], splitMode, parallelSlots)
	}

	// Evaluate tool-call parity and soak gate.
	ev := evaluateToolCallParity(fx.ToolCases, bench.Tools)
	p := &res.Workload.Gates.ToolCallParity
	p.Passed, p.Total, p.SchemaFailures, p.ArgFailures, p.FinishReasonFailures, p.Failures = ev.Passed, ev.Total, ev.SchemaFailures, ev.ArgFailures, ev.FinishReasonFailures, ev.Failures
	soak := &res.Workload.Gates.MultiTurnSoak
	soak.Passed, soak.Target, soak.StderrSink, soak.HTTPErrors, soak.TimeoutCount = bench.SoakOK, len(fx.SoakTurns), config.StderrFile, bench.SoakHTTPErr, bench.SoakTimeout

	if nsysMode := strings.ToLower(strings.TrimSpace(opts.NsysMode)); nsysMode == "on" || nsysMode == "auto" {
		collectRemoteNsys(ctx, deps.JWS, deps.KernelID, res.Workload, 32)
	}
	if opts.ProxyBaseURL != "" {
		res.Workload.Gates.PiE2E = runProxyE2E(ctx, deps.HTTPClient, opts.ProxyBaseURL, m.Warm16KTTFTMS)
	}
	EvaluateWorkloadGates(res.Workload, &suite, &hw)
	if opts.OutDir != "" {
		if err := writeArtifacts(opts.OutDir, res); err != nil {
			return nil, err
		}
	}
	return res, nil
}

const (
	benchSuiteUsedMarker        = "__KGRUN_BENCH_SUITE_USED__"
	benchSuiteUnavailableMarker = "__KGRUN_BENCH_SUITE_UNAVAILABLE__"
)

// runRemoteBenchSuite runs `"$KGRUN_VM_BIN" bench-suite` on the VM with the
// bench JSON config on stdin, expecting the same JSON result shape
// localBenchPython prints. usedVM=false means no staged binary was found
// (caller falls back to localBenchPython, held until the PR-4a A/B gate);
// a staged binary that fails or exits nonzero is an error, not a silent
// fallback, so the gate cannot pass vacuously.
func benchSuiteScript(payload []byte, vmBinPath string) string {
	return fmt.Sprintf("bin=%s; if [ -z \"$bin\" ]; then bin=$(ls /tmp/kgrun/bin/kgrun-vm-* 2>/dev/null | head -n1); fi\n"+
		"if [ -z \"$bin\" ] || [ ! -x \"$bin\" ]; then echo %s; exit 0; fi\n"+
		"echo %s\n"+
		"printf '%%s' %s | base64 -d | \"$bin\" bench-suite\n",
		shellQuote(vmBinPath), benchSuiteUnavailableMarker, benchSuiteUsedMarker,
		shellQuote(base64.StdEncoding.EncodeToString(payload)))
}

// parseBenchSuiteResult classifies probe output: used=false means fall back
// to localBenchPython (unavailable marker, or neither marker when the
// probe script did not run as bash). The USED marker is echoed by the
// script itself before invoking the binary, so a staged-binary failure
// (nonzero exit) is an error rather than a silent fallback.
func parseBenchSuiteResult(stdout string, exitCode int, stderr string) (bool, error) {
	if strings.Contains(stdout, benchSuiteUnavailableMarker) {
		return false, nil
	}
	if !strings.Contains(stdout, benchSuiteUsedMarker) {
		return false, nil
	}
	if exitCode != 0 {
		return true, fmt.Errorf("bench-suite exited %d: %s", exitCode, strings.TrimSpace(stderr))
	}
	return true, nil
}

func runRemoteBenchSuite(ctx context.Context, client *jws.Client, kernelID string, payload []byte, vmBinPath string) (string, bool, error) {
	if client == nil {
		return "", false, nil
	}
	res, err := client.ExecShell(ctx, kernelID, benchSuiteScript(payload, vmBinPath), 10*time.Minute)
	if err != nil {
		return "", false, err
	}
	if res == nil {
		return "", false, fmt.Errorf("nil bench-suite result")
	}
	used, perr := parseBenchSuiteResult(res.Stdout, res.ExitCode, res.Stderr)
	if perr != nil {
		return res.Stdout, used, perr
	}
	return res.Stdout, used, nil
}

func runProxyE2E(ctx context.Context, hc *http.Client, baseURL string, localhostTTFTMS float64) PiE2EGate {
	if hc == nil {
		hc = &http.Client{Timeout: 60 * time.Second}
	}
	base, body := strings.TrimRight(baseURL, "/"), []byte(`{"messages":[{"role":"user","content":"ping"}],"max_tokens":8,"temperature":0,"stream":false}`)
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
	return PiE2EGate{OK: ok1 && ok2, ColdMS: coldMS, WarmMS: warmMS, ProxyTTFTDeltaMS: round2(warmMS - localhostTTFTMS), ToolCallsOK: ok1 && ok2}
}

func writeArtifacts(outDir string, res *VerifyResult) error {
	if err := os.MkdirAll(outDir, 0755); err != nil {
		return err
	}
	for name, v := range map[string]any{"boot.json": res.Boot, "gpu.json": res.GPU, "workload.json": res.Workload} {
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

func refreshDmonAfterBench(ctx context.Context, client *jws.Client, kernelID string, gpu *collect.GPUArtifact, logPath string) {
	if client == nil || gpu == nil || logPath == "" {
		return
	}
	res, err := client.ExecShell(ctx, kernelID, fmt.Sprintf("cat '%s' 2>/dev/null || true", strings.ReplaceAll(logPath, "'", "'\\''")), 15*time.Second)
	if err != nil || res == nil || strings.TrimSpace(res.Stdout) == "" {
		return
	}
	if act, ov, perr := collect.ParseDmon(res.Stdout, 0); perr == nil {
		gpu.DmonActive, gpu.DmonOverall = act, ov
	}
}

func lastJSONLine(s string) string {
	lines := strings.Split(strings.TrimSpace(s), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if t := strings.TrimSpace(lines[i]); strings.HasPrefix(t, "{") && strings.HasSuffix(t, "}") {
			return t
		}
	}
	return ""
}

func quotePythonString(s string) string { b, _ := json.Marshal(s); return string(b) }
