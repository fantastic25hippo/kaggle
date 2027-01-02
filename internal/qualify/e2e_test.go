package qualify_test

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func TestDaemonRefusesCLIPromptFlags(t *testing.T) {
	cmd := []string{"/bin/true", "-p", "hello"}
	if err := qualify.ValidateDaemonCmd(cmd); err == nil {
		t.Fatal("expected refusal for -p in daemon cmd")
	}
	for _, bad := range []string{"--prompt", "-n", "--n-predict"} {
		if err := qualify.ValidateDaemonCmd([]string{"srv", bad}); err == nil {
			t.Fatalf("expected refusal for %s", bad)
		}
	}
	if err := qualify.ValidateDaemonCmd([]string{"srv", "--host", "127.0.0.1", "--port", "8080"}); err != nil {
		t.Fatalf("clean cmd refused: %v", err)
	}
}

func TestInterleavedOrderAndBenchPhaseMetrics(t *testing.T) {
	if got := qualify.InterleavedOrder(3); strings.Join(got, ",") != "A,B,A,A,B,A,A,B,A" {
		t.Fatalf("order=%v", got)
	}
	o := qualify.DefaultE2EOptions()
	o.PPLengths = []int{64}
	o.TGTokens = []int{8}
	bench := map[string]any{
		"cases": map[string]any{
			"pp_m64": map[string]any{
				"kind":    "pp",
				"summary": map[string]any{"B": map[string]any{"median_tok_s": 200.0}},
				"runs": []any{
					map[string]any{"label": "A", "ok": true, "tok_s": 100.0, "timings": map[string]any{"prompt_ms": 20.0}},
					map[string]any{"label": "B", "ok": true, "tok_s": 200.0, "timings": map[string]any{"prompt_ms": 10.0}},
				},
			},
			"tg_n8": map[string]any{
				"kind":    "tg",
				"summary": map[string]any{"B": map[string]any{"median_tok_s": 80.0}},
				"runs": []any{
					map[string]any{"label": "A", "ok": true, "tok_s": 40.0, "timings": map[string]any{"predicted_ms": 100.0}},
					map[string]any{"label": "B", "ok": true, "tok_s": 80.0, "timings": map[string]any{"predicted_ms": 50.0}},
				},
			},
		},
	}
	phaseTokS, phaseElapsed := qualify.BenchPhaseMetrics(o, bench)
	if *phaseTokS["pp"] != 200.0 || *phaseTokS["tg"] != 80.0 {
		t.Fatalf("phase_tok_s=%v/%v", phaseTokS["pp"], phaseTokS["tg"])
	}
	if *phaseElapsed["pp"] != 0.01 || *phaseElapsed["tg"] != 0.05 {
		t.Fatalf("phase_elapsed=%v/%v", phaseElapsed["pp"], phaseElapsed["tg"])
	}
}

func launchOpts(t *testing.T, p2p string) qualify.E2EOptions {
	t.Helper()
	o := qualify.DefaultE2EOptions()
	o.ConfigsDir = filepath.Join(qualifyRepoRoot(t), "configs")
	o.RingMiB = 256
	o.P2P = p2p
	return o
}

func launchOracle() qualify.Oracle {
	return qualify.Oracle{Path: "oracle.json", Data: map[string]any{
		"model_filename": "model.gguf", "architecture": "nemochonk", "ar_count": 40,
	}}
}

func TestResolveLaunchGoPlannerMatrix(t *testing.T) {
	obsDir := t.TempDir()
	cases := []struct {
		name         string
		p2pMode      string
		capMiB       int
		modelPath    string
		wantModelRef string
		wantP2P      bool
		wantGuard    int
		wantCapEnv   string
	}{
		{
			name: "full_regime_a", p2pMode: "on", capMiB: 0,
			modelPath: "/tmp/m.gguf", wantModelRef: "/tmp/m.gguf",
			wantP2P: true, wantGuard: 13887, wantCapEnv: "",
		},
		{
			name: "full_regime_c_off", p2pMode: "off", capMiB: 0,
			modelPath: "", wantModelRef: "model.gguf",
			wantP2P: false, wantGuard: 13887, wantCapEnv: "",
		},
		{
			name: "full_regime_c_auto", p2pMode: "auto", capMiB: 0,
			modelPath: "", wantModelRef: "model.gguf",
			wantP2P: false, wantGuard: 13887, wantCapEnv: "",
		},
		{
			name: "cap20_regime_a", p2pMode: "on", capMiB: 20000,
			modelPath: "/tmp/m.gguf", wantModelRef: "/tmp/m.gguf",
			wantP2P: true, wantGuard: 9600, wantCapEnv: "20000",
		},
		{
			name: "cap20_regime_c", p2pMode: "off", capMiB: 20000,
			modelPath: "", wantModelRef: "model.gguf",
			wantP2P: false, wantGuard: 9600, wantCapEnv: "20000",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			o := launchOpts(t, tc.p2pMode)
			o.ModelPath = tc.modelPath
			launch, err := qualify.ResolveLaunch(o, launchOracle(), obsDir, tc.capMiB)
			if err != nil {
				t.Fatalf("ResolveLaunch: %v", err)
			}
			if launch.Source != "go-planner" {
				t.Fatalf("source=%q, want go-planner", launch.Source)
			}
			if launch.SplitMode != "tensor" {
				t.Fatalf("split_mode=%q, want tensor", launch.SplitMode)
			}
			if launch.P2P != tc.wantP2P {
				t.Fatalf("p2p=%v, want %v", launch.P2P, tc.wantP2P)
			}
			if launch.VRAMGuardMiB != tc.wantGuard {
				t.Fatalf("vram_guard_mib=%d, want %d", launch.VRAMGuardMiB, tc.wantGuard)
			}
			wantArgs := []string{
				"-m", tc.wantModelRef, "-sm", "tensor", "-ngl", "99", "-ts", "1,1",
				"--t4x2-tp-cache", "1", "-ot", `token_embd\.weight=CPU`,
				"-t", "4", "-fa", "on", "-ctk", "f16", "-ctv", "f16",
				"-ub", "1024", "-b", "2048", "-lv", "4",
			}
			if strings.Join(launch.LaunchArgs, "\x00") != strings.Join(wantArgs, "\x00") {
				t.Fatalf("launch_args=%v, want %v", launch.LaunchArgs, wantArgs)
			}
			wantEnv := map[string]string{
				"T4X2_OBS_DIR":            obsDir,
				"T4X2_OBS_LEVEL":          "step",
				"T4X2_TP_CACHE":           "1",
				"T4X2_TP_CACHE_GUARD_MIB": map[int]string{13887: "13887", 9600: "9600"}[tc.wantGuard],
				"T4X2_RING_MIB":           "256",
				"T4X2_OBS_MOE":            "1",
			}
			if tc.wantCapEnv != "" {
				wantEnv["T4X2_VRAM_CAP_MIB"] = tc.wantCapEnv
			}
			if tc.wantP2P {
				wantEnv["NCCL_P2P_LEVEL"] = "SYS"
				wantEnv["NCCL_SHM_DISABLE"] = "1"
			}
			if len(launch.Env) != len(wantEnv) {
				t.Fatalf("env=%v, want %v", launch.Env, wantEnv)
			}
			for k, v := range wantEnv {
				if launch.Env[k] != v {
					t.Fatalf("env[%q]=%q, want %q (full env=%v)", k, launch.Env[k], v, launch.Env)
				}
			}
			if _, present := launch.Env["GGML_CUDA_DISABLE_GRAPHS"]; present {
				t.Fatal("GGML_CUDA_DISABLE_GRAPHS must be unset in plan env")
			}
			if launch.Capacity["ar_count"] != 40 {
				t.Fatalf("capacity.ar_count=%v, want 40", launch.Capacity["ar_count"])
			}
		})
	}
}

func TestResolveLaunchFailClosed(t *testing.T) {
	obsDir := t.TempDir()
	// Invalid cap-vram-mib fails closed.
	o := launchOpts(t, "auto")
	if _, err := qualify.ResolveLaunch(o, launchOracle(), obsDir, 1000); err == nil {
		t.Fatal("expected fail-closed for invalid cap-vram-mib=1000")
	}
	// Ring below hardware minimum fails closed.
	oLowRing := launchOpts(t, "auto")
	oLowRing.RingMiB = 64
	if _, err := qualify.ResolveLaunch(oLowRing, launchOracle(), obsDir, 0); err == nil {
		t.Fatal("expected fail-closed for ring_mib < 128")
	}
	// Invalid p2p mode fails closed.
	oBadP2P := launchOpts(t, "bogus")
	if _, err := qualify.ResolveLaunch(oBadP2P, launchOracle(), obsDir, 0); err == nil {
		t.Fatal("expected fail-closed for invalid p2p mode")
	}
	// Missing explicit hardware config fails closed.
	oMissingHW := launchOpts(t, "auto")
	oMissingHW.HardwareConfig = filepath.Join(obsDir, "nonexistent.json")
	if _, err := qualify.ResolveLaunch(oMissingHW, launchOracle(), obsDir, 0); err == nil {
		t.Fatal("expected fail-closed for missing hardware config")
	}
}

func TestBackendEnvTP1UnsetsGraphDisable(t *testing.T) {
	t.Setenv("GGML_CUDA_DISABLE_GRAPHS", "0")
	env := qualify.BackendEnv(1, map[string]string{"T4X2_TP_CACHE": "1"}, "/tmp/obs")
	if _, present := env["GGML_CUDA_DISABLE_GRAPHS"]; present {
		t.Fatal("tp-cache 1 must unset GGML_CUDA_DISABLE_GRAPHS")
	}
	if env["T4X2_TP_CACHE"] != "1" || env["T4X2_OBS_DIR"] != "/tmp/obs" || env["T4X2_OBS_LEVEL"] != "step" {
		t.Fatalf("env=%v", env)
	}
}

func TestE2EOptionsValidationTPGate(t *testing.T) {
	a := qualify.DefaultE2EOptions()
	if a.T4X2TPCache != 1 || a.PhaseProfile != "phase3" {
		t.Fatalf("defaults tp=%d phase=%s", a.T4X2TPCache, a.PhaseProfile)
	}
	if err := a.Validate(); err != nil {
		t.Fatalf("defaults validate: %v", err)
	}
	b := qualify.DefaultE2EOptions()
	b.PhaseProfile = "phase2"
	if err := b.Validate(); err != nil || b.PhaseProfile != "phase2" || b.T4X2TPCache != 1 {
		t.Fatalf("phase2: err=%v phase=%s tp=%d", err, b.PhaseProfile, b.T4X2TPCache)
	}
	c := qualify.DefaultE2EOptions()
	c.T4X2TPCache = 0
	c.PhaseProfile = "phase3"
	if err := c.Validate(); err == nil {
		t.Fatal("tp-cache 0 + phase3 must fail")
	}
	d := qualify.DefaultE2EOptions()
	d.Repeats = 2
	if err := d.Validate(); err == nil {
		t.Fatal("repeats < 3 must fail")
	}
	e := qualify.DefaultE2EOptions()
	e.RingMiB = 4096
	if err := e.Validate(); err == nil {
		t.Fatal("ring > 3072 must fail")
	}
	f := qualify.DefaultE2EOptions()
	f.DryRun = true
	if err := f.Validate(); err != nil || !f.AllowNoGPU {
		t.Fatalf("dry-run must imply allow-no-gpu: err=%v allow=%v", err, f.AllowNoGPU)
	}
}

func TestE2EDryRunReceiptSkeleton(t *testing.T) {
	root := qualifyRepoRoot(t)
	for _, tc := range []struct {
		model, phase, wantBaseline string
		wantPhysicsOK              bool
	}{
		{"nemochonk", "phase3", "baseline_cpu_spillover", false},
		{"nemochonk", "phase2", "baseline_cpu_spillover", false},
		{"qwen36", "phase2", "baseline_full_vram", true},
		{"qwen36", "phase3", "baseline_full_vram", true},
	} {
		o := qualify.DefaultE2EOptions()
		o.Model = tc.model
		o.PhaseProfile = tc.phase
		o.DryRun = true
		o.OracleDir = filepath.Join(root, "t4x2-kaggle-engine", "oracles")
		o.ConfigsDir = filepath.Join(root, "configs")
		o.ObsDir = t.TempDir()
		o.Out = filepath.Join(o.ObsDir, "receipt.json")
		receipt, code, err := qualify.RunE2E(context.Background(), o, nil)
		if err != nil {
			t.Fatalf("%s/%s RunE2E err=%v", tc.model, tc.phase, err)
		}
		// Golden: dry-run has no live data -> ok=False, exit 1, all 9 fail.
		if code != 1 || receipt["ok"] != false {
			t.Fatalf("%s/%s code=%d ok=%v", tc.model, tc.phase, code, receipt["ok"])
		}
		if receipt["schema"] != "t4x2_verify_e2e_receipt_v1" || receipt["baseline_key"] != tc.wantBaseline {
			t.Fatalf("%s/%s schema=%v baseline=%v", tc.model, tc.phase, receipt["schema"], receipt["baseline_key"])
		}
		phys := receipt["model_physics"].(map[string]any)
		if tc.wantPhysicsOK {
			approxEq(t, "dryrun qwen active", phys["active_bytes_gb_per_token"], 2.6262)
		} else if phys["active_bytes_gb_per_token"] != nil {
			t.Fatalf("%s physics must be nil: %v", tc.model, phys)
		}
		cr := receipt["clause_results"].(map[string]bool)
		if len(cr) != 9 {
			t.Fatalf("%s/%s clauses=%v", tc.model, tc.phase, cr)
		}
		for name, okClause := range cr {
			if okClause {
				t.Fatalf("%s/%s clause %s unexpectedly passes in dry-run", tc.model, tc.phase, name)
			}
		}
		if _, err := os.Stat(o.Out); err != nil {
			t.Fatalf("%s/%s receipt not written: %v", tc.model, tc.phase, err)
		}
		sp := receipt["step_profiles"].(map[string]any)
		if sp["count"] != 0 {
			t.Fatalf("%s/%s step profiles=%v", tc.model, tc.phase, sp)
		}
	}
}

func TestE2EDryRunRequiresHardwareRingBounds(t *testing.T) {
	o := qualify.DefaultE2EOptions()
	o.Model = "nemochonk"
	o.DryRun = true
	o.RingMiB = 64 // below hardware ring_min_mib=128
	o.OracleDir = filepath.Join(qualifyRepoRoot(t), "t4x2-kaggle-engine", "oracles")
	_, code, err := qualify.RunE2E(context.Background(), o, nil)
	if err == nil || code != 2 {
		t.Fatalf("ring below min: code=%d err=%v", code, err)
	}
}

func passingFragment(pp1024 float64) map[string]any {
	ids := make([]int64, 256)
	idAny := make([]any, 256)
	margins := make([]any, 256)
	for i := range ids {
		ids[i] = int64(i)
		idAny[i] = ids[i]
		margins[i] = 1.0
	}
	prompt := func(id string) map[string]any {
		return map[string]any{
			"id": id, "expected_token_ids": idAny, "actual_token_ids": idAny,
			"margins": margins, "exact_token_match": true, "logprob_ok": true,
			"max_abs_chosen_logprob_diff": 0.0, "ok": true,
		}
	}
	return map[string]any{
		"p2p_matrix": true, "ar_count": 40,
		"parity": map[string]any{
			"mode": "full", "pass": true, "failures": []any{},
			"prompts": []any{prompt("p0"), prompt("p1"), prompt("p2")},
		},
		"benchmark": map[string]any{"pass": true, "failures": []any{}, "cases": map[string]any{}},
		"dump_layer": map[string]any{
			"checked": 1, "pass": true,
			"records": []any{map[string]any{"layer": 0, "relative_L2": 0.001, "max_abs": 0.001}},
		},
		"moe": []any{map[string]any{
			"global_hits": 160, "global_misses": 40, "global_hit_pct_count": 80.0,
			"global_hit_pct_bytes": 75.0, "per_gpu_hit_pct": []any{82.5, 77.5},
			"h2d_miss_bytes": 25600, "cpu_experts": 4, "exposed_h2d_ms": 1.25,
			"pinned_mib": 256.0, "meta_split1_syncs": 0,
			"host_call_overhead_pct": 1.0, "host_call_us_per_layer": 3.0,
			"sync_counter": 12, "graph_recapture_count": 0,
			"spilled_expert_cpu_fallback_count": 0, "hot_eviction_on_miss_count": 0,
			"gguf_fd_closed": true, "gguf_post_boot_read_bytes": 0,
		}},
		"moe_telemetry": map[string]any{
			"sync_counter": 12, "graph_recapture_count": 0,
			"spilled_expert_cpu_fallback_count": 0, "hot_eviction_on_miss_count": 0,
			"exposed_h2d_ms": 1.5, "exposed_h2d_ms_present": true, "counters_wired": true,
		},
		"cgroup": map[string]any{
			"oom_kill": 0, "anon_mib": 4096.0, "file_mib": 4096.0, "memory_peak_mib": 10240.0,
		},
		"vram_peak_mib": []any{13887.0, 13887.0}, "ledger_mib": []any{13887.0, 13887.0},
		"pinned_mib": 256.0, "teardown_vram_mib": []any{0.0, 0.0},
		"meta_split1_syncs": 0, "host_call_overhead_pct": 1.0, "host_call_us_per_layer": 3.0,
		"counters_wired": true, "gguf_fd_closed": true, "gguf_post_boot_read_bytes": 0,
		"rchar_delta": 0,
		"throughput": map[string]any{
			"full_decode_tok_s": 80.0, "decode_tok_s": 80.0,
			"pp256_tok_s": 350.0, "pp1024_tok_s": pp1024,
		},
	}
}

func liveOpts(t *testing.T) qualify.E2EOptions {
	root := qualifyRepoRoot(t)
	o := qualify.DefaultE2EOptions()
	o.Model = "nemochonk"
	o.OracleDir = filepath.Join(root, "t4x2-kaggle-engine", "oracles")
	o.ConfigsDir = filepath.Join(root, "configs")
	o.ObsDir = t.TempDir()
	o.Out = filepath.Join(o.ObsDir, "receipt.json")
	return o
}

func TestE2ELiveQualifyVMPassingFragment(t *testing.T) {
	runner := func(_ context.Context, req qualify.QualifyVMRequest) (map[string]any, error) {
		if req.PhaseProfile != "phase3" || req.Model != "nemochonk" || req.BaselineKey != "baseline_cpu_spillover" {
			t.Fatalf("unexpected qualify-vm request: %+v", req)
		}
		return passingFragment(750.0), nil
	}
	o := liveOpts(t)
	receipt, code, err := qualify.RunE2E(context.Background(), o, runner)
	if err != nil {
		t.Fatalf("RunE2E: %v", err)
	}
	if code != 0 || receipt["ok"] != true {
		t.Fatalf("code=%d ok=%v reasons=%v", code, receipt["ok"], receipt["failure_reasons"])
	}
	if _, err := os.Stat(filepath.Join(o.ObsDir, "IMPOSSIBLE.md")); !os.IsNotExist(err) {
		t.Fatal("passing receipt must not append IMPOSSIBLE.md")
	}
}

func TestE2ELiveQualifyVMFailureAppendsImpossible(t *testing.T) {
	runner := func(_ context.Context, _ qualify.QualifyVMRequest) (map[string]any, error) {
		return passingFragment(100.0), nil // pp1024 below phase3 bar 750
	}
	o := liveOpts(t)
	receipt, code, err := qualify.RunE2E(context.Background(), o, runner)
	if err != nil {
		t.Fatalf("RunE2E: %v", err)
	}
	if code != 1 || receipt["ok"] != false {
		t.Fatalf("code=%d ok=%v", code, receipt["ok"])
	}
	raw, err := os.ReadFile(filepath.Join(o.ObsDir, "IMPOSSIBLE.md"))
	if err != nil {
		t.Fatalf("IMPOSSIBLE.md not appended: %v", err)
	}
	if !strings.Contains(string(raw), "clause9_throughput") && !strings.Contains(string(raw), "clause9") {
		t.Fatalf("IMPOSSIBLE.md=%s", raw)
	}
	// Diagnosis for clause9 failure is model-ceiling (python _diagnose_failure).
	if !strings.Contains(string(raw), "Diagnosis: model-ceiling") {
		t.Fatalf("IMPOSSIBLE.md=%s", raw)
	}
}

func TestDefaultE2EOptionsModelAgnosticAndDefaultsFallback(t *testing.T) {
	if got := qualify.DefaultE2EOptions().Model; got != "" {
		t.Fatalf("DefaultE2EOptions().Model=%q, want empty", got)
	}
	o := qualify.DefaultE2EOptions()
	o.DryRun = true
	o.ConfigsDir = t.TempDir() // no defaults.json
	if _, code, err := qualify.RunE2E(context.Background(), o, nil); err == nil || code != 2 {
		t.Fatalf("missing model+defaults.json: code=%d err=%v", code, err)
	}
	root := qualifyRepoRoot(t)
	o.ConfigsDir = filepath.Join(root, "configs")
	o.OracleDir = filepath.Join(root, "t4x2-kaggle-engine", "oracles")
	o.ObsDir = t.TempDir()
	o.Out = filepath.Join(o.ObsDir, "receipt.json")
	receipt, code, err := qualify.RunE2E(context.Background(), o, nil)
	if err != nil || code != 1 {
		t.Fatalf("defaults.json dry-run: code=%d err=%v", code, err)
	}
	wantModel, err := qualify.ResolveDefaultModel(o.ConfigsDir)
	if err != nil || receipt["model"] != wantModel {
		t.Fatalf("resolved model=%v want=%q err=%v", receipt["model"], wantModel, err)
	}
}
