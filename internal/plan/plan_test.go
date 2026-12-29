package plan_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

const (
	shaA = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
	shaB = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
	shaC = "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"
	shaE = "eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee"
)

func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatalf("mkdir %s: %v", path, err)
	}
	b, err := json.MarshalIndent(v, "", "  ")
	if err != nil {
		t.Fatalf("marshal %s: %v", path, err)
	}
	if err := os.WriteFile(path, b, 0644); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func makeBundleDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeJSON(t, filepath.Join(dir, "defaults.json"), map[string]any{
		"schema_version":   2,
		"default_hardware": "t4x2",
		"default_engine":   "eng-gguf",
		"default_model":    nil,
		"default_suite":    "coding",
		"proxy_listen":     "127.0.0.1:18080",
		"provider_id":      "kaggle",
	})
	writeJSON(t, filepath.Join(dir, "hardware", "t4x2.json"), map[string]any{
		"schema_version":           2,
		"id":                       "t4x2",
		"arch":                     "sm_75",
		"gpu_count":                2,
		"vram_per_gpu_mib":         14911,
		"vram_safety_headroom_mib": 1024,
		"tdp_w":                    70,
		"idle_vram_tolerance_mib":  256,
		"host_ram_ceiling_mib":     nil,
		"host_ram_headroom_mib":    5120,
		"defaults":                 map[string]string{"cuda_visible_devices": "0,1"},
	})
	writeJSON(t, filepath.Join(dir, "engines", "eng-gguf.json"), map[string]any{
		"schema_version":            2,
		"id":                        "eng-gguf",
		"kind":                      "llamacpp",
		"version":                   "b1",
		"commit":                    "1111111",
		"artifact_formats":          []string{"gguf"},
		"allowed_kv_types_by_arch":  map[string][]string{"sm_75": {"f16"}},
		"disallowed_dtypes_by_arch": map[string][]string{"sm_75": {"bf16"}},
		"artifacts": map[string]any{
			"kaggle_dataset":     "owner/eng",
			"kaggle_input_path":  "/kaggle/input/eng/eng.tar.gz",
			"kaggle_binary_path": "bin/server",
			"hf_url":             "https://example.invalid/eng.tar.gz",
			"archive_sha256":     shaE,
			"binary_sha256":      "",
		},
		"runtime": map[string]any{
			"health_path":  "/health",
			"metrics_path": "/metrics",
			"openai_base":  "/v1",
			"stderr_sink":  "file",
			"defaults":     map[string]any{"flash_attn": "on", "kv_type": "f16", "parallel_slots": 1},
			"default_args": []string{"--host", "127.0.0.1", "--port", "8080", "--metrics"},
			"default_env":  map[string]string{"GGML_CUDA_DISABLE_GRAPHS": "1"},
			"flag_map": map[string][]string{
				"model_path":     {"-m"},
				"ctx_size":       {"-c"},
				"kv_type":        {"-ctk", "-ctv"},
				"split_mode":     {"--split-mode"},
				"tensor_split":   {"-ts"},
				"ubatch":         {"-ub"},
				"flash_attn":     {"--flash-attn"},
				"parallel_slots": {"-np"},
				"spec_type":      {"--spec-type"},
				"threads":        {"-t"},
				"fit":            {"-fit"},
				"alias":          {"--alias"},
				"compute_dtype":  {"--dtype"},
			},
		},
		"p2p_overrides": map[string]any{
			"true":  map[string]any{"params": map[string]any{"split_mode": "tensor", "tensor_split": "1,1"}},
			"false": map[string]any{"params": map[string]any{"split_mode": "layer"}},
		},
		"metric_map":   map[string]string{},
		"capabilities": map[string]bool{"tensor_split": true, "spec_decode": true, "parallel_slots": true},
	})
	writeJSON(t, filepath.Join(dir, "engines", "eng-safe.json"), map[string]any{
		"schema_version":            2,
		"id":                        "eng-safe",
		"kind":                      "synthetic-sharded",
		"version":                   "0.1",
		"commit":                    "2222222",
		"artifact_formats":          []string{"safetensors_dir"},
		"allowed_kv_types_by_arch":  map[string][]string{"sm_75": {"f16"}},
		"disallowed_dtypes_by_arch": map[string][]string{"sm_75": {"bf16"}},
		"artifacts": map[string]any{
			"kaggle_dataset":     "",
			"kaggle_input_path":  "",
			"kaggle_binary_path": "bin/serve",
			"hf_url":             "",
			"archive_sha256":     "",
			"binary_sha256":      "",
		},
		"runtime": map[string]any{
			"health_path":  "/health",
			"metrics_path": "/metrics",
			"openai_base":  "/v1",
			"stderr_sink":  "file",
			"defaults":     map[string]any{"kv_type": "f16", "parallel_slots": 1},
			"default_args": []string{"--serve"},
			"default_env":  map[string]string{},
			"flag_map": map[string][]string{
				"model_path":     {"--model-dir"},
				"ctx_size":       {"--max-ctx"},
				"kv_type":        {"--kv-dtype"},
				"parallel_slots": {"--slots"},
				"compute_dtype":  {"--dtype"},
			},
		},
		"p2p_overrides": map[string]any{"true": map[string]any{}, "false": map[string]any{}},
		"metric_map":    map[string]string{},
		"capabilities":  map[string]bool{"tensor_split": true, "spec_decode": false, "parallel_slots": false},
	})
	writeJSON(t, filepath.Join(dir, "suites", "coding.json"), map[string]any{
		"schema_version":            2,
		"id":                        "coding",
		"fixture_id":                "coding-v1",
		"fixture_sha256":            nil,
		"tool_call_max_tokens":      512,
		"min_tool_parity":           "30/30",
		"min_soak_turns":            105,
		"experimental_vram_bar_mib": 13887,
	})
	writeJSON(t, filepath.Join(dir, "models", "m1.json"), map[string]any{
		"schema_version":     2,
		"id":                 "m1",
		"display_name":       "M1",
		"served_model_id":    "m1",
		"status":             "experimental",
		"compatible_engines": []string{"eng-gguf"},
		"artifact": map[string]any{
			"format":            "gguf",
			"url":               "https://example.invalid/m1.gguf",
			"files":             []map[string]any{{"path": "m1.gguf", "sha256": shaA, "size_bytes": 1000, "magic_hex": "47475546"}},
			"kaggle_dataset":    "",
			"kaggle_input_path": "/kaggle/input/m1/m1.gguf",
			"verify_mode":       "fast_size_magic",
		},
		"memory_budget": map[string]any{
			"weights_bytes":        1000,
			"max_n_ctx":            65536,
			"recommended_n_ctx":    16384,
			"default_max_tokens":   4096,
			"max_vram_per_gpu_mib": 13500,
		},
		"capabilities": map[string]any{"reasoning": true, "tool_calling": true, "input": []string{"text"}},
		"engine_overrides": map[string]any{
			"llamacpp": map[string]any{
				"params":     map[string]any{"ubatch": 512, "spec_type": "ngram-mod"},
				"extra_args": []string{"--jinja", "--metrics"}, // --metrics duplicates engine default_args
				"env":        map[string]string{"NCCL_P2P_LEVEL": "1"},
			},
			"eng-gguf": map[string]any{
				"params": map[string]any{"ubatch": 1024},
				"env":    map[string]string{"NCCL_SHM_DISABLE": "2"},
			},
		},
	})
	// Synthetic 2nd GGUF model (zero code edits)
	writeJSON(t, filepath.Join(dir, "models", "m2.json"), map[string]any{
		"schema_version":     2,
		"id":                 "m2",
		"display_name":       "M2",
		"served_model_id":    "m2",
		"status":             "experimental",
		"compatible_engines": []string{"eng-gguf"},
		"artifact": map[string]any{
			"format":            "gguf",
			"url":               "https://example.invalid/m2.gguf",
			"files":             []map[string]any{{"path": "m2.gguf", "sha256": shaB, "size_bytes": 2000, "magic_hex": "47475546"}},
			"kaggle_dataset":    "",
			"kaggle_input_path": "",
			"verify_mode":       "fast_size_magic",
		},
		"memory_budget": map[string]any{
			"weights_bytes":        2000,
			"max_n_ctx":            32768,
			"recommended_n_ctx":    8192,
			"default_max_tokens":   2048,
			"max_vram_per_gpu_mib": 12000,
		},
		"capabilities":     map[string]any{"reasoning": false, "tool_calling": true, "input": []string{"text"}},
		"engine_overrides": map[string]any{},
	})
	// Synthetic multi-shard safetensors_dir model for 2nd engine
	writeJSON(t, filepath.Join(dir, "models", "m-safe.json"), map[string]any{
		"schema_version":     2,
		"id":                 "m-safe",
		"display_name":       "M-Safe",
		"served_model_id":    "m-safe",
		"status":             "experimental",
		"compatible_engines": []string{"eng-safe"},
		"artifact": map[string]any{
			"format": "safetensors_dir",
			"url":    "https://example.invalid/m-safe/",
			"files": []map[string]any{
				{"path": "shard-2.safetensors", "sha256": shaC, "size_bytes": 300},
				{"path": "shard-1.safetensors", "sha256": shaB, "size_bytes": 300},
			},
			"kaggle_dataset":    "",
			"kaggle_input_path": "/kaggle/input/m-safe",
			"verify_mode":       "sha256",
		},
		"memory_budget": map[string]any{
			"weights_bytes":        600,
			"max_n_ctx":            32768,
			"recommended_n_ctx":    16384,
			"default_max_tokens":   1024,
			"max_vram_per_gpu_mib": 13000,
		},
		"capabilities":     map[string]any{"reasoning": false, "tool_calling": true, "input": []string{"text"}},
		"engine_overrides": map[string]any{},
	})
	return dir
}

func TestCompilePrecedenceDedupAndSHASensitivity(t *testing.T) {
	dir := makeBundleDir(t)
	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	pTrue, err := plan.Compile(b, plan.Request{ModelID: "m1", LiveP2P: true})
	if err != nil {
		t.Fatalf("Compile p2p=true: %v", err)
	}
	if pTrue.Params["ubatch"] != 1024 {
		t.Fatalf("expected engine.id override ubatch=1024, got %#v", pTrue.Params["ubatch"])
	}
	if pTrue.Params["split_mode"] != "tensor" {
		t.Fatalf("expected p2p=true split_mode=tensor, got %#v", pTrue.Params["split_mode"])
	}
	if countArg(pTrue.Argv, "--metrics") != 1 {
		t.Fatalf("expected --metrics deduped to 1 occurrence, argv=%v", pTrue.Argv)
	}
	if !slices.Contains(pTrue.Argv, "-ctk") || !slices.Contains(pTrue.Argv, "-ctv") {
		t.Fatalf("expected multi-flag kv_type mapping, argv=%v", pTrue.Argv)
	}
	if pTrue.Env["CUDA_VISIBLE_DEVICES"] != "0,1" || pTrue.Env["GGML_CUDA_DISABLE_GRAPHS"] != "1" || pTrue.Env["NCCL_P2P_LEVEL"] != "1" || pTrue.Env["NCCL_SHM_DISABLE"] != "2" {
		t.Fatalf("unexpected merged env: %v", pTrue.Env)
	}

	// Deterministic repeated compilation
	pTrue2, err := plan.Compile(b, plan.Request{ModelID: "m1", LiveP2P: true})
	if err != nil || pTrue2.PlanSHA256 != pTrue.PlanSHA256 {
		t.Fatalf("expected deterministic plan_sha256: %s vs %s (err=%v)", pTrue.PlanSHA256, pTrue2.PlanSHA256, err)
	}

	// Sensitive to live_p2p
	pFalse, err := plan.Compile(b, plan.Request{ModelID: "m1", LiveP2P: false})
	if err != nil || pFalse.PlanSHA256 == pTrue.PlanSHA256 {
		t.Fatalf("expected plan_sha256 to change on live_p2p toggle")
	}

	// Sensitive to -ub override
	pUB, err := plan.Compile(b, plan.Request{ModelID: "m1", LiveP2P: true, ParamOverrides: map[string]any{"ubatch": 512}})
	if err != nil || pUB.PlanSHA256 == pTrue.PlanSHA256 {
		t.Fatalf("expected plan_sha256 to change on ubatch override")
	}

	// Sensitive to extra_args
	pExtra, err := plan.Compile(b, plan.Request{ModelID: "m1", LiveP2P: true, ExtraArgs: []string{"--no-mmap"}})
	if err != nil || pExtra.PlanSHA256 == pTrue.PlanSHA256 {
		t.Fatalf("expected plan_sha256 to change on extra_args")
	}

	// Sensitive to artifact SHA
	m := b.Models["m1"]
	m.Artifact.Files[0].SHA256 = shaC
	b.Models["m1"] = m
	pSHA, err := plan.Compile(b, plan.Request{ModelID: "m1", LiveP2P: true})
	if err != nil || pSHA.PlanSHA256 == pTrue.PlanSHA256 {
		t.Fatalf("expected plan_sha256 to change on artifact SHA change")
	}
}

func TestCompileZeroCodeEditSecondModelAndSecondEngine(t *testing.T) {
	dir := makeBundleDir(t)
	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	pM2, err := plan.Compile(b, plan.Request{ModelID: "m2"})
	if err != nil {
		t.Fatalf("Compile m2: %v", err)
	}
	if pM2.ModelID != "m2" || pM2.EngineID != "eng-gguf" {
		t.Fatalf("unexpected m2 plan ids: %s / %s", pM2.ModelID, pM2.EngineID)
	}

	pSafe, err := plan.Compile(b, plan.Request{EngineID: "eng-safe", ModelID: "m-safe"})
	if err != nil {
		t.Fatalf("Compile eng-safe/m-safe: %v", err)
	}
	if pSafe.EngineKind != "synthetic-sharded" || len(pSafe.ArtifactSHAs) != 2 {
		t.Fatalf("expected 2nd engine multi-shard plan, kind=%s shas=%v", pSafe.EngineKind, pSafe.ArtifactSHAs)
	}
	if !slices.Contains(pSafe.Argv, "--model-dir") {
		t.Fatalf("expected --model-dir flag in argv=%v", pSafe.Argv)
	}
	// Parallel slots > 1 rejected when engine lacks capability
	if _, err := plan.Compile(b, plan.Request{EngineID: "eng-safe", ModelID: "m-safe", ParallelSlotsOverride: 2}); err == nil {
		t.Fatalf("expected parallel_slots=2 rejected on eng-safe")
	}
}

func TestCompileValidationErrors(t *testing.T) {
	dir := makeBundleDir(t)
	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	cases := []struct {
		name string
		req  plan.Request
		sub  string
	}{
		{"ctx too small", plan.Request{ModelID: "m1", CtxOverride: 256}, "ctx"},
		{"ctx too large", plan.Request{ModelID: "m1", CtxOverride: 999999}, "ctx"},
		{"bf16 kv on sm_75", plan.Request{ModelID: "m1", ParamOverrides: map[string]any{"kv_type": "bf16"}}, "kv_type"},
		{"bf16 dtype on sm_75", plan.Request{ModelID: "m1", ParamOverrides: map[string]any{"compute_dtype": "bf16"}}, "bf16"},
		{"tos arg", plan.Request{ModelID: "m1", ExtraArgs: []string{"cloudflared"}}, "ToS"},
		{"incompatible engine", plan.Request{EngineID: "eng-safe", ModelID: "m1"}, "compatible"},
		{"missing model", plan.Request{}, "model"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := plan.Compile(b, tc.req)
			if err == nil || !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.sub)) {
				t.Fatalf("expected error containing %q, got: %v", tc.sub, err)
			}
		})
	}
}

func TestRepoConfigsIntegration(t *testing.T) {
	configsDir := filepath.Join("..", "..", "configs")
	bundle, err := config.Load(configsDir, config.LoadOptions{IncludeArchived: false})
	if err != nil {
		t.Fatalf("Load(%q, IncludeArchived=false): %v", configsDir, err)
	}
	if bundle.Defaults.DefaultModel == nil || *bundle.Defaults.DefaultModel != "qwen3.6-35b-a3b-ud-q4km" {
		t.Fatalf("expected promoted default_model qwen3.6-35b-a3b-ud-q4km, got %v", bundle.Defaults.DefaultModel)
	}
	if m := bundle.Models["qwen3.6-35b-a3b-ud-q4km"]; m.Status != "active" {
		t.Fatalf("expected promoted model status active, got %q", m.Status)
	}
	if hw := bundle.Hardware["t4x2"]; hw.HostRAMCeilingMiB == nil || *hw.HostRAMCeilingMiB != 30720 {
		t.Fatalf("expected t4x2 host_ram_ceiling_mib 30720, got %v", hw.HostRAMCeilingMiB)
	}
	if len(bundle.Models) == 0 {
		t.Fatalf("expected at least one non-archived model in %s", configsDir)
	}
	for id, m := range bundle.Models {
		if m.Status == "archived" {
			t.Fatalf("archived model %q should be excluded by default", id)
		}
		pFalse, err := plan.Compile(bundle, plan.Request{ModelID: id, LiveP2P: false})
		if err != nil {
			t.Fatalf("Compile(%q, LiveP2P=false): %v", id, err)
		}
		pTrue, err := plan.Compile(bundle, plan.Request{ModelID: id, LiveP2P: true})
		if err != nil {
			t.Fatalf("Compile(%q, LiveP2P=true): %v", id, err)
		}
		if pFalse.PlanSHA256 == "" || pTrue.PlanSHA256 == "" || pFalse.PlanSHA256 == pTrue.PlanSHA256 {
			t.Fatalf("expected distinct non-empty plan_sha256 for live_p2p toggle: false=%q true=%q", pFalse.PlanSHA256, pTrue.PlanSHA256)
		}
		if len(pFalse.Argv) == 0 || pFalse.StderrSink != "file" {
			t.Fatalf("unexpected compiled plan for %q: argv=%v stderr_sink=%q", id, pFalse.Argv, pFalse.StderrSink)
		}
		if pFalse.VRAMSafetyCeilingMiB != 13887 || pFalse.ExperimentalVRAMBarMiB != 13887 {
			t.Fatalf("unexpected VRAM limits for %q: safety=%d exp=%d", id, pFalse.VRAMSafetyCeilingMiB, pFalse.ExperimentalVRAMBarMiB)
		}
	}

	withArchived, err := config.Load(configsDir, config.LoadOptions{IncludeArchived: true})
	if err != nil {
		t.Fatalf("Load(%q, IncludeArchived=true): %v", configsDir, err)
	}
	if len(withArchived.Models) <= len(bundle.Models) {
		t.Fatalf("expected IncludeArchived=true to load archived models (%d <= %d)", len(withArchived.Models), len(bundle.Models))
	}
}

func TestRepoConfigsSplitModePerEngine(t *testing.T) {
	configsDir := filepath.Join("..", "..", "configs")
	bundle, err := config.Load(configsDir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	for _, tc := range []struct{ eng, want string }{
		{"llamacpp-t4-7635c1fd", "tensor"},
		{"llamacpp-t4-b13710", "layer"},
	} {
		rp, err := plan.Compile(bundle, plan.Request{EngineID: tc.eng, ModelID: "qwen3.6-35b-a3b-ud-q4km"})
		if err != nil {
			t.Fatalf("Compile(%s): %v", tc.eng, err)
		}
		if rp.Params["split_mode"] != tc.want {
			t.Fatalf("%s split_mode=%v want %s", tc.eng, rp.Params["split_mode"], tc.want)
		}
		if countArg(rp.Argv, "--split-mode") != 1 {
			t.Fatalf("%s expected single --split-mode in argv=%v", tc.eng, rp.Argv)
		}
		for i := 0; i+1 < len(rp.Argv); i++ {
			if rp.Argv[i] == "--split-mode" && rp.Argv[i+1] != tc.want {
				t.Fatalf("%s --split-mode=%s want %s", tc.eng, rp.Argv[i+1], tc.want)
			}
		}
	}
}

func TestRepoConfigsP2PEnvScopedToQwen7635c1fd(t *testing.T) {
	configsDir := filepath.Join("..", "..", "configs")
	bundle, err := config.Load(configsDir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	q, err := plan.Compile(bundle, plan.Request{EngineID: "llamacpp-t4-7635c1fd", ModelID: "qwen3.6-35b-a3b-ud-q4km"})
	if err != nil {
		t.Fatalf("Compile qwen+7635c1fd: %v", err)
	}
	if q.Env["NCCL_P2P_LEVEL"] != "SYS" || q.Env["NCCL_SHM_DISABLE"] != "1" {
		t.Fatalf("expected qwen+7635c1fd P2P env, got %v", q.Env)
	}
	if _, ok := q.Env["NCCL_DEBUG"]; ok {
		t.Fatalf("NCCL_DEBUG must stay unset, got %v", q.Env)
	}
	if _, ok := q.Env["GGML_CUDA_DISABLE_GRAPHS"]; ok {
		t.Fatalf("GGML_CUDA_DISABLE_GRAPHS must stay unset, got %v", q.Env)
	}
	if q.Params["kv_type"] != "f16" || q.Params["spec_type"] != "ngram-mod" || q.Params["ctx_size"] != 32768 {
		t.Fatalf("unexpected qwen params: %v", q.Params)
	}
	for _, tc := range []struct{ eng, model string }{
		{"llamacpp-t4-b13710", "qwen3.6-35b-a3b-ud-q4km"},
		{"llamacpp-t4-7635c1fd", "muse-glimmer-1.5-30b-ud-q4xl"},
	} {
		rp, err := plan.Compile(bundle, plan.Request{EngineID: tc.eng, ModelID: tc.model})
		if err != nil {
			t.Fatalf("Compile(%s,%s): %v", tc.eng, tc.model, err)
		}
		for _, k := range []string{"NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE", "NCCL_DEBUG"} {
			if _, ok := rp.Env[k]; ok {
				t.Fatalf("%s+%s must not get %s, env=%v", tc.model, tc.eng, k, rp.Env)
			}
		}
	}
	if len(bundle.Engines["llamacpp-t4-7635c1fd"].Runtime.DefaultEnv) != 0 {
		t.Fatalf("engine-wide default_env must stay empty, got %v", bundle.Engines["llamacpp-t4-7635c1fd"].Runtime.DefaultEnv)
	}
	for _, id := range []string{"qwen3.6-35b-a3b-ud-q4km", "muse-glimmer-1.5-30b-ud-q4xl"} {
		if _, ok := bundle.Models[id].EngineOverrides["llamacpp"].Env["NCCL_P2P_LEVEL"]; ok {
			t.Fatalf("%s kind override must not set P2P env", id)
		}
	}
}

func TestCompilePhase2ParamsAndAliases(t *testing.T) {
	dir := makeBundleDir(t)
	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	rp, err := plan.Compile(b, plan.Request{ModelID: "m1", ParamOverrides: map[string]any{
		"threads": 4, "ubatch_size": 512, "flash_attn": "on", "spec_type": "ngram-mod",
		"split_mode": "tensor", "tensor_split": "1,1", "fit": "on", "parallel": 8,
	}})
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	for _, want := range []string{"-t", "-ub", "-fit", "-np", "--split-mode", "-ts"} {
		if countArg(rp.Argv, want) != 1 {
			t.Fatalf("expected %s once in argv=%v", want, rp.Argv)
		}
	}
	if _, err := plan.Compile(b, plan.Request{ModelID: "m1", ParamOverrides: map[string]any{"split_mode": "row"}}); err == nil {
		t.Fatalf("expected invalid split_mode rejected")
	}
}

func TestRenderArgvDuplicateRawFlags(t *testing.T) {
	dir := makeBundleDir(t)
	bundle, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	// Duplicate raw --flag val pair NOT in flag_map must never drop --flag while
	// leaving its value as a stray positional token.
	rpPair, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--custom-opt", "alpha", "--custom-opt", "beta"},
	})
	if err != nil {
		t.Fatalf("Compile pair: %v", err)
	}
	if countArg(rpPair.Argv, "--custom-opt") != 2 || countArg(rpPair.Argv, "alpha") != 1 || countArg(rpPair.Argv, "beta") != 1 {
		t.Fatalf("duplicate raw --flag val pair corrupted argv: %v", rpPair.Argv)
	}

	// Identical raw --flag val pair deduplicates cleanly.
	rpPairDup, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--custom-opt", "alpha", "--custom-opt", "alpha"},
	})
	if err != nil {
		t.Fatalf("Compile identical pair: %v", err)
	}
	if countArg(rpPairDup.Argv, "--custom-opt") != 1 || countArg(rpPairDup.Argv, "alpha") != 1 {
		t.Fatalf("identical raw --flag val pair not deduplicated: %v", rpPairDup.Argv)
	}

	// Duplicate boolean flag followed by positional arg must not eat the positional arg.
	rpBoolPos, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--jinja", "pos1", "--jinja", "pos2"},
	})
	if err != nil {
		t.Fatalf("Compile bool+pos: %v", err)
	}
	if countArg(rpBoolPos.Argv, "pos1") != 1 || countArg(rpBoolPos.Argv, "pos2") != 1 {
		t.Fatalf("duplicate boolean flag ate positional arg: %v", rpBoolPos.Argv)
	}
	if countArg(rpBoolPos.Argv, "--jinja") != 1 {
		t.Fatalf("expected --jinja deduplicated cleanly while preserving positional args: %v", rpBoolPos.Argv)
	}

	// Standalone duplicate boolean flag deduplicates without eating a later positional arg.
	rpBoolStandalone, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--jinja", "--jinja", "trailing-pos"},
	})
	if err != nil {
		t.Fatalf("Compile standalone bool: %v", err)
	}
	if countArg(rpBoolStandalone.Argv, "--jinja") != 1 || countArg(rpBoolStandalone.Argv, "trailing-pos") != 1 {
		t.Fatalf("standalone duplicate bool corrupted argv: %v", rpBoolStandalone.Argv)
	}
}

func countArg(argv []string, target string) int {
	n := 0
	for _, a := range argv {
		if a == target {
			n++
		}
	}
	return n
}
