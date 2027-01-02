package config_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

const testSHA = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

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

func makeValidConfigsDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	writeJSON(t, filepath.Join(dir, "defaults.json"), map[string]any{
		"schema_version":   2,
		"default_hardware": "hw-a",
		"default_engine":   "eng-a",
		"default_model":    nil,
		"default_suite":    "suite-a",
		"proxy_listen":     "127.0.0.1:18080",
		"provider_id":      "kaggle",
	})
	writeJSON(t, filepath.Join(dir, "hardware", "hw-a.json"), map[string]any{
		"schema_version":           2,
		"id":                       "hw-a",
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
	writeJSON(t, filepath.Join(dir, "engines", "eng-a.json"), map[string]any{
		"schema_version":            2,
		"id":                        "eng-a",
		"kind":                      "llamacpp",
		"version":                   "v1",
		"commit":                    "abc1234",
		"artifact_formats":          []string{"gguf"},
		"allowed_kv_types_by_arch":  map[string][]string{"sm_75": {"f16"}},
		"disallowed_dtypes_by_arch": map[string][]string{"sm_75": {"bf16"}},
		"artifacts": map[string]any{
			"kaggle_dataset":     "owner/eng-a",
			"kaggle_input_path":  "/kaggle/input/eng-a/eng.tar.gz",
			"kaggle_binary_path": "bin/server",
			"hf_url":             "https://huggingface.co/owner/repo/resolve/main/eng.tar.gz",
			"archive_sha256":     testSHA,
			"binary_sha256":      "",
		},
		"runtime": map[string]any{
			"health_path":  "/health",
			"metrics_path": "/metrics",
			"openai_base":  "/v1",
			"stderr_sink":  "file",
			"defaults": map[string]any{
				"flash_attn":     "on",
				"kv_type":        "f16",
				"parallel_slots": 1,
			},
			"default_args": []string{"--host", "127.0.0.1", "--port", "8080", "--metrics"},
			"default_env":  map[string]string{},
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
				"alias":          {"--alias"},
				"compute_dtype":  {"--dtype"},
			},
		},
		"p2p_overrides": map[string]any{
			"true":  map[string]any{},
			"false": map[string]any{},
		},
		"metric_map":   map[string]string{"draft_tokens": "engine:draft_total"},
		"capabilities": map[string]bool{"tensor_split": true, "spec_decode": true, "parallel_slots": true},
	})
	writeJSON(t, filepath.Join(dir, "suites", "suite-a.json"), map[string]any{
		"schema_version":            2,
		"id":                        "suite-a",
		"fixture_id":                "coding-v1",
		"fixture_sha256":            nil,
		"tool_call_max_tokens":      512,
		"min_tool_parity":           "30/30",
		"min_soak_turns":            105,
		"experimental_vram_bar_mib": 13887,
	})
	writeJSON(t, filepath.Join(dir, "models", "model-a.json"), map[string]any{
		"schema_version":     2,
		"id":                 "model-a",
		"display_name":       "Model A",
		"served_model_id":    "model-a",
		"status":             "experimental",
		"compatible_engines": []string{"eng-a"},
		"artifact": map[string]any{
			"format": "gguf",
			"url":    "https://example.invalid/model-a.gguf",
			"files": []map[string]any{{
				"path":       "model-a.gguf",
				"sha256":     testSHA,
				"size_bytes": 1024,
				"magic_hex":  "47475546",
			}},
			"kaggle_dataset":    "owner/model-a",
			"kaggle_input_path": "/kaggle/input/model-a/model-a.gguf",
			"verify_mode":       "fast_size_magic",
		},
		"memory_budget": map[string]any{
			"weights_bytes":        1024,
			"max_n_ctx":            65536,
			"recommended_n_ctx":    16384,
			"default_max_tokens":   4096,
			"max_vram_per_gpu_mib": 13887,
		},
		"capabilities": map[string]any{
			"reasoning":    true,
			"tool_calling": true,
			"input":        []string{"text"},
		},
		"engine_overrides": map[string]any{
			"llamacpp": map[string]any{
				"params": map[string]any{
					"split_mode":     "layer",
					"ubatch":         512,
					"kv_type":        "f16",
					"parallel_slots": 1,
				},
				"extra_args": []string{"--jinja"},
				"env":        map[string]string{},
			},
		},
	})
	writeJSON(t, filepath.Join(dir, "models", "archive", "model-old.json"), map[string]any{
		"schema_version":     2,
		"id":                 "model-old",
		"display_name":       "Old Model",
		"served_model_id":    "model-old",
		"status":             "archived",
		"compatible_engines": []string{"eng-a"},
		"artifact": map[string]any{
			"format": "gguf",
			"url":    "https://example.invalid/model-old.gguf",
			"files": []map[string]any{{
				"path":       "model-old.gguf",
				"sha256":     testSHA,
				"size_bytes": 512,
				"magic_hex":  "47475546",
			}},
			"kaggle_dataset":    "",
			"kaggle_input_path": "",
			"verify_mode":       "fast_size_magic",
		},
		"memory_budget": map[string]any{
			"weights_bytes":        512,
			"max_n_ctx":            32768,
			"recommended_n_ctx":    8192,
			"default_max_tokens":   2048,
			"max_vram_per_gpu_mib": 12000,
		},
		"capabilities": map[string]any{
			"reasoning":    false,
			"tool_calling": true,
			"input":        []string{"text"},
		},
		"engine_overrides": map[string]any{},
	})
	return dir
}

func TestLoadValidAndArchiveOption(t *testing.T) {
	dir := makeValidConfigsDir(t)

	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	if _, ok := b.Models["model-a"]; !ok {
		t.Fatalf("expected model-a loaded")
	}
	if _, ok := b.Models["model-old"]; ok {
		t.Fatalf("expected archived model excluded by default")
	}
	if got := b.Hardware["hw-a"].SafetyCeilingMiB(); got != 13887 {
		t.Fatalf("SafetyCeilingMiB=%d, want 13887", got)
	}
	safety, bar, err := b.VRAMLimits("hw-a", "suite-a")
	if err != nil || safety != 13887 || bar != 13887 {
		t.Fatalf("VRAMLimits=(%d,%d,%v), want (13887,13887,nil)", safety, bar, err)
	}

	bArch, err := config.Load(dir, config.LoadOptions{IncludeArchived: true})
	if err != nil {
		t.Fatalf("Load IncludeArchived: %v", err)
	}
	if _, ok := bArch.Models["model-old"]; !ok {
		t.Fatalf("expected archived model included with IncludeArchived=true")
	}
}

func TestLoadRejectsUnknownFieldAndBadSchemaVersion(t *testing.T) {
	dir := makeValidConfigsDir(t)
	writeJSON(t, filepath.Join(dir, "defaults.json"), map[string]any{
		"schema_version":   2,
		"default_hardware": "hw-a",
		"default_engine":   "eng-a",
		"default_model":    nil,
		"default_suite":    "suite-a",
		"proxy_listen":     "127.0.0.1:18080",
		"provider_id":      "kaggle",
		"bogus_field":      true,
	})
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil {
		t.Fatalf("expected unknown field error")
	}

	dir2 := makeValidConfigsDir(t)
	writeJSON(t, filepath.Join(dir2, "suites", "suite-a.json"), map[string]any{
		"schema_version":            1,
		"id":                        "suite-a",
		"fixture_id":                "coding-v1",
		"fixture_sha256":            nil,
		"tool_call_max_tokens":      512,
		"min_tool_parity":           "30/30",
		"min_soak_turns":            105,
		"experimental_vram_bar_mib": 13887,
	})
	if _, err := config.Load(dir2, config.LoadOptions{}); err == nil {
		t.Fatalf("expected schema_version error")
	}
}

func TestLoadRejectsForeignKeysAndInactiveDefaultModel(t *testing.T) {
	dir := makeValidConfigsDir(t)
	m := "model-a" // status is experimental, not active
	writeJSON(t, filepath.Join(dir, "defaults.json"), map[string]any{
		"schema_version":   2,
		"default_hardware": "hw-a",
		"default_engine":   "eng-a",
		"default_model":    m,
		"default_suite":    "suite-a",
		"proxy_listen":     "127.0.0.1:18080",
		"provider_id":      "kaggle",
	})
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil || !strings.Contains(err.Error(), "active") {
		t.Fatalf("expected non-active default_model error, got: %v", err)
	}

	dir2 := makeValidConfigsDir(t)
	writeJSON(t, filepath.Join(dir2, "defaults.json"), map[string]any{
		"schema_version":   2,
		"default_hardware": "hw-missing",
		"default_engine":   "eng-a",
		"default_model":    nil,
		"default_suite":    "suite-a",
		"proxy_listen":     "127.0.0.1:18080",
		"provider_id":      "kaggle",
	})
	if _, err := config.Load(dir2, config.LoadOptions{}); err == nil {
		t.Fatalf("expected missing default_hardware error")
	}
}

func TestLoadRejectsVRAMSafetyCeilingAndBF16AndStderrPipe(t *testing.T) {
	// Exceeds hardware safety ceiling 13887 MiB
	dir := makeValidConfigsDir(t)
	p := filepath.Join(dir, "models", "model-a.json")
	raw, _ := os.ReadFile(p)
	var m map[string]any
	_ = json.Unmarshal(raw, &m)
	m["memory_budget"].(map[string]any)["max_vram_per_gpu_mib"] = 14337
	writeJSON(t, p, m)
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil || !strings.Contains(err.Error(), "13887") {
		t.Fatalf("expected VRAM ceiling error, got: %v", err)
	}

	// BF16 on sm_75 rejected
	dir2 := makeValidConfigsDir(t)
	p2 := filepath.Join(dir2, "models", "model-a.json")
	raw2, _ := os.ReadFile(p2)
	var m2 map[string]any
	_ = json.Unmarshal(raw2, &m2)
	m2["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)["params"].(map[string]any)["compute_dtype"] = "bf16"
	writeJSON(t, p2, m2)
	if _, err := config.Load(dir2, config.LoadOptions{}); err == nil || !strings.Contains(strings.ToLower(err.Error()), "bf16") {
		t.Fatalf("expected sm_75 bf16 rejection, got: %v", err)
	}

	// stderr_sink != file rejected
	dir3 := makeValidConfigsDir(t)
	p3 := filepath.Join(dir3, "engines", "eng-a.json")
	raw3, _ := os.ReadFile(p3)
	var e3 map[string]any
	_ = json.Unmarshal(raw3, &e3)
	e3["runtime"].(map[string]any)["stderr_sink"] = "pipe"
	writeJSON(t, p3, e3)
	if _, err := config.Load(dir3, config.LoadOptions{}); err == nil {
		t.Fatalf("expected stderr_sink != file error")
	}
}

func TestLoadRejectsNonLoopbackAndToSViolations(t *testing.T) {
	dir := makeValidConfigsDir(t)
	writeJSON(t, filepath.Join(dir, "defaults.json"), map[string]any{
		"schema_version":   2,
		"default_hardware": "hw-a",
		"default_engine":   "eng-a",
		"default_model":    nil,
		"default_suite":    "suite-a",
		"proxy_listen":     "0.0.0.0:18080",
		"provider_id":      "kaggle",
	})
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil {
		t.Fatalf("expected non-loopback proxy_listen error")
	}

	dir2 := makeValidConfigsDir(t)
	p2 := filepath.Join(dir2, "models", "model-a.json")
	raw2, _ := os.ReadFile(p2)
	var m2 map[string]any
	_ = json.Unmarshal(raw2, &m2)
	m2["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)["extra_args"] = []string{"ngrok", "http", "8080"}
	writeJSON(t, p2, m2)
	if _, err := config.Load(dir2, config.LoadOptions{}); err == nil {
		t.Fatalf("expected ToS violation error")
	}
}

func TestLoadFormatPolymorphismAndArtifactValidation(t *testing.T) {
	dir := makeValidConfigsDir(t)
	// Add incompatible format
	writeJSON(t, filepath.Join(dir, "models", "bad-fmt.json"), map[string]any{
		"schema_version":     2,
		"id":                 "bad-fmt",
		"display_name":       "Bad Format",
		"served_model_id":    "bad-fmt",
		"status":             "experimental",
		"compatible_engines": []string{"eng-a"},
		"artifact": map[string]any{
			"format": "safetensors_dir",
			"url":    "https://example.invalid/bad/",
			"files": []map[string]any{{
				"path":       "model-00001-of-00002.safetensors",
				"sha256":     testSHA,
				"size_bytes": 100,
			}},
			"kaggle_dataset":    "",
			"kaggle_input_path": "",
			"verify_mode":       "sha256",
		},
		"memory_budget": map[string]any{
			"weights_bytes":        100,
			"max_n_ctx":            8192,
			"recommended_n_ctx":    4096,
			"default_max_tokens":   512,
			"max_vram_per_gpu_mib": 8000,
		},
		"capabilities":     map[string]any{"reasoning": false, "tool_calling": false, "input": []string{"text"}},
		"engine_overrides": map[string]any{},
	})
	if _, err := config.Load(dir, config.LoadOptions{}); err == nil {
		t.Fatalf("expected format incompatibility error")
	}
}

func TestHardwareRooflinesAndModelActiveGeometry(t *testing.T) {
	// Verify repo configs carry exact MEASURED values.
	repoBundle, err := config.Load(filepath.Join("..", "..", "configs"), config.LoadOptions{IncludeArchived: true})
	if err != nil {
		t.Fatalf("Load repo configs: %v", err)
	}
	hw := repoBundle.Hardware["t4x2"]
	if hw.PureReadBWGBSPerGPU != 277.4 || hw.PureReadBWGBSDual != 554.93 || hw.FP16C16FTFLOPSDual != 78.07 || hw.FP16C32FTFLOPSDual != 65.39 {
		t.Fatalf("unexpected t4x2 rooflines: %+v", hw)
	}
	qwen := repoBundle.Models["qwen3.6-35b-a3b-ud-q4km"]
	if qwen.ActiveBytesPerTok == nil || *qwen.ActiveBytesPerTok != 2626200000 {
		t.Fatalf("unexpected active_bytes_per_tok: %v", qwen.ActiveBytesPerTok)
	}
	if qwen.ActiveGFLOPsPerTok == nil || *qwen.ActiveGFLOPsPerTok != 5.893 {
		t.Fatalf("unexpected active_gflops_per_tok: %v", qwen.ActiveGFLOPsPerTok)
	}

	// Omitted rooflines and active geometry validate cleanly.
	mutateHW := func(fn func(map[string]any)) error {
		dir := makeValidConfigsDir(t)
		p := filepath.Join(dir, "hardware", "hw-a.json")
		raw, _ := os.ReadFile(p)
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		fn(m)
		writeJSON(t, p, m)
		_, err := config.Load(dir, config.LoadOptions{})
		return err
	}
	if err := mutateHW(func(m map[string]any) {}); err != nil {
		t.Fatalf("omitted rooflines should pass: %v", err)
	}
	for _, field := range []string{"pure_read_bw_gb_s_per_gpu", "pure_read_bw_gb_s_dual", "fp16_c16f_tflops_dual", "fp16_c32f_tflops_dual"} {
		if err := mutateHW(func(m map[string]any) { m[field] = -1.0 }); err == nil {
			t.Fatalf("expected error for negative %s", field)
		}
	}
	if err := mutateHW(func(m map[string]any) {
		m["pure_read_bw_gb_s_per_gpu"] = 300.0
		m["pure_read_bw_gb_s_dual"] = 200.0
	}); err == nil {
		t.Fatalf("expected error for dual < per-GPU bandwidth")
	}

	mutateModel := func(fn func(map[string]any)) error {
		dir := makeValidConfigsDir(t)
		p := filepath.Join(dir, "models", "model-a.json")
		raw, _ := os.ReadFile(p)
		var m map[string]any
		_ = json.Unmarshal(raw, &m)
		fn(m)
		writeJSON(t, p, m)
		_, err := config.Load(dir, config.LoadOptions{})
		return err
	}
	if err := mutateModel(func(m map[string]any) {}); err != nil {
		t.Fatalf("omitted active geometry should pass: %v", err)
	}
	for _, bad := range []any{0, -100} {
		if err := mutateModel(func(m map[string]any) { m["active_bytes_per_tok"] = bad }); err == nil {
			t.Fatalf("expected error for active_bytes_per_tok=%v", bad)
		}
	}
	for _, bad := range []any{0.0, -1.5} {
		if err := mutateModel(func(m map[string]any) { m["active_gflops_per_tok"] = bad }); err == nil {
			t.Fatalf("expected error for active_gflops_per_tok=%v", bad)
		}
	}
}

func TestValidateArchParamsDraftDflashTensorSplit(t *testing.T) {
	hw := config.Hardware{Arch: "sm_75"}
	eng := config.Engine{}
	badCases := []struct {
		name   string
		params map[string]any
		args   []string
	}{
		{"params both", map[string]any{"spec_type": "draft-dflash", "split_mode": "tensor"}, nil},
		{"param spec + -sm tensor", map[string]any{"spec_type": "draft-dflash"}, []string{"-sm", "tensor"}},
		{"param tensor + arg draft-dflash", map[string]any{"split_mode": "tensor"}, []string{"--spec-type", "draft-dflash"}},
		{"args --split-mode tensor", nil, []string{"--spec-type=draft-dflash", "--split-mode", "tensor"}},
		{"args -sm=tensor", nil, []string{"draft-dflash", "-sm=tensor"}},
	}
	for _, tc := range badCases {
		if err := config.ValidateArchParams(hw, eng, tc.params, tc.args, nil); err == nil || !strings.Contains(err.Error(), "draft-dflash") {
			t.Fatalf("%s: expected draft-dflash error, got %v", tc.name, err)
		}
	}
	goodCases := []struct {
		name   string
		params map[string]any
		args   []string
	}{
		{"draft-dflash + layer param", map[string]any{"spec_type": "draft-dflash", "split_mode": "layer"}, nil},
		{"draft-dflash + -sm layer", nil, []string{"--spec-type", "draft-dflash", "-sm", "layer"}},
		{"tensor param alone", map[string]any{"split_mode": "tensor"}, nil},
		{"-sm tensor alone", nil, []string{"-sm", "tensor"}},
	}
	for _, tc := range goodCases {
		if err := config.ValidateArchParams(hw, eng, tc.params, tc.args, nil); err != nil {
			t.Fatalf("%s: expected valid, got %v", tc.name, err)
		}
	}
}
