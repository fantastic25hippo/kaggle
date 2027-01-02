package config_test

import (
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestBundleLookupDiagnosticsAndArchivedModel(t *testing.T) {
	dir := makeValidConfigsDir(t)
	// Add a second engine and model to verify sorted valid IDs.
	writeJSON(t, filepath.Join(dir, "engines", "eng-b.json"), map[string]any{
		"schema_version":            2,
		"id":                        "eng-b",
		"kind":                      "llamacpp",
		"version":                   "v2",
		"commit":                    "def5678",
		"artifact_formats":          []string{"gguf"},
		"allowed_kv_types_by_arch":  map[string][]string{"sm_75": {"f16"}},
		"disallowed_dtypes_by_arch": map[string][]string{"sm_75": {"bf16"}},
		"artifacts": map[string]any{
			"kaggle_dataset":     "",
			"kaggle_input_path":  "",
			"kaggle_binary_path": "bin/server",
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
			"default_args": []string{"--host", "127.0.0.1"},
			"default_env":  map[string]string{},
			"flag_map":     map[string][]string{"kv_type": {"-ctk", "-ctv"}},
		},
		"p2p_overrides": map[string]any{"true": map[string]any{}, "false": map[string]any{}},
		"metric_map":    map[string]string{},
		"capabilities":  map[string]bool{"tensor_split": true, "spec_decode": false, "parallel_slots": true},
	})

	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	if _, err := b.LookupHardware("bad-hw"); err == nil || !strings.Contains(err.Error(), "valid hardware: hw-a") {
		t.Fatalf("LookupHardware err=%v, want valid hardware list", err)
	}
	if _, err := b.LookupEngine("bad-eng"); err == nil || !strings.Contains(err.Error(), "valid engines: eng-a, eng-b") {
		t.Fatalf("LookupEngine err=%v, want sorted valid engines", err)
	}
	if _, err := b.LookupSuite("bad-suite"); err == nil || !strings.Contains(err.Error(), "valid suites: suite-a") {
		t.Fatalf("LookupSuite err=%v, want valid suites", err)
	}
	if _, err := b.LookupModel("bad-model"); err == nil || !strings.Contains(err.Error(), "valid models: model-a") {
		t.Fatalf("LookupModel err=%v, want valid models", err)
	}
	if _, err := b.LookupModel("model-old"); err == nil || !strings.Contains(err.Error(), "archived") || !strings.Contains(err.Error(), "model-a") {
		t.Fatalf("LookupModel archived err=%v, want archived hint and active models", err)
	}
	if _, _, err := b.VRAMLimits("bad-hw", "suite-a"); err == nil || !strings.Contains(err.Error(), "valid hardware: hw-a") {
		t.Fatalf("VRAMLimits bad hw err=%v", err)
	}
	if _, _, err := b.VRAMLimits("hw-a", "bad-suite"); err == nil || !strings.Contains(err.Error(), "valid suites: suite-a") {
		t.Fatalf("VRAMLimits bad suite err=%v", err)
	}
}

func TestLoadMissingDefaultsActionableError(t *testing.T) {
	missingDir := filepath.Join(t.TempDir(), "does-not-exist")
	_, err := config.Load(missingDir, config.LoadOptions{})
	if err == nil {
		t.Fatal("expected error for missing configs/defaults.json")
	}
	if !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("expected wrapped os.ErrNotExist, got %v", err)
	}
	for _, want := range []string{filepath.Join(missingDir, "defaults.json"), "--configs-dir", "KGRUN_CONFIGS_DIR"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("missing defaults error %q does not contain %q", err.Error(), want)
		}
	}
}

func TestValidateHardwarePerFieldErrors(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(m map[string]any)
		wantSub string
	}{
		{"schema_version", func(m map[string]any) { m["schema_version"] = 1 }, "schema_version"},
		{"empty_id", func(m map[string]any) { m["id"] = "" }, "hardware id"},
		{"empty_arch", func(m map[string]any) { m["arch"] = "" }, "hardware arch"},
		{"gpu_count", func(m map[string]any) { m["gpu_count"] = 0 }, "gpu_count"},
		{"vram_per_gpu_mib", func(m map[string]any) { m["vram_per_gpu_mib"] = 0 }, "vram_per_gpu_mib"},
		{"vram_safety_headroom_mib", func(m map[string]any) { m["vram_safety_headroom_mib"] = -1 }, "vram_safety_headroom_mib"},
		{"safety_ceiling", func(m map[string]any) { m["vram_safety_headroom_mib"] = 14911 }, "must be less than vram_per_gpu_mib"},
		{"roofline_field", func(m map[string]any) { m["pure_read_bw_gb_s_per_gpu"] = -1.0 }, "pure_read_bw_gb_s_per_gpu"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := makeValidConfigsDir(t)
			hw := map[string]any{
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
			}
			tc.mutate(hw)
			writeJSON(t, filepath.Join(dir, "hardware", "hw-a.json"), hw)
			_, err := config.Load(dir, config.LoadOptions{})
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got %v", tc.wantSub, err)
			}
		})
	}
}

func TestValidateModelPerFieldErrorsAndPlainSpecTypeWording(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(m map[string]any)
		wantSub string
	}{
		{"schema_version", func(m map[string]any) { m["schema_version"] = 1 }, "model schema_version"},
		{"empty_id", func(m map[string]any) { m["id"] = "" }, "model id"},
		{"empty_served_model_id", func(m map[string]any) { m["served_model_id"] = "" }, "served_model_id"},
		{"max_n_ctx", func(m map[string]any) { m["memory_budget"].(map[string]any)["max_n_ctx"] = 256 }, "memory_budget.max_n_ctx"},
		{"recommended_n_ctx_low", func(m map[string]any) { m["memory_budget"].(map[string]any)["recommended_n_ctx"] = 256 }, "memory_budget.recommended_n_ctx"},
		{"recommended_exceeds_max", func(m map[string]any) { m["memory_budget"].(map[string]any)["recommended_n_ctx"] = 99999 }, "exceeds memory_budget.max_n_ctx"},
		{"max_vram_per_gpu_mib", func(m map[string]any) { m["memory_budget"].(map[string]any)["max_vram_per_gpu_mib"] = 0 }, "memory_budget.max_vram_per_gpu_mib"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			dir := makeValidConfigsDir(t)
			model := map[string]any{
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
				"capabilities":     map[string]any{"reasoning": true, "tool_calling": true, "input": []string{"text"}},
				"engine_overrides": map[string]any{},
			}
			tc.mutate(model)
			writeJSON(t, filepath.Join(dir, "models", "model-a.json"), model)
			_, err := config.Load(dir, config.LoadOptions{})
			if err == nil || !strings.Contains(err.Error(), tc.wantSub) {
				t.Fatalf("expected error containing %q, got %v", tc.wantSub, err)
			}
		})
	}

	// ValidateArchParams plain-language unsupported spec_type error.
	hw := config.Hardware{Arch: "sm_75"}
	eng := config.Engine{}
	for _, badSpec := range []string{"ngram-simple", "ngram-map-k4v"} {
		err := config.ValidateArchParams(hw, eng, map[string]any{"spec_type": badSpec}, nil, nil)
		if err == nil {
			t.Fatalf("spec_type=%q: expected error", badSpec)
		}
		if !strings.Contains(err.Error(), "unsupported") || strings.Contains(err.Error(), "killed") {
			t.Fatalf("spec_type=%q: expected plain 'unsupported' wording without 'killed', got %q", badSpec, err.Error())
		}
	}
}
