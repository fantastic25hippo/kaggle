package config_test

import (
	"encoding/json"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestExportPiProviderSynthetic(t *testing.T) {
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
			"kaggle_dataset":     "",
			"kaggle_input_path":  "",
			"kaggle_binary_path": "bin/srv",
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
			"default_args": []string{"--host", "127.0.0.1", "--port", "8080"},
			"default_env":  map[string]string{},
			"flag_map":     map[string][]string{"kv_type": {"-ctk", "-ctv"}},
		},
		"p2p_overrides": map[string]any{"true": map[string]any{}, "false": map[string]any{}},
		"metric_map":    map[string]string{},
		"capabilities":  map[string]bool{"tensor_split": true, "spec_decode": false, "parallel_slots": true},
	})
	writeJSON(t, filepath.Join(dir, "suites", "suite-a.json"), map[string]any{
		"schema_version":            2,
		"id":                        "suite-a",
		"fixture_id":                "fix-1",
		"fixture_sha256":            nil,
		"tool_call_max_tokens":      512,
		"min_tool_parity":           "10/10",
		"min_soak_turns":            20,
		"experimental_vram_bar_mib": 13887,
	})
	mkModel := func(id, name, status string, ctx, maxTok int) map[string]any {
		return map[string]any{
			"schema_version":     2,
			"id":                 id,
			"display_name":       name,
			"served_model_id":    id,
			"status":             status,
			"compatible_engines": []string{"eng-a"},
			"artifact": map[string]any{
				"format":            "gguf",
				"url":               "https://example.invalid/" + id + ".gguf",
				"files":             []map[string]any{{"path": id + ".gguf", "sha256": testSHA, "size_bytes": 1024, "magic_hex": "47475546"}},
				"kaggle_dataset":    "",
				"kaggle_input_path": id + ".gguf",
				"verify_mode":       "fast_size_magic",
			},
			"memory_budget": map[string]any{
				"weights_bytes":        1024,
				"max_n_ctx":            ctx,
				"recommended_n_ctx":    ctx,
				"default_max_tokens":   maxTok,
				"max_vram_per_gpu_mib": 13887,
			},
			"capabilities": map[string]any{
				"reasoning":    true,
				"tool_calling": true,
				"input":        []string{"text"},
			},
			"engine_overrides": map[string]any{},
		}
	}
	writeJSON(t, filepath.Join(dir, "models", "z-model.json"), mkModel("z-model", "Model Z", "experimental", 65536, 16384))
	writeJSON(t, filepath.Join(dir, "models", "a-model.json"), mkModel("a-model", "Model A", "active", 32768, 8192))
	writeJSON(t, filepath.Join(dir, "models", "archive", "old-model.json"), mkModel("old-model", "Old Model", "archived", 16384, 4096))

	// Default excludes archived and sorts by ID.
	b, err := config.Load(dir, config.LoadOptions{IncludeArchived: false})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	got, err := config.ExportPiProvider(b, config.PiExportOptions{IncludeArchived: false})
	if err != nil {
		t.Fatalf("ExportPiProvider: %v", err)
	}
	if got.BaseURL != "http://127.0.0.1:18080/v1" || got.APIKey != "kgrun-local" || got.API != "openai-completions" || got.AuthHeader {
		t.Fatalf("unexpected provider header: %+v", got)
	}
	wantIDs := []string{"a-model", "z-model"}
	var gotIDs []string
	for _, m := range got.Models {
		gotIDs = append(gotIDs, m.ID)
	}
	if !reflect.DeepEqual(gotIDs, wantIDs) {
		t.Fatalf("model IDs = %v, want %v", gotIDs, wantIDs)
	}

	// Verify camelCase JSON tags.
	raw, err := json.Marshal(got)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	m0 := doc["models"].([]any)[0].(map[string]any)
	for _, k := range []string{"id", "name", "reasoning", "input", "contextWindow", "maxTokens", "cost"} {
		if _, ok := m0[k]; !ok {
			t.Fatalf("missing JSON key %q in %v", k, m0)
		}
	}
	cost := m0["cost"].(map[string]any)
	for _, k := range []string{"input", "output", "cacheRead", "cacheWrite"} {
		if _, ok := cost[k]; !ok {
			t.Fatalf("missing cost JSON key %q in %v", k, cost)
		}
	}

	// IncludeArchived: true includes archived model.
	bAll, err := config.Load(dir, config.LoadOptions{IncludeArchived: true})
	if err != nil {
		t.Fatalf("Load(IncludeArchived): %v", err)
	}
	gotAll, err := config.ExportPiProvider(bAll, config.PiExportOptions{IncludeArchived: true})
	if err != nil {
		t.Fatalf("ExportPiProvider(IncludeArchived): %v", err)
	}
	if len(gotAll.Models) != 3 {
		t.Fatalf("got %d models with IncludeArchived, want 3", len(gotAll.Models))
	}
}

func TestExportPiProviderNilBundle(t *testing.T) {
	if _, err := config.ExportPiProvider(nil, config.PiExportOptions{}); err == nil {
		t.Fatalf("expected error for nil bundle")
	}
}

func TestExportPiProviderProxyListenAndBearerAuth(t *testing.T) {
	dir := t.TempDir()
	writeSyncPiConfigs(t, dir)
	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	// Custom IPv4 loopback listen + BearerAuth.
	got, err := config.ExportPiProvider(b, config.PiExportOptions{
		ProxyListen: "127.0.0.1:19090",
		BearerAuth:  true,
	})
	if err != nil {
		t.Fatalf("ExportPiProvider custom ipv4: %v", err)
	}
	if got.BaseURL != "http://127.0.0.1:19090/v1" {
		t.Fatalf("BaseURL = %q, want http://127.0.0.1:19090/v1", got.BaseURL)
	}
	if got.APIKey != "KGRUN_BEARER_TOKEN" || !got.AuthHeader {
		t.Fatalf("BearerAuth header mismatch: APIKey=%q AuthHeader=%v", got.APIKey, got.AuthHeader)
	}

	// Custom IPv6 loopback listen without BearerAuth.
	got6, err := config.ExportPiProvider(b, config.PiExportOptions{
		ProxyListen: "[::1]:19091",
		BearerAuth:  false,
	})
	if err != nil {
		t.Fatalf("ExportPiProvider custom ipv6: %v", err)
	}
	if got6.BaseURL != "http://[::1]:19091/v1" {
		t.Fatalf("BaseURL = %q, want http://[::1]:19091/v1", got6.BaseURL)
	}
	if got6.APIKey != "kgrun-local" || got6.AuthHeader {
		t.Fatalf("default auth mismatch: APIKey=%q AuthHeader=%v", got6.APIKey, got6.AuthHeader)
	}

	// Non-loopback and malformed listen addresses must be rejected.
	for _, bad := range []string{"0.0.0.0:18080", "192.168.1.5:18080", "localhost:18080", "not-an-addr"} {
		if _, err := config.ExportPiProvider(b, config.PiExportOptions{ProxyListen: bad}); err == nil {
			t.Fatalf("expected error for non-loopback ProxyListen %q", bad)
		}
	}
}
