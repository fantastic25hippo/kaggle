package plan_test

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

func TestValidateLocalDiagnosticsAndArchivedModel(t *testing.T) {
	dir := makeBundleDir(t)
	writeJSON(t, filepath.Join(dir, "models", "archive", "old-model.json"), map[string]any{
		"schema_version":     2,
		"id":                 "archived-m",
		"display_name":       "Archived M",
		"served_model_id":    "archived-m",
		"status":             "archived",
		"compatible_engines": []string{"eng-gguf"},
		"artifact": map[string]any{
			"format":            "gguf",
			"url":               "https://example.invalid/old.gguf",
			"files":             []map[string]any{{"path": "old.gguf", "sha256": shaA, "size_bytes": 1000, "magic_hex": "47475546"}},
			"kaggle_dataset":    "",
			"kaggle_input_path": "",
			"verify_mode":       "fast_size_magic",
		},
		"memory_budget": map[string]any{
			"weights_bytes":        1000,
			"max_n_ctx":            32768,
			"recommended_n_ctx":    8192,
			"default_max_tokens":   2048,
			"max_vram_per_gpu_mib": 12000,
		},
		"capabilities":     map[string]any{"reasoning": false, "tool_calling": true, "input": []string{"text"}},
		"engine_overrides": map[string]any{},
	})

	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	if err := plan.ValidateLocal(b, plan.Request{ModelID: "m1"}); err != nil {
		t.Fatalf("expected valid local preflight, got: %v", err)
	}

	cases := []struct {
		name      string
		req       plan.Request
		wantSubs  []string
		forbidSub string
	}{
		{
			name:     "unknown_hardware",
			req:      plan.Request{HardwareID: "bad-hw", ModelID: "m1"},
			wantSubs: []string{"unknown hardware", "valid hardware: t4x2"},
		},
		{
			name:     "unknown_engine",
			req:      plan.Request{EngineID: "bad-eng", ModelID: "m1"},
			wantSubs: []string{"unknown engine", "valid engines: eng-gguf, eng-safe"},
		},
		{
			name:     "unknown_suite",
			req:      plan.Request{SuiteID: "bad-suite", ModelID: "m1"},
			wantSubs: []string{"unknown suite", "valid suites: coding"},
		},
		{
			name:     "unknown_model",
			req:      plan.Request{ModelID: "nonexistent"},
			wantSubs: []string{"unknown model", "valid models: m-safe, m1, m2"},
		},
		{
			name:     "archived_model",
			req:      plan.Request{ModelID: "archived-m"},
			wantSubs: []string{"archived", "m1"},
		},
		{
			name:     "engine_mismatch_lists_compatible",
			req:      plan.Request{EngineID: "eng-safe", ModelID: "m1"},
			wantSubs: []string{"not compatible", "compatible engines: eng-gguf"},
		},
		{
			name:      "ctx_too_small_reports_flag_and_range",
			req:       plan.Request{ModelID: "m1", CtxOverride: 100},
			wantSubs:  []string{"--ctx", "[512, 65536]"},
			forbidSub: "ctx_size",
		},
		{
			name:     "disallowed_kv_type",
			req:      plan.Request{ModelID: "m1", ParamOverrides: map[string]any{"kv_type": "bf16"}},
			wantSubs: []string{"kv_type", "disallowed"},
		},
		{
			name:     "parallel_slots_unsupported",
			req:      plan.Request{EngineID: "eng-safe", ModelID: "m-safe", ParallelSlotsOverride: 2},
			wantSubs: []string{"parallel_slots"},
		},
		{
			name:     "tos_violation",
			req:      plan.Request{ModelID: "m1", ExtraArgs: []string{"cloudflared"}},
			wantSubs: []string{"ToS"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := plan.ValidateLocal(b, tc.req)
			if err == nil {
				t.Fatalf("expected error, got nil")
			}
			for _, sub := range tc.wantSubs {
				if !strings.Contains(err.Error(), sub) {
					t.Fatalf("error %q missing %q", err.Error(), sub)
				}
			}
			if tc.forbidSub != "" && strings.Contains(err.Error(), tc.forbidSub) {
				t.Fatalf("error %q should not contain %q", err.Error(), tc.forbidSub)
			}
		})
	}
}

func TestValidateLocalNoFalsePositiveUnderP2PDependentRule(t *testing.T) {
	dir := makeBundleDir(t)
	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	// draft-dflash is incompatible with split_mode=tensor (from p2p_overrides["true"])
	// but valid with split_mode=layer (from p2p_overrides["false"]).
	req := plan.Request{
		ModelID:        "m2",
		ParamOverrides: map[string]any{"spec_type": "draft-dflash"},
	}
	if err := plan.ValidateLocal(b, req); err != nil {
		t.Fatalf("ValidateLocal should accept P2P-dependent combo valid under p2p=false, got: %v", err)
	}
	reqTrue := req
	reqTrue.LiveP2P = true
	if _, err := plan.Compile(b, reqTrue); err == nil {
		t.Fatalf("expected Compile(LiveP2P=true) to reject draft-dflash + tensor split_mode")
	}
	reqFalse := req
	reqFalse.LiveP2P = false
	if _, err := plan.Compile(b, reqFalse); err != nil {
		t.Fatalf("expected Compile(LiveP2P=false) to succeed, got: %v", err)
	}
}
