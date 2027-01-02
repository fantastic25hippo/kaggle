package config_test

import (
	"encoding/json"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func TestValidateArchParamsDraftDflashCapabilityGate(t *testing.T) {
	t.Parallel()
	hw := config.Hardware{Arch: "sm_75"}

	cases := []struct {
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

	engDisabled := config.Engine{
		ID:           "llamacpp-unpatched",
		Capabilities: config.EngineCapabilities{DraftDflashTensorSplit: false},
	}
	for _, tc := range cases {
		err := config.ValidateArchParams(hw, engDisabled, tc.params, tc.args, nil)
		if err == nil || !strings.Contains(err.Error(), "draft-dflash") || !strings.Contains(err.Error(), engDisabled.ID) {
			t.Fatalf("disabled/%s: expected draft-dflash capability error mentioning %q, got %v", tc.name, engDisabled.ID, err)
		}
	}

	engEnabled := config.Engine{
		ID:                     "llamacpp-dflash-patched",
		DisallowedDtypesByArch: map[string][]string{"sm_75": {"bf16"}},
		Capabilities:           config.EngineCapabilities{DraftDflashTensorSplit: true},
	}
	for _, tc := range cases {
		if err := config.ValidateArchParams(hw, engEnabled, tc.params, tc.args, nil); err != nil {
			t.Fatalf("enabled/%s: expected valid when DraftDflashTensorSplit=true, got %v", tc.name, err)
		}
	}

	// Enabling DraftDflashTensorSplit must not bypass unrelated arch/dtype guards.
	if err := config.ValidateArchParams(
		hw,
		engEnabled,
		map[string]any{"spec_type": "draft-dflash", "split_mode": "tensor", "kv_type": "bf16"},
		nil,
		nil,
	); err == nil || !strings.Contains(err.Error(), "bf16") {
		t.Fatalf("enabled with disallowed bf16: expected bf16 error, got %v", err)
	}
}

func TestEngineCapabilitiesDraftDflashJSON(t *testing.T) {
	t.Parallel()

	var omitted config.EngineCapabilities
	if err := json.Unmarshal([]byte(`{"tensor_split":true,"spec_decode":true,"parallel_slots":true}`), &omitted); err != nil {
		t.Fatalf("unmarshal omitted: %v", err)
	}
	if omitted.DraftDflashTensorSplit {
		t.Fatalf("expected omitted draft_dflash_tensor_split to default to false")
	}
	rawOmitted, err := json.Marshal(omitted)
	if err != nil {
		t.Fatalf("marshal omitted: %v", err)
	}
	if strings.Contains(string(rawOmitted), "draft_dflash_tensor_split") {
		t.Fatalf("expected omitempty to elide false draft_dflash_tensor_split, got %s", rawOmitted)
	}

	var enabled config.EngineCapabilities
	if err := json.Unmarshal([]byte(`{"tensor_split":true,"spec_decode":true,"parallel_slots":true,"draft_dflash_tensor_split":true}`), &enabled); err != nil {
		t.Fatalf("unmarshal enabled: %v", err)
	}
	if !enabled.DraftDflashTensorSplit {
		t.Fatalf("expected draft_dflash_tensor_split=true")
	}
}

func TestShippedEnginesDefaultDraftDflashTensorSplitFalse(t *testing.T) {
	t.Parallel()
	bundle, err := config.Load(filepath.Join("..", "..", "configs"), config.LoadOptions{})
	if err != nil {
		t.Fatalf("load shipped configs: %v", err)
	}
	for _, id := range []string{"llamacpp-t4-b13710", "llamacpp-t4-7635c1fd"} {
		eng, ok := bundle.Engines[id]
		if !ok {
			t.Fatalf("expected shipped engine %q", id)
		}
		if eng.Capabilities.DraftDflashTensorSplit {
			t.Fatalf("shipped engine %q must leave draft_dflash_tensor_split unset/false until patched binary is verified", id)
		}
	}
}
