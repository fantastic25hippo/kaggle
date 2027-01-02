package config_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func mutateModelConfig(t *testing.T, fn func(map[string]any)) error {
	t.Helper()
	dir := makeValidConfigsDir(t)
	p := filepath.Join(dir, "models", "model-a.json")
	raw, err := os.ReadFile(p)
	if err != nil {
		t.Fatalf("read %s: %v", p, err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	fn(m)
	writeJSON(t, p, m)
	_, err = config.Load(dir, config.LoadOptions{})
	return err
}

func TestValidatorRejectsKilledFlagsAndDisallowedEnv(t *testing.T) {
	cases := []struct {
		name string
		fn   func(map[string]any)
		sub  string
	}{
		{"kv-unified", func(m map[string]any) {
			ov := m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)
			ov["extra_args"] = []string{"--jinja", "--kv-unified"}
		}, "--kv-unified"},
		{"poll 100", func(m map[string]any) {
			ov := m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)
			ov["extra_args"] = []string{"--poll", "100"}
		}, "--poll"},
		{"ngram-simple", func(m map[string]any) {
			ov := m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)
			ov["params"].(map[string]any)["spec_type"] = "ngram-simple"
		}, "unsupported"},
		{"ngram-map-k4v", func(m map[string]any) {
			ov := m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)
			ov["extra_args"] = []string{"--spec-type", "ngram-map-k4v"}
		}, "ngram-map-k4v"},
		{"disallowed env", func(m map[string]any) {
			ov := m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)
			ov["env"] = map[string]string{"LD_PRELOAD": "/tmp/evil.so"}
		}, "allowlist"},
		{"invalid split_mode", func(m map[string]any) {
			ov := m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)
			ov["params"].(map[string]any)["split_mode"] = "row"
		}, "split_mode"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := mutateModelConfig(t, tc.fn)
			if err == nil || !strings.Contains(strings.ToLower(err.Error()), strings.ToLower(tc.sub)) {
				t.Fatalf("expected error containing %q, got: %v", tc.sub, err)
			}
		})
	}
}

func TestValidatorAcceptsCandidatePhase2ParamsAndAllowedEnv(t *testing.T) {
	err := mutateModelConfig(t, func(m map[string]any) {
		m["status"] = "candidate"
		ov := m["engine_overrides"].(map[string]any)["llamacpp"].(map[string]any)
		params := ov["params"].(map[string]any)
		params["split_mode"] = "tensor"
		params["threads"] = 4
		params["tensor_split"] = "1,1"
		params["fit"] = "on"
		params["parallel"] = 8
		ov["env"] = map[string]string{
			"GGML_CUDA_DISABLE_GRAPHS": "1",
			"NCCL_P2P_LEVEL":           "NVL",
			"NCCL_SHM_DISABLE":         "1",
			"NCCL_PROTO":               "Simple",
		}
	})
	if err != nil {
		t.Fatalf("expected candidate + phase2 params accepted, got: %v", err)
	}
}
