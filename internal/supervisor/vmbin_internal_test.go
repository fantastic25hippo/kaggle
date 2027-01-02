package supervisor

import (
	"encoding/json"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

func TestBuildStagedPlanJSON(t *testing.T) {
	p := &plan.RunPlan{
		SchemaVersion: 2,
		PlanSHA256:    "abc123",
		HardwareID:    "t4x2",
		EngineID:      "eng-a",
		EngineKind:    "llamacpp",
		EngineVersion: "v1",
		ModelID:       "m-a",
		Argv:          []string{"--host", "127.0.0.1", "-m", "models/m.gguf"},
		Env:           map[string]string{"FOO": "bar"},
	}
	eng := config.Engine{
		ID:        "eng-a",
		Kind:      "llamacpp",
		Artifacts: config.EngineArtifacts{KaggleBinaryPath: "eng/llama-server", BinarySHA256: "deadbeef"},
		Runtime:   config.EngineRuntime{HealthPath: "/health"},
	}
	model := config.Model{
		ID: "m-a",
		Artifact: config.ModelArtifact{
			KaggleInputPath: "models/m.gguf",
			VerifyMode:      "fast_size_magic",
			Files:           []config.ArtifactFile{{Path: "m.gguf", SizeBytes: 4096, MagicHex: "47475546"}},
		},
	}
	cfg := StageConfig{EnginePort: 8080, HealthTimeoutSec: 90}.withDefaults()
	raw, err := buildStagedPlanJSON(p, eng, model, cfg)
	if err != nil {
		t.Fatalf("buildStagedPlanJSON: %v", err)
	}
	var got struct {
		PlanSHA256 string         `json:"plan_sha256"`
		Argv       []string       `json:"argv"`
		Supervisor supervisorMeta `json:"supervisor"`
	}
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("unmarshal plan.json: %v", err)
	}
	if got.PlanSHA256 != "abc123" || got.Supervisor.EngineBinName != "llama-server" || got.Supervisor.ModelMagicHex != "47475546" {
		t.Fatalf("unexpected staged plan: %+v", got)
	}
	if got.Supervisor.HealthTimeoutSec != 90 || got.Supervisor.EnginePort != 8080 {
		t.Fatalf("unexpected runtime meta: %+v", got.Supervisor)
	}
	if strings.Contains(string(raw), "python3") {
		t.Fatalf("plan.json must not contain python3")
	}
}
