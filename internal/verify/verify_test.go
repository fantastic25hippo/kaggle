package verify_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/verify"
)

func TestEvaluateToolCall(t *testing.T) {
	tc := verify.ToolCase{
		ID:                   "t1",
		ExpectedTool:         "read_file",
		ArgSchema:            map[string]string{"path": "string", "line": "number"},
		RequiredArgs:         map[string]string{"path": "main.go"},
		ExpectedFinishReason: "tool_calls",
	}
	if r := verify.EvaluateToolCall(tc, verify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []verify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go","line":10}`}},
	}); !r.Pass {
		t.Fatalf("expected pass, got %+v", r)
	}
	if r := verify.EvaluateToolCall(tc, verify.ToolResponse{
		FinishReason: "length",
		ToolCalls:    []verify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go"}`}},
	}); !r.FinishReasonFail {
		t.Fatalf("expected finish_reason failure, got %+v", r)
	}
	if r := verify.EvaluateToolCall(tc, verify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []verify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"other.go"}`}},
	}); !r.ArgFailure {
		t.Fatalf("expected arg failure, got %+v", r)
	}
	if r := verify.EvaluateToolCall(tc, verify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []verify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":123}`}},
	}); !r.SchemaFailure {
		t.Fatalf("expected schema failure, got %+v", r)
	}
}

func TestEvaluateWorkloadGates(t *testing.T) {
	hw := &config.Hardware{VRAMPerGPUMiB: 15360, VRAMSafetyHeadroomMiB: 1024}
	suite := &config.Suite{MinToolParity: "30/30", MinSoakTurns: 105, ExperimentalVRAMBarMiB: 14000}

	okW := &verify.WorkloadArtifact{
		Metrics: verify.WorkloadMetrics{PeakVRAMPerGPUMiB: []int{12400, 12500}},
		Gates: verify.WorkloadGates{
			ToolCallParity: verify.ToolCallParityGate{Passed: 30, Total: 30},
			MultiTurnSoak:  verify.MultiTurnSoakGate{Passed: 105, Target: 105, StderrSink: "file"},
			PiE2E:          verify.PiE2EGate{OK: true},
		},
	}
	if !verify.EvaluateWorkloadGates(okW, suite, hw) || !okW.Gates.VRAMHeadroom.ExperimentalOK {
		t.Fatalf("expected overall PASS: %+v", okW.Gates)
	}

	// Pipe stderr fails soak
	badStderr := *okW
	badStderr.Gates.MultiTurnSoak.StderrSink = "pipe"
	if verify.EvaluateWorkloadGates(&badStderr, suite, hw) {
		t.Fatalf("expected FAIL when stderr_sink != file")
	}

	// Exceeds safety ceiling 14336 fails overall
	badVRAM := *okW
	badVRAM.Metrics.PeakVRAMPerGPUMiB = []int{14337, 12000}
	if verify.EvaluateWorkloadGates(&badVRAM, suite, hw) || badVRAM.Gates.VRAMHeadroom.SafetyOK {
		t.Fatalf("expected FAIL when VRAM > 14336")
	}
}

func TestRunDryRunWritesSchemaV2Artifacts(t *testing.T) {
	outDir := t.TempDir()
	res, err := verify.Run(context.Background(), verify.RunDeps{}, verify.RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		OutDir:     outDir,
		DryRun:     true,
	})
	if err != nil {
		t.Fatalf("Run dry-run: %v", err)
	}
	if !res.Workload.DryRun || res.Workload.SchemaVersion != 2 || res.Workload.FixtureSHA256 == "" {
		t.Fatalf("unexpected dry-run workload: %+v", res.Workload)
	}
	for _, f := range []string{"boot.json", "gpu.json", "workload.json"} {
		raw, err := os.ReadFile(filepath.Join(outDir, f))
		if err != nil {
			t.Fatalf("missing %s: %v", f, err)
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil || m["schema_version"] != float64(2) {
			t.Fatalf("invalid %s: %v (%s)", f, err, raw)
		}
	}
}
