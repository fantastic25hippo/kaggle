package qualify_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func TestEvaluateToolCall(t *testing.T) {
	tc := qualify.ToolCase{
		ID:                   "t1",
		ExpectedTool:         "read_file",
		ArgSchema:            map[string]string{"path": "string", "line": "number"},
		RequiredArgs:         map[string]string{"path": "main.go"},
		ExpectedFinishReason: "tool_calls",
	}
	if r := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go","line":10}`}},
	}); !r.Pass {
		t.Fatalf("expected pass, got %+v", r)
	}
	if r := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "length",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go"}`}},
	}); !r.FinishReasonFail {
		t.Fatalf("expected finish_reason failure, got %+v", r)
	}
	if r := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"other.go"}`}},
	}); !r.ArgFailure {
		t.Fatalf("expected arg failure, got %+v", r)
	}
	if r := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":123}`}},
	}); !r.SchemaFailure {
		t.Fatalf("expected schema failure, got %+v", r)
	}
}

func TestEvaluateToolCallFailClosed(t *testing.T) {
	baseTC := qualify.ToolCase{
		ID:                   "t-fail-closed",
		ExpectedTool:         "read_file",
		ArgSchema:            map[string]string{"path": "string", "line": "integer", "ratio": "number"},
		RequiredArgs:         map[string]string{"path": "main.go"},
		ExpectedFinishReason: "tool_calls",
	}

	// Valid single tool call with whole-number integer and fractional number passes.
	for _, args := range []string{
		`{"path":"main.go","line":10,"ratio":0.5}`,
		`{"path":"main.go","line":0,"ratio":2}`,
		`{"path":"main.go","line":-42,"ratio":3.14}`,
		`{"path":"main.go","line":3.0,"ratio":1.25}`,
	} {
		if r := qualify.EvaluateToolCall(baseTC, qualify.ToolResponse{
			FinishReason: "tool_calls",
			ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: args}},
		}); !r.Pass {
			t.Fatalf("expected pass for args=%s, got %+v", args, r)
		}
	}

	// Zero tool calls fails schema.
	if r := qualify.EvaluateToolCall(baseTC, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    nil,
	}); r.Pass || !r.SchemaFailure {
		t.Fatalf("expected schema failure for 0 tool calls, got %+v", r)
	}

	// Multiple tool calls fails schema even when the first call is valid.
	if r := qualify.EvaluateToolCall(baseTC, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls: []qualify.ToolCallPayload{
			{Name: "read_file", Arguments: `{"path":"main.go","line":10}`},
			{Name: "read_file", Arguments: `{"path":"extra.go","line":20}`},
		},
	}); r.Pass || !r.SchemaFailure || !strings.Contains(r.Reason, "expected 1 tool call, got 2") {
		t.Fatalf("expected schema failure for multi-call response, got %+v", r)
	}

	// Fractional float against "integer" schema fails schema.
	if r := qualify.EvaluateToolCall(baseTC, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go","line":3.14}`}},
	}); r.Pass || !r.SchemaFailure {
		t.Fatalf("expected schema failure for fractional integer arg, got %+v", r)
	}

	// Unknown or misspelled schema type names fail closed.
	for _, unknownType := range []string{"int", "float", "unknown_type", ""} {
		unknownTC := qualify.ToolCase{
			ID:                   "t-unknown-" + unknownType,
			ExpectedTool:         "read_file",
			ArgSchema:            map[string]string{"path": "string", "line": unknownType},
			RequiredArgs:         map[string]string{"path": "main.go"},
			ExpectedFinishReason: "tool_calls",
		}
		if r := qualify.EvaluateToolCall(unknownTC, qualify.ToolResponse{
			FinishReason: "tool_calls",
			ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go","line":10}`}},
		}); r.Pass || !r.SchemaFailure {
			t.Fatalf("expected schema failure for unknown schema type %q, got %+v", unknownType, r)
		}
	}
}

func TestEvaluateToolCallFailureDetails(t *testing.T) {
	tc := qualify.ToolCase{
		ID:                   "tc-arg",
		ExpectedTool:         "read_file",
		ArgSchema:            map[string]string{"path": "string", "line": "number"},
		RequiredArgs:         map[string]string{"path": "main.go"},
		ExpectedFinishReason: "tool_calls",
	}
	ok := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go","line":10}`}},
	})
	if !ok.Pass || ok.Failure != nil {
		t.Fatalf("expected clean pass with nil Failure, got %+v", ok)
	}

	finish := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "length",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: `{"path":"main.go"}`}},
	})
	if !finish.FinishReasonFail || finish.Failure == nil {
		t.Fatalf("expected finish_reason failure with details, got %+v", finish)
	}
	ff := finish.Failure
	if ff.CaseID != "tc-arg" || ff.FailureKind != "finish_reason" || ff.FinishReason != "length" ||
		ff.ExpectedTool != "read_file" || ff.ActualTool != "read_file" || ff.ExpectedArgs["path"] != "main.go" {
		t.Fatalf("unexpected finish_reason failure details: %+v", ff)
	}

	schema := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "write_file", Arguments: `{"path":"main.go"}`}},
	})
	if !schema.SchemaFailure || schema.Failure == nil || schema.Failure.FailureKind != "schema" ||
		schema.Failure.ActualTool != "write_file" || schema.Failure.FinishReason != "tool_calls" {
		t.Fatalf("unexpected schema failure details: %+v", schema)
	}

	longRaw := `{"path":"other.go","line":10,"pad":"` + strings.Repeat("x", 900) + `"}`
	arg := qualify.EvaluateToolCall(tc, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "read_file", Arguments: longRaw}},
	})
	if !arg.ArgFailure || arg.Failure == nil {
		t.Fatalf("expected arg failure with details, got %+v", arg)
	}
	af := arg.Failure
	if af.CaseID != "tc-arg" || af.FailureKind != "arg" || af.ExpectedArgs["path"] != "main.go" ||
		af.ActualArgs["path"] != "other.go" || af.RawArguments == "" || len(af.RawArguments) > 512 {
		t.Fatalf("unexpected arg failure details: %+v", af)
	}
}

func TestEvaluateWorkloadGates(t *testing.T) {
	hw := &config.Hardware{VRAMPerGPUMiB: 14911, VRAMSafetyHeadroomMiB: 1024}
	suite := &config.Suite{MinToolParity: "30/30", MinSoakTurns: 105, ExperimentalVRAMBarMiB: 13887}

	okW := &qualify.WorkloadArtifact{
		Metrics: qualify.WorkloadMetrics{PeakVRAMPerGPUMiB: []int{12400, 12500}},
		Gates: qualify.WorkloadGates{
			ToolCallParity: qualify.ToolCallParityGate{Passed: 30, Total: 30},
			MultiTurnSoak:  qualify.MultiTurnSoakGate{Passed: 105, Target: 105, StderrSink: "file"},
			PiE2E:          qualify.PiE2EGate{OK: true},
		},
	}
	if !qualify.EvaluateWorkloadGates(okW, suite, hw) || !okW.Gates.VRAMHeadroom.ExperimentalOK {
		t.Fatalf("expected overall PASS: %+v", okW.Gates)
	}

	// Pipe stderr fails soak
	badStderr := *okW
	badStderr.Gates.MultiTurnSoak.StderrSink = "pipe"
	if qualify.EvaluateWorkloadGates(&badStderr, suite, hw) {
		t.Fatalf("expected FAIL when stderr_sink != file")
	}

	// Exceeds safety ceiling 13887 fails overall
	badVRAM := *okW
	badVRAM.Metrics.PeakVRAMPerGPUMiB = []int{14337, 12000}
	if qualify.EvaluateWorkloadGates(&badVRAM, suite, hw) || badVRAM.Gates.VRAMHeadroom.SafetyOK {
		t.Fatalf("expected FAIL when VRAM > 13887")
	}

	// Empty or [0, 0] peak VRAM fails closed in live GPU mode
	for _, tc := range []struct {
		name string
		vram []int
	}{
		{"nil_vram", nil},
		{"empty_vram", []int{}},
		{"zero_vram", []int{0, 0}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			w := *okW
			w.DryRun = false
			w.Metrics.PeakVRAMPerGPUMiB = tc.vram
			w.Gates.VRAMHeadroom.PeakMiB = 0
			if qualify.EvaluateWorkloadGates(&w, suite, hw) || w.Gates.VRAMHeadroom.SafetyOK || w.Gates.VRAMHeadroom.ExperimentalOK {
				t.Fatalf("%s: expected live GPU zero/empty VRAM to fail closed, got %+v", tc.name, w.Gates)
			}
		})
	}

	// Dry-run and CPU-only fixtures remain allowed with zero VRAM
	dryW := *okW
	dryW.DryRun = true
	dryW.Metrics.PeakVRAMPerGPUMiB = nil
	dryW.Gates.VRAMHeadroom.PeakMiB = 0
	if !qualify.EvaluateWorkloadGates(&dryW, suite, hw) || !dryW.Gates.VRAMHeadroom.SafetyOK {
		t.Fatalf("expected dry-run fixture with empty VRAM to pass, got %+v", dryW.Gates)
	}
	cpuHW := &config.Hardware{}
	cpuW := *okW
	cpuW.DryRun = false
	cpuW.Metrics.PeakVRAMPerGPUMiB = nil
	cpuW.Gates.VRAMHeadroom.PeakMiB = 0
	if !qualify.EvaluateWorkloadGates(&cpuW, suite, cpuHW) || !cpuW.Gates.VRAMHeadroom.SafetyOK {
		t.Fatalf("expected CPU-only fixture with empty VRAM to pass, got %+v", cpuW.Gates)
	}
}

func TestComputeRooflineUtilization(t *testing.T) {
	activeBytes := int64(2_626_200_000)
	activeGFLOPs := 5.893
	hw := config.Hardware{
		GPUCount:            2,
		PureReadBWGBSPerGPU: 277.4,
		PureReadBWGBSDual:   554.93,
		FP16C16FTFLOPSDual:  78.07,
		FP16C32FTFLOPSDual:  65.39,
	}
	model := config.Model{
		ActiveBytesPerTok:  &activeBytes,
		ActiveGFLOPsPerTok: &activeGFLOPs,
	}

	// Single-GPU stage-active under -sm layer -np 1.
	m1 := qualify.WorkloadMetrics{ShortRawTGTokS: 65.69, Cold16KPPTokS: 1656.8}
	qualify.ComputeRooflineUtilization(&m1, hw, model, "layer", 1)
	if m1.DecodeStageActiveMBUPct == nil || *m1.DecodeStageActiveMBUPct != 62.19 ||
		m1.DecodeDualMBUPct == nil || *m1.DecodeDualMBUPct != 31.09 ||
		m1.PrefillMFUC16FPct == nil || *m1.PrefillMFUC16FPct != 12.51 ||
		m1.PrefillMFUC32FPct == nil || *m1.PrefillMFUC32FPct != 14.93 {
		t.Fatalf("unexpected Qwen3.6 calibration metrics: %+v", m1)
	}

	// Dual-active per stream under -sm row.
	mRow := qualify.WorkloadMetrics{ShortRawTGTokS: 65.69}
	qualify.ComputeRooflineUtilization(&mRow, hw, model, "row", 1)
	if mRow.DecodeStageActiveMBUPct == nil || *mRow.DecodeStageActiveMBUPct != 31.09 ||
		mRow.DecodeDualMBUPct == nil || *mRow.DecodeDualMBUPct != 31.09 {
		t.Fatalf("row split: expected dual roof 31.09%%, got %+v", mRow)
	}

	// -sm layer -np 2 with single-stream tok/s only still uses single-GPU stage roof.
	mLayerNP2Single := qualify.WorkloadMetrics{ShortRawTGTokS: 65.69}
	qualify.ComputeRooflineUtilization(&mLayerNP2Single, hw, model, "layer", 2)
	if mLayerNP2Single.DecodeStageActiveMBUPct == nil || *mLayerNP2Single.DecodeStageActiveMBUPct != 62.19 ||
		mLayerNP2Single.DecodeDualMBUPct == nil || *mLayerNP2Single.DecodeDualMBUPct != 31.09 {
		t.Fatalf("layer np2 single-stream: expected stage 62.19%% / dual 31.09%%, got %+v", mLayerNP2Single)
	}

	// -sm layer -np 2 with aggregate NP2AggTGTokS uses dual roof for both metrics.
	np2Agg := 131.38
	mLayerNP2Agg := qualify.WorkloadMetrics{ShortRawTGTokS: 65.69, NP2AggTGTokS: &np2Agg}
	qualify.ComputeRooflineUtilization(&mLayerNP2Agg, hw, model, "layer", 2)
	if mLayerNP2Agg.DecodeStageActiveMBUPct == nil || *mLayerNP2Agg.DecodeStageActiveMBUPct != 62.18 ||
		mLayerNP2Agg.DecodeDualMBUPct == nil || *mLayerNP2Agg.DecodeDualMBUPct != 62.18 {
		t.Fatalf("layer np2 agg: expected dual 62.18%%, got %+v", mLayerNP2Agg)
	}

	// Single-GPU config with only PureReadBWGBSPerGPU populated.
	singleHW := config.Hardware{GPUCount: 1, PureReadBWGBSPerGPU: 277.4}
	mSingle := qualify.WorkloadMetrics{ShortRawTGTokS: 65.69}
	qualify.ComputeRooflineUtilization(&mSingle, singleHW, model, "none", 1)
	if mSingle.DecodeStageActiveMBUPct == nil || *mSingle.DecodeStageActiveMBUPct != 62.19 || mSingle.DecodeDualMBUPct != nil {
		t.Fatalf("single-GPU: expected stage 62.19%% / dual nil, got %+v", mSingle)
	}

	// Omitted/nil model geometry leaves MBU/MFU nil.
	mNil := qualify.WorkloadMetrics{ShortRawTGTokS: 65.69, Cold16KPPTokS: 1656.8}
	qualify.ComputeRooflineUtilization(&mNil, hw, config.Model{}, "layer", 1)
	if mNil.DecodeStageActiveMBUPct != nil || mNil.DecodeDualMBUPct != nil ||
		mNil.PrefillMFUC16FPct != nil || mNil.PrefillMFUC32FPct != nil {
		t.Fatalf("expected nil MBU/MFU when model geometry omitted, got %+v", mNil)
	}
}

func TestSearchSymbolScopeSchemaDocumented(t *testing.T) {
	fx, _, err := qualify.LoadFixture()
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	const wantDesc = "Bare package name without the word 'package' (e.g. auth, planner)."
	count := 0
	for _, tc := range fx.ToolCases {
		if tc.ExpectedTool != "search_symbol" {
			continue
		}
		count++
		if len(tc.Tools) == 0 {
			t.Fatalf("%s: missing tools", tc.ID)
		}
		fn, ok := tc.Tools[0]["function"].(map[string]any)
		if !ok {
			t.Fatalf("%s: missing function schema", tc.ID)
		}
		params, ok := fn["parameters"].(map[string]any)
		if !ok {
			t.Fatalf("%s: missing parameters schema", tc.ID)
		}
		props, ok := params["properties"].(map[string]any)
		if !ok {
			t.Fatalf("%s: missing parameters.properties", tc.ID)
		}
		scope, ok := props["scope"].(map[string]any)
		if !ok {
			t.Fatalf("%s: missing parameters.properties.scope", tc.ID)
		}
		if got, _ := scope["description"].(string); got != wantDesc {
			t.Fatalf("%s: scope.description=%q, want %q", tc.ID, got, wantDesc)
		}
	}
	if count != 6 {
		t.Fatalf("expected 6 search_symbol cases, got %d", count)
	}
}

func TestSearchSymbolScopeStrictArgMatch(t *testing.T) {
	fx, _, err := qualify.LoadFixture()
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	var authCase *qualify.ToolCase
	for i := range fx.ToolCases {
		if fx.ToolCases[i].ID == "tc-12-search_symbol-auth" {
			authCase = &fx.ToolCases[i]
			break
		}
	}
	if authCase == nil {
		t.Fatal("missing tc-12-search_symbol-auth")
	}
	bad := qualify.EvaluateToolCall(*authCase, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "search_symbol", Arguments: `{"symbol":"Handlekey_rotation","scope":"package auth"}`}},
	})
	if bad.Pass || !bad.ArgFailure {
		t.Fatalf("expected strict arg failure for scope='package auth', got %+v", bad)
	}
	good := qualify.EvaluateToolCall(*authCase, qualify.ToolResponse{
		FinishReason: "tool_calls",
		ToolCalls:    []qualify.ToolCallPayload{{Name: "search_symbol", Arguments: `{"symbol":"Handlekey_rotation","scope":"auth"}`}},
	})
	if !good.Pass {
		t.Fatalf("expected pass for scope='auth', got %+v", good)
	}
}

func TestRunDryRunWritesSchemaV2Artifacts(t *testing.T) {
	outDir := t.TempDir()
	res, err := qualify.Run(context.Background(), qualify.RunDeps{}, qualify.RunOptions{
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
