package qualify

import (
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

type ToolCallPayload struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type ToolResponse struct {
	FinishReason string            `json:"finish_reason"`
	ToolCalls    []ToolCallPayload `json:"tool_calls"`
}

type ToolEvalResult struct {
	Pass             bool             `json:"pass"`
	SchemaFailure    bool             `json:"schema_failure"`
	ArgFailure       bool             `json:"arg_failure"`
	FinishReasonFail bool             `json:"finish_reason_failure"`
	Reason           string           `json:"reason,omitempty"`
	Failure          *ToolCallFailure `json:"failure,omitempty"`
}

const maxToolRawArguments = 512

func capToolRawArguments(s string) string {
	if len(s) <= maxToolRawArguments {
		return s
	}
	return s[:maxToolRawArguments]
}

func makeToolCallFailure(tc ToolCase, resp ToolResponse, kind, reason string) *ToolCallFailure {
	f := &ToolCallFailure{
		CaseID:       tc.ID,
		FailureKind:  kind,
		Reason:       reason,
		ExpectedTool: tc.ExpectedTool,
		ExpectedArgs: tc.RequiredArgs,
		FinishReason: resp.FinishReason,
	}
	if len(resp.ToolCalls) > 0 {
		call := resp.ToolCalls[0]
		f.ActualTool = call.Name
		f.RawArguments = capToolRawArguments(call.Arguments)
		var args map[string]any
		if err := json.Unmarshal([]byte(call.Arguments), &args); err == nil {
			f.ActualArgs = args
		}
	}
	return f
}

func failToolCall(tc ToolCase, resp ToolResponse, kind, reason string) ToolEvalResult {
	res := ToolEvalResult{
		Reason:  reason,
		Failure: makeToolCallFailure(tc, resp, kind, reason),
	}
	switch kind {
	case "arg":
		res.ArgFailure = true
	case "finish_reason":
		res.FinishReasonFail = true
	default:
		res.SchemaFailure = true
	}
	return res
}

// EvaluateToolCall verifies finish_reason, JSON arguments schema, and required semantic args.
func EvaluateToolCall(tc ToolCase, resp ToolResponse) ToolEvalResult {
	wantFinish := tc.ExpectedFinishReason
	if wantFinish == "" {
		wantFinish = "tool_calls"
	}
	if resp.FinishReason != wantFinish {
		return failToolCall(tc, resp, "finish_reason",
			fmt.Sprintf("finish_reason=%q, want %q", resp.FinishReason, wantFinish))
	}
	if len(resp.ToolCalls) != 1 {
		if len(resp.ToolCalls) == 0 {
			return failToolCall(tc, resp, "schema", "missing tool_calls")
		}
		return failToolCall(tc, resp, "schema",
			fmt.Sprintf("expected 1 tool call, got %d", len(resp.ToolCalls)))
	}
	call := resp.ToolCalls[0]
	if call.Name != tc.ExpectedTool {
		return failToolCall(tc, resp, "schema",
			fmt.Sprintf("tool name=%q, want %q", call.Name, tc.ExpectedTool))
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(call.Arguments), &args); err != nil {
		return failToolCall(tc, resp, "schema", fmt.Sprintf("invalid JSON arguments: %v", err))
	}
	for key, wantType := range tc.ArgSchema {
		val, exists := args[key]
		if !exists {
			continue
		}
		if !matchesSchemaType(val, wantType) {
			return failToolCall(tc, resp, "schema",
				fmt.Sprintf("arg %q failed schema type %q", key, wantType))
		}
	}
	for key, wantVal := range tc.RequiredArgs {
		got, exists := args[key]
		if !exists {
			return failToolCall(tc, resp, "arg", fmt.Sprintf("missing required arg %q", key))
		}
		if wantVal != "" && wantVal != "*" && fmt.Sprint(got) != wantVal {
			return failToolCall(tc, resp, "arg",
				fmt.Sprintf("arg %q=%v, want %q", key, got, wantVal))
		}
	}
	return ToolEvalResult{Pass: true}
}

func evaluateToolCallParity(cases []ToolCase, responses []ToolResponse) ToolCallParityGate {
	gate := ToolCallParityGate{Total: len(cases)}
	for i, tc := range cases {
		if i >= len(responses) {
			gate.SchemaFailures++
			gate.Failures = append(gate.Failures, ToolCallFailure{
				CaseID:       tc.ID,
				FailureKind:  "schema",
				Reason:       "missing response",
				ExpectedTool: tc.ExpectedTool,
				ExpectedArgs: tc.RequiredArgs,
			})
			continue
		}
		ev := EvaluateToolCall(tc, responses[i])
		if ev.Pass {
			gate.Passed++
		}
		if ev.SchemaFailure {
			gate.SchemaFailures++
		}
		if ev.ArgFailure {
			gate.ArgFailures++
		}
		if ev.FinishReasonFail {
			gate.FinishReasonFailures++
		}
		if !ev.Pass {
			if ev.Failure != nil {
				gate.Failures = append(gate.Failures, *ev.Failure)
			} else {
				gate.Failures = append(gate.Failures, ToolCallFailure{
					CaseID:       tc.ID,
					FailureKind:  "schema",
					Reason:       ev.Reason,
					ExpectedTool: tc.ExpectedTool,
					ExpectedArgs: tc.RequiredArgs,
					FinishReason: responses[i].FinishReason,
				})
			}
		}
	}
	return gate
}

func matchesSchemaType(val any, wantType string) bool {
	switch strings.ToLower(wantType) {
	case "string":
		_, ok := val.(string)
		return ok
	case "number":
		v, ok := val.(float64)
		return ok && !math.IsNaN(v) && !math.IsInf(v, 0)
	case "integer":
		v, ok := val.(float64)
		return ok && !math.IsNaN(v) && !math.IsInf(v, 0) && math.Trunc(v) == v
	case "boolean", "bool":
		_, ok := val.(bool)
		return ok
	case "object":
		_, ok := val.(map[string]any)
		return ok
	case "array":
		_, ok := val.([]any)
		return ok
	default:
		return false
	}
}

// EvaluateWorkloadGates computes per-gate and overall PASS/FAIL against suite & hardware bounds.
func EvaluateWorkloadGates(w *WorkloadArtifact, suite *config.Suite, hw *config.Hardware) bool {
	if w == nil || suite == nil || hw == nil {
		return false
	}

	minParityPassed, minParityTotal := parseParity(suite.MinToolParity)
	p := &w.Gates.ToolCallParity
	p.Pass = p.Passed >= minParityPassed &&
		p.Total >= minParityTotal &&
		p.SchemaFailures == 0 &&
		p.ArgFailures == 0 &&
		p.FinishReasonFailures == 0

	s := &w.Gates.MultiTurnSoak
	s.Pass = s.Passed >= suite.MinSoakTurns &&
		s.Target >= suite.MinSoakTurns &&
		s.StderrSink == config.StderrFile &&
		s.OOMCount == 0 &&
		s.HangCount == 0 &&
		s.HTTPErrors == 0 &&
		s.TimeoutCount == 0

	peak := 0
	for _, v := range w.Metrics.PeakVRAMPerGPUMiB {
		if v > peak {
			peak = v
		}
	}
	if w.Gates.VRAMHeadroom.PeakMiB > peak {
		peak = w.Gates.VRAMHeadroom.PeakMiB
	}
	safety := hw.SafetyCeilingMiB()
	liveGPU := !w.DryRun && (hw.GPUCount > 0 || hw.VRAMPerGPUMiB > 0)
	vramMeasured := !liveGPU || peak > 0
	w.Gates.VRAMHeadroom.PeakMiB = peak
	w.Gates.VRAMHeadroom.SafetyCeilingMiB = safety
	w.Gates.VRAMHeadroom.ExperimentalBarMiB = suite.ExperimentalVRAMBarMiB
	w.Gates.VRAMHeadroom.SafetyOK = vramMeasured && peak <= safety
	w.Gates.VRAMHeadroom.ExperimentalOK = vramMeasured && peak <= suite.ExperimentalVRAMBarMiB

	overall := p.Pass && s.Pass && w.Gates.PiE2E.OK && w.Gates.VRAMHeadroom.SafetyOK
	w.Gates.OverallPass = overall
	return overall
}

func parseParity(spec string) (int, int) {
	parts := strings.SplitN(strings.TrimSpace(spec), "/", 2)
	if len(parts) != 2 {
		return 30, 30
	}
	a, err1 := strconv.Atoi(parts[0])
	b, err2 := strconv.Atoi(parts[1])
	if err1 != nil || err2 != nil || b <= 0 {
		return 30, 30
	}
	return a, b
}
