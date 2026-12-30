package qualify

import (
	"cmp"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

type WorkloadMetrics struct {
	ShortRawTGTokS          float64  `json:"short_raw_tg_tok_s"`
	Cold16KPPTokS           float64  `json:"cold_16k_pp_tok_s"`
	Cold16KTTFTMS           float64  `json:"cold_16k_ttft_ms"`
	Cold16KTGTokS           float64  `json:"cold_16k_tg_tok_s"`
	Warm16KPPTokS           float64  `json:"warm_16k_pp_tok_s"`
	Warm16KTTFTMS           float64  `json:"warm_16k_ttft_ms"`
	Warm16KTGTokS           float64  `json:"warm_16k_tg_tok_s"`
	KVReuseFKeep            *float64 `json:"kv_reuse_f_keep"`
	Turn10WallS             float64  `json:"turn_10_wall_s"`
	Turn10AvgTGTokS         float64  `json:"turn_10_avg_tg_tok_s"`
	SpecDraftTokens         *int64   `json:"spec_draft_tokens"`
	SpecAcceptedTokens      *int64   `json:"spec_accepted_tokens"`
	SpecAcceptRate          *float64 `json:"spec_accept_rate"`
	NP2AggTGTokS            *float64 `json:"np2_agg_tg_tok_s"`
	DecodeStageActiveMBUPct *float64 `json:"decode_stage_active_mbu_pct,omitempty"`
	DecodeDualMBUPct        *float64 `json:"decode_dual_mbu_pct,omitempty"`
	PrefillMFUC16FPct       *float64 `json:"prefill_mfu_c16f_pct,omitempty"`
	PrefillMFUC32FPct       *float64 `json:"prefill_mfu_c32f_pct,omitempty"`
	PeakVRAMPerGPUMiB       []int    `json:"peak_vram_per_gpu_mib"`
	PeakHostRSSMiB          int      `json:"peak_host_rss_mib"`
}

// ComputeRooflineUtilization populates decode MBU% and prefill MFU% when model geometry and hardware roofs are present.
func ComputeRooflineUtilization(m *WorkloadMetrics, hw config.Hardware, model config.Model, splitMode string, parallelSlots int) {
	if m == nil {
		return
	}
	if model.ActiveBytesPerTok != nil && *model.ActiveBytesPerTok > 0 {
		bytesGB := float64(*model.ActiveBytesPerTok) / 1e9
		decodeTokS := cmp.Or(m.ShortRawTGTokS, m.Warm16KTGTokS, m.Cold16KTGTokS)
		layerSplit := hw.GPUCount > 1 && strings.EqualFold(splitMode, "layer")
		if layerSplit && parallelSlots > 1 && m.NP2AggTGTokS != nil && *m.NP2AggTGTokS > 0 && hw.PureReadBWGBSDual > 0 {
			v := round2((*m.NP2AggTGTokS * bytesGB) / hw.PureReadBWGBSDual * 100)
			m.DecodeStageActiveMBUPct, m.DecodeDualMBUPct = &v, &v
		} else if decodeTokS > 0 {
			bwGBS := decodeTokS * bytesGB
			stageRoof := hw.PureReadBWGBSDual
			if hw.GPUCount <= 1 || layerSplit {
				stageRoof = cmp.Or(hw.PureReadBWGBSPerGPU, hw.PureReadBWGBSDual)
			}
			if stageRoof > 0 {
				v := round2(bwGBS / stageRoof * 100)
				m.DecodeStageActiveMBUPct = &v
			}
			if hw.PureReadBWGBSDual > 0 {
				v := round2(bwGBS / hw.PureReadBWGBSDual * 100)
				m.DecodeDualMBUPct = &v
			}
		}
	}
	if model.ActiveGFLOPsPerTok != nil && *model.ActiveGFLOPsPerTok > 0 {
		if prefillTokS := cmp.Or(m.Cold16KPPTokS, m.Warm16KPPTokS); prefillTokS > 0 {
			tflops := prefillTokS * (*model.ActiveGFLOPsPerTok) / 1000.0
			if hw.FP16C16FTFLOPSDual > 0 {
				v := round2(tflops / hw.FP16C16FTFLOPSDual * 100)
				m.PrefillMFUC16FPct = &v
			}
			if hw.FP16C32FTFLOPSDual > 0 {
				v := round2(tflops / hw.FP16C32FTFLOPSDual * 100)
				m.PrefillMFUC32FPct = &v
			}
		}
	}
}

type ToolCallFailure struct {
	CaseID       string            `json:"case_id"`
	FailureKind  string            `json:"failure_kind"`
	Reason       string            `json:"reason"`
	ExpectedTool string            `json:"expected_tool,omitempty"`
	ActualTool   string            `json:"actual_tool,omitempty"`
	ExpectedArgs map[string]string `json:"expected_args,omitempty"`
	ActualArgs   map[string]any    `json:"actual_args,omitempty"`
	RawArguments string            `json:"raw_arguments,omitempty"`
	FinishReason string            `json:"finish_reason,omitempty"`
}

type ToolCallParityGate struct {
	Passed               int               `json:"passed"`
	Total                int               `json:"total"`
	MaxTokens            int               `json:"max_tokens"`
	Temp                 int               `json:"temp"`
	SchemaFailures       int               `json:"schema_failures"`
	ArgFailures          int               `json:"arg_failures"`
	FinishReasonFailures int               `json:"finish_reason_failures"`
	Failures             []ToolCallFailure `json:"failures,omitempty"`
	Pass                 bool              `json:"pass"`
}

type MultiTurnSoakGate struct {
	Passed              int    `json:"passed"`
	Target              int    `json:"target"`
	StderrSink          string `json:"stderr_sink"`
	OOMCount            int    `json:"oom_count"`
	HangCount           int    `json:"hang_count"`
	HTTPErrors          int    `json:"http_errors"`
	TimeoutCount        int    `json:"timeout_count"`
	PostSoakVRAMDeltaMB int    `json:"post_soak_vram_delta_mib"`
	Pass                bool   `json:"pass"`
}

type PiE2EGate struct {
	OK                 bool    `json:"ok"`
	ColdMS             float64 `json:"cold_ms"`
	WarmMS             float64 `json:"warm_ms"`
	ProxyTTFTDeltaMS   float64 `json:"proxy_ttft_delta_ms"`
	MaxInterTokenGapMS float64 `json:"max_inter_token_gap_ms"`
	ToolCallsOK        bool    `json:"tool_calls_ok"`
}

type VRAMHeadroomGate struct {
	PeakMiB            int  `json:"peak_mib"`
	SafetyCeilingMiB   int  `json:"safety_ceiling_mib"`
	ExperimentalBarMiB int  `json:"experimental_bar_mib"`
	SafetyOK           bool `json:"safety_ok"`
	ExperimentalOK     bool `json:"experimental_ok"`
}

type WorkloadGates struct {
	ToolCallParity ToolCallParityGate `json:"tool_call_parity"`
	MultiTurnSoak  MultiTurnSoakGate  `json:"multiturn_soak"`
	PiE2E          PiE2EGate          `json:"pi_e2e"`
	VRAMHeadroom   VRAMHeadroomGate   `json:"vram_headroom"`
	OverallPass    bool               `json:"overall_pass"`
}

type WorkloadArtifact struct {
	SchemaVersion int             `json:"schema_version"`
	RunID         string          `json:"run_id"`
	TSUTC         string          `json:"ts_utc"`
	PlanSHA256    string          `json:"plan_sha256"`
	SuiteID       string          `json:"suite_id"`
	FixtureID     string          `json:"fixture_id"`
	FixtureSHA256 string          `json:"fixture_sha256"`
	DryRun        bool            `json:"dry_run"`
	Metrics       WorkloadMetrics `json:"metrics"`
	Gates         WorkloadGates   `json:"gates"`
	Nsys          *NsysSummary    `json:"nsys,omitempty"`
}
