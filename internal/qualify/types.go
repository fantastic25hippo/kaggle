package qualify

import (
	"encoding/json"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

// Typed World 2 structs for qualification receipts, VM fragments, roofline
// metrics, and 9-clause evaluation results.

// HardwareSubset is the hardware_config summary embedded in a qualification receipt.
type HardwareSubset struct {
	VRAMPerGPUMiB         any `json:"vram_per_gpu_mib"`
	VRAMSafetyHeadroomMiB any `json:"vram_safety_headroom_mib"`
	SafetyCeilingMiB      any `json:"safety_ceiling_mib"`
	EngineCap20GuardMiB   any `json:"engine_cap20_guard_mib"`
	RingMinMiB            any `json:"ring_min_mib"`
	PinnedHardCapMiB      any `json:"pinned_hard_cap_mib"`
	HostRAMCeilingMiB     any `json:"host_ram_ceiling_mib"`
	HostRAMHeadroomMiB    any `json:"host_ram_headroom_mib"`
}

// ModelPhysics holds per-token memory bandwidth and compute estimates.
type ModelPhysics struct {
	ActiveBytesGBPerToken *float64 `json:"active_bytes_gb_per_token"`
	FlopsPerToken         *float64 `json:"flops_per_token"`
	Source                string   `json:"source"`
}

// ToMap converts ModelPhysics to the receipt JSON map shape.
func (p ModelPhysics) ToMap() map[string]any {
	return map[string]any{
		"active_bytes_gb_per_token": nullableFloatPtr(p.ActiveBytesGBPerToken),
		"flops_per_token":           nullableFloatPtr(p.FlopsPerToken),
		"source":                    p.Source,
	}
}

// RooflineRoofs holds the hardware ceilings used for roofline utilization.
type RooflineRoofs struct {
	DualGDDR6GBs   float64 `json:"dual_gddr6_gb_s"`
	DualFP16TFLOPs float64 `json:"dual_fp16_tflops"`
	PCIeGen3GBs    float64 `json:"pcie_gen3_gb_s"`
}

// RooflineConstantsData is the roofline_constants block embedded in receipts.
type RooflineConstantsData struct {
	DualGDDR6GBs        float64 `json:"dual_gddr6_gb_s"`
	DualFP16TFLOPs      float64 `json:"dual_fp16_tflops"`
	PCIeGen3GBs         float64 `json:"pcie_gen3_gb_s"`
	LocalTeardownBarMiB float64 `json:"local_teardown_bar_mib"`
}

// RooflineMetrics holds computed roofline utilization metrics for a phase.
type RooflineMetrics struct {
	Phase                          string        `json:"phase"`
	Roofs                          RooflineRoofs `json:"roofs"`
	TokS                           *float64      `json:"tok_s"`
	ActiveBytesGBPerToken          *float64      `json:"active_bytes_gb_per_token"`
	FlopsPerToken                  *float64      `json:"flops_per_token"`
	AchievedBWGBs                  *float64      `json:"achieved_bw_gb_s"`
	GDDR6DualUtilizationPct        *float64      `json:"gddr6_dual_utilization_pct"`
	AchievedTFLOPs                 *float64      `json:"achieved_tflops"`
	FP16DualUtilizationPct         *float64      `json:"fp16_dual_utilization_pct"`
	PCIeEffectiveGBs               *float64      `json:"pcie_effective_gb_s"`
	PCIeGen3UtilizationPct         *float64      `json:"pcie_gen3_utilization_pct"`
	PCIeUtilizationMethod          *string       `json:"pcie_utilization_method"`
	H2DNominalMsAtRoof             float64       `json:"h2d_nominal_ms_at_roof"`
	H2DHiddenEstimateMs            float64       `json:"h2d_hidden_estimate_ms"`
	H2DExposedFractionOfNominalPct *float64      `json:"h2d_exposed_fraction_of_nominal_pct"`
}

// CgroupMetrics holds host cgroup memory telemetry for Clause 3.
type CgroupMetrics struct {
	OOMKill       *int64   `json:"oom_kill,omitempty"`
	AnonMiB       *float64 `json:"anon_mib,omitempty"`
	FileMiB       *float64 `json:"file_mib,omitempty"`
	MemoryPeakMiB *float64 `json:"memory_peak_mib,omitempty"`
	Anon          *float64 `json:"anon,omitempty"`
	File          *float64 `json:"file,omitempty"`
	MemoryPeak    *float64 `json:"memory_peak,omitempty"`
}

// ThroughputResult holds measured decode/prefill throughput for Clause 9.
type ThroughputResult struct {
	DecodeTokS      *float64 `json:"decode_tok_s"`
	FullDecodeTokS  *float64 `json:"full_decode_tok_s"`
	Cap20DecodeTokS *float64 `json:"cap20_decode_tok_s"`
	PP256TokS       *float64 `json:"pp256_tok_s"`
	PP1024TokS      *float64 `json:"pp1024_tok_s"`
}

// ParityPromptResult holds per-prompt greedy parity evidence for Clause 1.
type ParityPromptResult struct {
	ID                      any       `json:"id"`
	ExpectedTokenIDs        []int64   `json:"expected_token_ids,omitempty"`
	ActualTokenIDs          []int64   `json:"actual_token_ids,omitempty"`
	Margins                 []float64 `json:"margins,omitempty"`
	ExpectedMargins         []float64 `json:"expected_margins,omitempty"`
	ExactTokenMatch         bool      `json:"exact_token_match,omitempty"`
	LogprobOK               *bool     `json:"logprob_ok,omitempty"`
	MaxAbsChosenLogprobDiff *float64  `json:"max_abs_chosen_logprob_diff,omitempty"`
	OK                      bool      `json:"ok,omitempty"`
}

// ParityResult holds the Clause 1 parity block in a receipt or fragment.
type ParityResult struct {
	Mode        string               `json:"mode"`
	MaxAbsLimit float64              `json:"max_abs_limit,omitempty"`
	Prompts     []ParityPromptResult `json:"prompts"`
	Pass        bool                 `json:"pass"`
	Failures    []string             `json:"failures"`
}

// DumpLayerRecord holds one evaluated layer dump record.
type DumpLayerRecord struct {
	Layer               any      `json:"layer"`
	Residency           string   `json:"residency"`
	NanCount            int64    `json:"nan_count"`
	InfCount            int64    `json:"inf_count"`
	NanInfOK            bool     `json:"nan_inf_ok"`
	RelativeL2          *float64 `json:"relative_L2"`
	RelativeL2OK        *bool    `json:"relative_L2_ok"`
	MaxAbs              *float64 `json:"max_abs"`
	MaxAbsBasis         *string  `json:"max_abs_basis"`
	MaxAbsOK            *bool    `json:"max_abs_ok"`
	MaxAbsLimit         float64  `json:"max_abs_limit"`
	HardMaxAbsLimit     float64  `json:"hard_max_abs_limit"`
	ResidentMaxAbsLimit float64  `json:"resident_max_abs_limit"`
	RelativeL2Limit     float64  `json:"relative_L2_limit"`
	Pass                bool     `json:"pass"`
	Failures            []string `json:"failures"`
}

// DumpLayerResult holds the evaluated layer-dump summary block.
type DumpLayerResult struct {
	Checked               int               `json:"checked"`
	Pass                  bool              `json:"pass"`
	NanInfZero            bool              `json:"nan_inf_zero"`
	RelativeL2OK          bool              `json:"relative_L2_ok"`
	MaxAbsOK              bool              `json:"max_abs_ok"`
	RelativeL2Limit       float64           `json:"relative_L2_limit"`
	MaxAbsLimitSpilled    float64           `json:"max_abs_limit_spilled"`
	MaxAbsLimitResident   float64           `json:"max_abs_limit_resident"`
	MaxRelativeL2Observed *float64          `json:"max_relative_L2_observed"`
	MaxAbsObserved        *float64          `json:"max_abs_observed"`
	Records               []DumpLayerRecord `json:"records"`
	Failures              []string          `json:"failures"`
}

// ClauseEvalResult is the typed output of the 9-clause receipt predicate.
type ClauseEvalResult struct {
	OK             bool            `json:"ok"`
	ClauseResults  map[string]bool `json:"clause_results"`
	FailureReasons []string        `json:"failure_reasons"`
}

// ReceiptFragment is the typed payload returned by `kgrun-vm qualify-vm`.
type ReceiptFragment struct {
	P2PMatrix             *bool             `json:"p2p_matrix,omitempty"`
	ARCount               *int64            `json:"ar_count,omitempty"`
	Parity                map[string]any    `json:"parity,omitempty"`
	Benchmark             map[string]any    `json:"benchmark,omitempty"`
	DumpLayer             map[string]any    `json:"dump_layer,omitempty"`
	DumpLayers            []map[string]any  `json:"dump_layers,omitempty"`
	Moe                   []map[string]any  `json:"moe,omitempty"`
	MoeTelemetry          map[string]any    `json:"moe_telemetry,omitempty"`
	Cgroup                *CgroupMetrics    `json:"cgroup,omitempty"`
	OOMKill               *int64            `json:"oom_kill,omitempty"`
	VRAMPeakMiB           []float64         `json:"vram_peak_mib,omitempty"`
	LedgerMiB             []float64         `json:"ledger_mib,omitempty"`
	PinnedMiB             *float64          `json:"pinned_mib,omitempty"`
	TeardownVRAMMiB       []float64         `json:"teardown_vram_mib,omitempty"`
	MetaSplit1Syncs       *int64            `json:"meta_split1_syncs,omitempty"`
	HostCallOverheadPct   *float64          `json:"host_call_overhead_pct,omitempty"`
	HostCallUsPerLayer    *float64          `json:"host_call_us_per_layer,omitempty"`
	CountersWired         *bool             `json:"counters_wired,omitempty"`
	GGUFFDClosed          *bool             `json:"gguf_fd_closed,omitempty"`
	GGUFPostBootReadBytes *int64            `json:"gguf_post_boot_read_bytes,omitempty"`
	RcharDelta            *int64            `json:"rchar_delta,omitempty"`
	Throughput            *ThroughputResult `json:"throughput,omitempty"`
	NvidiaSMI             map[string]any    `json:"nvidia_smi,omitempty"`
	PS                    any               `json:"ps,omitempty"`
	NsysResidualPct       *float64          `json:"nsys_residual_pct,omitempty"`
}

// DecodeReceiptFragment decodes a qualify-vm JSON object into a typed ReceiptFragment.
func DecodeReceiptFragment(raw []byte) (*ReceiptFragment, error) {
	var f ReceiptFragment
	if err := json.Unmarshal(raw, &f); err != nil {
		return nil, err
	}
	return &f, nil
}

// HardwareToMap converts a typed config.Hardware into the map representation
// expected by legacy receipt predicate callers.
func HardwareToMap(hw config.Hardware) map[string]any {
	out := map[string]any{
		"id":                       hw.ID,
		"arch":                     hw.Arch,
		"gpu_count":                hw.GPUCount,
		"vram_per_gpu_mib":         hw.VRAMPerGPUMiB,
		"vram_safety_headroom_mib": hw.VRAMSafetyHeadroomMiB,
		"safety_ceiling_mib":       hw.SafetyCeilingMiB(),
		"engine_cap20_guard_mib":   hw.EngineCap20GuardMiB,
		"ring_min_mib":             hw.RingMinMiB,
		"pinned_hard_cap_mib":      hw.PinnedHardCapMiB,
		"host_ram_headroom_mib":    hw.HostRAMHeadroomMiB,
		"pure_read_bw_gb_s_dual":   hw.PureReadBWGBSDual,
		"fp16_c16f_tflops_dual":    hw.FP16C16FTFLOPSDual,
		"fp16_c32f_tflops_dual":    hw.FP16C32FTFLOPSDual,
	}
	if hw.HostRAMCeilingMiB != nil {
		out["host_ram_ceiling_mib"] = *hw.HostRAMCeilingMiB
	}
	return out
}
