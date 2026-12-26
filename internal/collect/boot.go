package collect

import (
	"encoding/json"
	"fmt"
	"math"
	"sort"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

type BootArtifact struct {
	SchemaVersion     int            `json:"schema_version"`
	RunID             string         `json:"run_id"`
	TSUTC             string         `json:"ts_utc"`
	PlanSHA256        string         `json:"plan_sha256"`
	State             string         `json:"state"`
	HardwareID        string         `json:"hardware_id"`
	EngineID          string         `json:"engine_id"`
	EngineVersion     string         `json:"engine_version"`
	ModelID           string         `json:"model_id"`
	EngineSource      string         `json:"engine_source"`
	ModelSource       string         `json:"model_source"`
	VerifyMode        string         `json:"verify_mode"`
	ModelSizeBytes    int64          `json:"model_size_bytes,omitempty"`
	EffectiveLoadGiBS float64        `json:"effective_load_gib_s,omitempty"`
	ResolvedArgv      []string       `json:"resolved_argv"`
	ResolvedEnvKeys   []string       `json:"resolved_env_keys"`
	StderrSink        string         `json:"stderr_sink"`
	TimingsMS         map[string]int `json:"timings_ms"`
	VRAMPreMiB        []int          `json:"vram_pre_mib"`
	VRAMPostMiB       []int          `json:"vram_post_mib"`
	StopVRAMAfterMiB  []int          `json:"stop_vram_after_mib,omitempty"`
	LogHints          map[string]any `json:"log_hints"`
}

type remoteBootPayload struct {
	State            string         `json:"state"`
	PlanSHA256       string         `json:"plan_sha256"`
	HardwareID       string         `json:"hardware_id"`
	EngineID         string         `json:"engine_id"`
	EngineVersion    string         `json:"engine_version"`
	ModelID          string         `json:"model_id"`
	EngineSource     string         `json:"engine_source"`
	ModelSource      string         `json:"model_source"`
	VerifyMode       string         `json:"verify_mode"`
	ModelSizeBytes   int64          `json:"model_size_bytes"`
	StderrSink       string         `json:"stderr_sink"`
	TimingsMS        map[string]int `json:"timings_ms"`
	VRAMPreMiB       []int          `json:"vram_pre_mib"`
	VRAMPostMiB      []int          `json:"vram_post_mib"`
	StopVRAMAfterMiB []int          `json:"stop_vram_after_mib"`
}

// ComputeEffectiveLoadGiBS computes effective model load throughput in GiB/s rounded to 3 decimals.
func ComputeEffectiveLoadGiBS(modelSizeBytes, launchToReadyMS int64) float64 {
	if modelSizeBytes <= 0 || launchToReadyMS <= 0 {
		return 0
	}
	v := (float64(modelSizeBytes) / (1024 * 1024 * 1024)) / (float64(launchToReadyMS) / 1000.0)
	return math.Round(v*1000) / 1000
}

// AssembleBoot builds a validated schema v2 BootArtifact from a RunPlan, raw remote boot.json, and engine log hints.
func AssembleBoot(p *plan.RunPlan, remoteBootJSON []byte, engineLog, runID string) (*BootArtifact, error) {
	if p == nil {
		return nil, fmt.Errorf("nil RunPlan")
	}
	var rb remoteBootPayload
	if len(strings.TrimSpace(string(remoteBootJSON))) > 0 {
		if err := json.Unmarshal(remoteBootJSON, &rb); err != nil {
			return nil, fmt.Errorf("parse remote boot.json: %w", err)
		}
	}
	envKeys := make([]string, 0, len(p.Env))
	for k := range p.Env {
		envKeys = append(envKeys, k)
	}
	sort.Strings(envKeys)

	stderrSink := rb.StderrSink
	if stderrSink == "" {
		stderrSink = p.StderrSink
	}
	if stderrSink == "" {
		stderrSink = config.StderrFile
	}
	state := rb.State
	if state == "" {
		state = "UNKNOWN"
	}
	timings := rb.TimingsMS
	if timings == nil {
		timings = map[string]int{}
	}
	hints := extractLogHints(engineLog, p.Params)

	return &BootArtifact{
		SchemaVersion:     config.SchemaVersion,
		RunID:             runID,
		TSUTC:             time.Now().UTC().Format(time.RFC3339),
		PlanSHA256:        p.PlanSHA256,
		State:             state,
		HardwareID:        firstNonEmpty(rb.HardwareID, p.HardwareID),
		EngineID:          firstNonEmpty(rb.EngineID, p.EngineID),
		EngineVersion:     firstNonEmpty(rb.EngineVersion, p.EngineVersion),
		ModelID:           firstNonEmpty(rb.ModelID, p.ModelID),
		EngineSource:      rb.EngineSource,
		ModelSource:       rb.ModelSource,
		VerifyMode:        rb.VerifyMode,
		ModelSizeBytes:    rb.ModelSizeBytes,
		EffectiveLoadGiBS: ComputeEffectiveLoadGiBS(rb.ModelSizeBytes, int64(timings["launch_to_ready"])),
		ResolvedArgv:      append([]string(nil), p.Argv...),
		ResolvedEnvKeys:   envKeys,
		StderrSink:        stderrSink,
		TimingsMS:         timings,
		VRAMPreMiB:        rb.VRAMPreMiB,
		VRAMPostMiB:       rb.VRAMPostMiB,
		StopVRAMAfterMiB:  rb.StopVRAMAfterMiB,
		LogHints:          hints,
	}, nil
}

func extractLogHints(logText string, params map[string]any) map[string]any {
	hints := map[string]any{}
	if v, ok := params["split_mode"]; ok {
		hints["split_mode"] = v
	}
	if v, ok := params["kv_type"]; ok {
		hints["kv_type"] = v
	}
	if v, ok := params["flash_attn"]; ok {
		hints["flash_attn"] = v
	}
	low := strings.ToLower(logText)
	if low != "" {
		hints["flash_attn"] = strings.Contains(low, "flash_attn") || strings.Contains(low, "flash attention") || hints["flash_attn"] == "on"
		hints["cuda_graphs"] = strings.Contains(low, "cuda graph") || strings.Contains(low, "graph_reserve") || strings.Contains(low, "cudagraph")
		if strings.Contains(low, "split_mode = tensor") || strings.Contains(low, "split-mode tensor") {
			hints["split_mode"] = "tensor"
		} else if strings.Contains(low, "split_mode = layer") || strings.Contains(low, "split-mode layer") {
			hints["split_mode"] = "layer"
		}
		if strings.Contains(low, "type_k = f16") || strings.Contains(low, "cache_type_k = f16") {
			hints["kv_type"] = "f16"
		}
	}
	return hints
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if v != "" {
			return v
		}
	}
	return ""
}
