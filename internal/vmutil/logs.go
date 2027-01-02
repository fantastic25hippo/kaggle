package vmutil

import (
	"fmt"
	"strconv"
	"strings"
)

// ParseMoeLines extracts T4X2_OBS_MOE* JSON telemetry objects from engine logs,
// normalizing explicit phase labels ("pp"/"prefill" -> "pp", "tg"/"decode" -> "tg").
func ParseMoeLines(text string) []map[string]any {
	out := []map[string]any{}
	for _, line := range strings.Split(text, "\n") {
		if !strings.Contains(line, "T4X2_OBS_MOE") {
			continue
		}
		phase := ""
		if strings.Contains(line, "T4X2_OBS_MOE_PP") {
			phase = "pp"
		} else if strings.Contains(line, "T4X2_OBS_MOE_TG") {
			phase = "tg"
		}
		marker := strings.Index(line, "T4X2_OBS_MOE")
		rest := line[marker+len("T4X2_OBS_MOE"):]
		brace := strings.Index(rest, "{")
		if brace < 0 {
			continue
		}
		obj := DecodeObjectAt(line, marker+len("T4X2_OBS_MOE")+brace)
		if obj == nil {
			continue
		}
		if ep, ok := obj["phase"].(string); ok {
			switch strings.ToLower(ep) {
			case "pp", "prefill":
				phase = "pp"
			case "tg", "decode":
				phase = "tg"
			}
		}
		if phase != "" {
			obj["phase"] = phase
		}
		out = append(out, obj)
	}
	return out
}

// ParseDumpLines extracts T4X2_LAYER_TAP, T4X2_CB_EVAL, and T4X2_LAYER_DUMP
// JSON objects from engine logs.
func ParseDumpLines(text string) []map[string]any {
	out := []map[string]any{}
	for _, line := range strings.Split(text, "\n") {
		for _, marker := range []string{"T4X2_LAYER_TAP", "T4X2_CB_EVAL", "T4X2_LAYER_DUMP"} {
			mi := strings.Index(line, marker)
			if mi < 0 {
				continue
			}
			brace := strings.Index(line[mi:], "{")
			if brace < 0 {
				break
			}
			if obj := DecodeObjectAt(line, mi+brace); obj != nil {
				out = append(out, obj)
			}
			break
		}
	}
	return out
}

// ParsePeakVRAMPerGPU returns per-GPU maximum MiB from comma-separated
// `nvidia-smi --query-gpu=memory.used` sample lines.
func ParsePeakVRAMPerGPU(raw string) ([]int, error) {
	var peaks []int
	samples := 0
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		vals := make([]int, 0, len(parts))
		valid := true
		for _, p := range parts {
			n, err := strconv.Atoi(strings.TrimSpace(p))
			if err != nil || n < 0 {
				valid = false
				break
			}
			vals = append(vals, n)
		}
		if !valid || len(vals) == 0 {
			continue
		}
		if len(peaks) == 0 {
			peaks = make([]int, len(vals))
		} else if len(vals) != len(peaks) {
			continue
		}
		for i, v := range vals {
			if v > peaks[i] {
				peaks[i] = v
			}
		}
		samples++
	}
	if samples == 0 {
		return nil, fmt.Errorf("no valid per-GPU VRAM samples")
	}
	return peaks, nil
}
