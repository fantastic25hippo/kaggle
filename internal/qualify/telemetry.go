package qualify

import (
	"encoding/json"
	"math"
	"regexp"
	"strconv"
	"strings"
)

// Go port of the verify_e2e.py telemetry surface: T4X2_OBS_MOE line
// parsing, backend-output parsing, MOE record normalization, /proc
// rchar + GGUF fd-close checks, cgroup reading, and the GPU teardown
// bar. Golden contract frozen from verify_e2e.py (48-test python suite).

const (
	// LocalBarMiB mirrors LOCAL_BAR_MIB (post-teardown VRAM hard bar).
	LocalBarMiB = 256.0
	// H2DBWBytesPerSec mirrors H2D_BW_BYTES_PER_SEC (PCIe Gen3 roof).
	H2DBWBytesPerSec = 12.34e9
)

var (
	timingPPRe = regexp.MustCompile(`prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*tokens.*?([0-9.]+)\s*tokens per second`)
	// python uses (?<!prompt )eval — RE2 has no lookbehind, guarded in code.
	timingTGRe    = regexp.MustCompile(`eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*([0-9]+)\s*runs.*?([0-9.]+)\s*tokens per second`)
	tokenLineRe   = regexp.MustCompile(`T4X2_TOKEN\s+(\{.*\}|id\s*=\s*(\d+).*?logprob\s*=\s*([-+0-9.eE]+))`)
	parityJSONLis = []string{"generated_token_ids", "chosen_logprobs", "pp_tok_s", "tg_tok_s",
		"prompt_ms", "predicted_ms", "prompt_token_count", "generated_token_count"}
)

// isPromptEvalLine reports whether the TG timing match is actually a
// prompt-eval line (python (?<!prompt )eval lookbehind equivalent).
func isPromptEvalLine(line string) bool {
	idx := timingTGRe.FindStringIndex(line)
	if idx == nil {
		return false
	}
	return strings.HasSuffix(line[:idx[0]], "prompt ")
}

// DecodeObjectAt mirrors _decode_obj_at via a streaming JSON decoder.
func DecodeObjectAt(text string, start int) map[string]any {
	if start < 0 || start >= len(text) {
		return nil
	}
	dec := json.NewDecoder(strings.NewReader(text[start:]))
	var obj map[string]any
	if err := dec.Decode(&obj); err != nil || obj == nil {
		return nil
	}
	return obj
}

// ParseMoeLine mirrors parse_moe_line: extracts the JSON object after
// T4X2_OBS_MOE(_PP|_TG), with an explicit obj["phase"] winning over the
// marker suffix. Returns nil when no object decodes.
func ParseMoeLine(line string) map[string]any {
	if !strings.Contains(line, "T4X2_OBS_MOE") {
		return nil
	}
	phase := ""
	if strings.Contains(line, "T4X2_OBS_MOE_PP") {
		phase = "pp"
	} else if strings.Contains(line, "T4X2_OBS_MOE_TG") {
		phase = "tg"
	}
	marker := strings.Index(line, "T4X2_OBS_MOE")
	brace := strings.Index(line[marker+len("T4X2_OBS_MOE"):], "{")
	if brace < 0 {
		return nil
	}
	obj := DecodeObjectAt(line, marker+len("T4X2_OBS_MOE")+brace)
	if obj == nil {
		return nil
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
	return obj
}

// ParsedBackendOutput mirrors parse_backend_output's return dict.
type ParsedBackendOutput struct {
	GeneratedTokenIDs   []int64          `json:"generated_token_ids"`
	ChosenLogprobs      []float64        `json:"chosen_logprobs"`
	PPTokS              *float64         `json:"pp_tok_s"`
	TGTokS              *float64         `json:"tg_tok_s"`
	PromptMS            *float64         `json:"prompt_ms"`
	PredictedMS         *float64         `json:"predicted_ms"`
	PromptTokenCount    *int64           `json:"prompt_token_count"`
	GeneratedTokenCount *int64           `json:"generated_token_count"`
	Moe                 []map[string]any `json:"moe"`
	DumpLayers          []map[string]any `json:"dump_layers"`
	Timings             []any            `json:"timings"`
}

// ParseBackendOutput mirrors parse_backend_output: MOE lines, layer
// tap/dump JSON, parity/token/step JSON payloads, llama.cpp timing
// lines, and T4X2_TOKEN lines.
func ParseBackendOutput(text string) ParsedBackendOutput {
	parsed := ParsedBackendOutput{
		GeneratedTokenIDs: []int64{}, ChosenLogprobs: []float64{},
		Moe: []map[string]any{}, DumpLayers: []map[string]any{}, Timings: []any{},
	}
	applyObj := func(obj map[string]any, keys []string) {
		for _, k := range keys {
			v, ok := obj[k]
			if !ok {
				continue
			}
			switch k {
			case "generated_token_ids":
				parsed.GeneratedTokenIDs = parityIntList(v)
			case "chosen_logprobs":
				parsed.ChosenLogprobs = parityFloatList(v)
			case "pp_tok_s":
				parsed.PPTokS = Fnum(v)
			case "tg_tok_s":
				parsed.TGTokS = Fnum(v)
			case "prompt_ms":
				parsed.PromptMS = Fnum(v)
			case "predicted_ms":
				parsed.PredictedMS = Fnum(v)
			case "prompt_token_count":
				if n, ok := parityNumInt(v); ok {
					parsed.PromptTokenCount = &n
				}
			case "generated_token_count":
				if n, ok := parityNumInt(v); ok {
					parsed.GeneratedTokenCount = &n
				}
			}
		}
	}
	for _, rawLine := range strings.Split(text, "\n") {
		line := strings.TrimSpace(rawLine)
		if line == "" {
			continue
		}
		if strings.Contains(line, "T4X2_OBS_MOE") {
			if obj := ParseMoeLine(line); obj != nil {
				parsed.Moe = append(parsed.Moe, obj)
			}
		}
		for _, marker := range []string{"T4X2_LAYER_TAP", "T4X2_CB_EVAL", "T4X2_LAYER_DUMP"} {
			if strings.Contains(line, marker) {
				if b := strings.Index(line[strings.Index(line, marker):], "{"); b >= 0 {
					if obj := DecodeObjectAt(line, strings.Index(line, marker)+b); obj != nil {
						parsed.DumpLayers = append(parsed.DumpLayers, obj)
					}
				}
				break
			}
		}
		if strings.Contains(line, "T4X2_PARITY_JSON") || strings.Contains(line, "T4X2_TOKENS") || strings.Contains(line, "T4X2_STEP_JSON") {
			if b := strings.Index(line, "{"); b >= 0 {
				if obj := DecodeObjectAt(line, b); obj != nil {
					applyObj(obj, parityJSONLis)
				}
			}
		}
		if m := timingPPRe.FindStringSubmatch(line); m != nil {
			if f, err := strconv.ParseFloat(m[1], 64); err == nil {
				parsed.PromptMS = &f
			}
			if n, err := strconv.ParseInt(m[2], 10, 64); err == nil {
				parsed.PromptTokenCount = &n
			}
			if f, err := strconv.ParseFloat(m[3], 64); err == nil {
				parsed.PPTokS = &f
			}
		}
		if m := timingTGRe.FindStringSubmatch(line); m != nil && !isPromptEvalLine(line) {
			if f, err := strconv.ParseFloat(m[1], 64); err == nil {
				parsed.PredictedMS = &f
			}
			if n, err := strconv.ParseInt(m[2], 10, 64); err == nil {
				parsed.GeneratedTokenCount = &n
			}
			if f, err := strconv.ParseFloat(m[3], 64); err == nil {
				parsed.TGTokS = &f
			}
		}
		if m := tokenLineRe.FindStringSubmatch(line); m != nil {
			var tid int64
			var lp float64
			okTok := false
			if strings.HasPrefix(m[1], "{") {
				var obj map[string]any
				if err := json.Unmarshal([]byte(m[1]), &obj); err == nil {
					idv := obj["id"]
					if idv == nil {
						idv = obj["token_id"]
					}
					if n, ok := parityNumInt(idv); ok {
						tid = n
						okTok = true
					}
					lpv := obj["logprob"]
					if lpv == nil {
						lpv = obj["chosen_logprob"]
					}
					if f := Fnum(lpv); f != nil {
						lp = *f
					}
				}
			} else {
				if n, err := strconv.ParseInt(m[2], 10, 64); err == nil {
					tid = n
					okTok = true
				}
				if f, err := strconv.ParseFloat(m[3], 64); err == nil {
					lp = f
				}
			}
			if okTok {
				parsed.GeneratedTokenIDs = append(parsed.GeneratedTokenIDs, tid)
				parsed.ChosenLogprobs = append(parsed.ChosenLogprobs, lp)
			}
		}
		if strings.HasPrefix(line, "{") && strings.Contains(line, "generated_token_ids") {
			if obj := DecodeObjectAt(line, 0); obj != nil {
				applyObj(obj, []string{"generated_token_ids", "chosen_logprobs", "pp_tok_s", "tg_tok_s", "prompt_ms", "predicted_ms"})
			}
		}
	}
	return parsed
}

func firstIntVal(raw map[string]any, keys ...string) *int64 {
	for _, key := range keys {
		v, ok := raw[key]
		if !ok {
			continue
		}
		if _, isBool := v.(bool); isBool {
			continue
		}
		if f := Fnum(v); f != nil {
			n := int64(*f)
			return &n
		}
		if n, ok := v.(json.Number); ok {
			if iv, err := n.Int64(); err == nil {
				return &iv
			}
		}
	}
	return nil
}

func firstIntOr0(raw map[string]any, keys ...string) int64 {
	if p := firstIntVal(raw, keys...); p != nil {
		return *p
	}
	return 0
}

func nullableInt(p *int64) any {
	if p == nil {
		return nil
	}
	return *p
}

func nullableFloatVal(v any) any {
	if f := Fnum(v); f != nil {
		return *f
	}
	return nil
}

// NormalizeMoeRecord mirrors normalize_moe_record (byte-weighted hit
// pct + reported/access/hit+miss/estimate count cascade).
func NormalizeMoeRecord(raw map[string]any) map[string]any {
	if raw == nil {
		raw = map[string]any{}
	}
	hitCount := firstIntVal(raw, "global_hits", "global_hit_count", "hit_count")
	if hitCount == nil {
		n := firstIntOr0(raw, "tg_hits", "hits") + firstIntOr0(raw, "pp_hits")
		hitCount = &n
	}
	hitBytesRaw := firstIntVal(raw, "global_hit_bytes", "hit_bytes")
	missBytesP := firstIntVal(raw, "h2d_miss_bytes", "miss_bytes")
	var missBytes int64
	if missBytesP != nil {
		missBytes = *missBytesP
	} else {
		missBytes = firstIntOr0(raw, "tg_miss_bytes") + firstIntOr0(raw, "pp_miss_bytes") + firstIntOr0(raw, "sched_copy_miss_bytes")
	}
	reportedPctBytes := Fnum(raw["global_hit_pct_bytes"])
	perGPU := []float64{0.0, 0.0}
	if lst := asList(raw["per_gpu_hit_pct"]); lst != nil {
		perGPU = []float64{}
		for _, e := range lst {
			if f := Fnum(e); f != nil {
				perGPU = append(perGPU, *f)
			} else {
				perGPU = append(perGPU, 0)
			}
		}
		for len(perGPU) < 2 {
			perGPU = append(perGPU, 0)
		}
	}
	var hitBytes int64
	var hitPctBytes float64
	hitPctBytesMethod := ""
	if hitBytesRaw != nil {
		hitBytes = *hitBytesRaw
		total := hitBytes + missBytes
		if total > 0 {
			hitPctBytes = 100.0 * float64(hitBytes) / float64(total)
			hitPctBytesMethod = "computed_hit_over_total_bytes"
		} else if reportedPctBytes != nil {
			hitPctBytes = *reportedPctBytes
			hitPctBytesMethod = "reported"
		} else {
			hitPctBytesMethod = "zero_bytes"
		}
	} else if reportedPctBytes != nil {
		hitPctBytes = *reportedPctBytes
		hitPctBytesMethod = "reported"
		if missBytes > 0 && hitPctBytes > 0 && hitPctBytes < 100.0 {
			hitBytes = int64(math.Round(float64(missBytes) * hitPctBytes / (100.0 - hitPctBytes)))
		} else if hitPctBytes >= 100.0 {
			hitBytes = missBytes
		}
	} else {
		hitPctBytesMethod = "zero_bytes"
	}
	missCountHint := firstIntVal(raw, "global_misses", "global_miss_count", "misses", "miss_count")
	var hitPctCount float64
	countMethod := ""
	if f := Fnum(raw["global_hit_pct_count"]); f != nil {
		if _, isBool := raw["global_hit_pct_count"].(bool); !isBool {
			hitPctCount = *f
			countMethod = "reported"
		}
	}
	if countMethod == "" {
		if af := Fnum(raw["global_access_count"]); af != nil && *af > 0 {
			hitPctCount = 100.0 * float64(*hitCount) / *af
			countMethod = "reported_access_count"
		} else if missCountHint != nil {
			total := *hitCount + *missCountHint
			if total > 0 {
				hitPctCount = 100.0 * float64(*hitCount) / float64(total)
			}
			countMethod = "hit_count_over_hit_plus_miss_count"
		} else if *hitCount <= 0 {
			countMethod = "zero_hits"
		} else if missBytes <= 0 {
			hitPctCount = 100.0
			countMethod = "zero_miss_bytes"
		} else if hitBytes > 0 {
			avg := float64(hitBytes) / float64(*hitCount)
			missEst := int64(math.Round(float64(missBytes) / avg))
			total := *hitCount + missEst
			if total > 0 {
				hitPctCount = 100.0 * float64(*hitCount) / float64(total)
			}
			countMethod = "estimated_from_avg_hit_bytes"
		} else {
			countMethod = "unavailable"
		}
	}
	var derivedMisses *int64
	if *hitCount > 0 && hitBytes > 0 {
		d := int64(math.Round(float64(missBytes) / (float64(hitBytes) / float64(*hitCount))))
		derivedMisses = &d
	}
	globalMisses := missCountHint
	if globalMisses == nil {
		globalMisses = derivedMisses
	}
	exposed := 0.0
	if f := Fnum(raw["exposed_pcie_h2d_ms"]); f != nil {
		exposed = *f
	} else if f := Fnum(raw["exposed_h2d_ms"]); f != nil {
		exposed = *f
	}
	nominalMs := float64(missBytes) / H2DBWBytesPerSec * 1000.0
	hiddenEst := math.Max(0.0, nominalMs-exposed)
	perGPUAny := []any{perGPU[0], perGPU[1]}
	if len(perGPU) > 2 {
		for _, v := range perGPU[2:] {
			perGPUAny = append(perGPUAny, v)
		}
	}
	var ggufFdClosed any
	if b, ok := raw["gguf_fd_closed"].(bool); ok {
		ggufFdClosed = b
	}
	exposedPresent := Fnum(raw["exposed_h2d_ms"]) != nil
	return map[string]any{
		"global_hit_pct_count": hitPctCount, "global_hit_pct_count_method": countMethod,
		"global_hit_pct_bytes": hitPctBytes, "global_hit_pct_bytes_method": hitPctBytesMethod,
		"global_hits": *hitCount, "global_misses": nullableInt(globalMisses),
		"global_hit_count": *hitCount, "global_hit_bytes": hitBytes,
		"miss_count_est": nullableInt(globalMisses),
		"tg_hits":        firstIntOr0(raw, "tg_hits", "hits"), "hits": firstIntOr0(raw, "hits", "tg_hits"),
		"tg_misses": firstIntOr0(raw, "tg_misses", "misses"), "misses": firstIntOr0(raw, "misses", "tg_misses"),
		"tg_miss_bytes": firstIntOr0(raw, "tg_miss_bytes"),
		"pp_hits":       firstIntOr0(raw, "pp_hits"), "pp_misses": firstIntOr0(raw, "pp_misses"),
		"pp_miss_bytes":                     firstIntOr0(raw, "pp_miss_bytes"),
		"cpu_experts":                       firstIntOr0(raw, "cpu_experts"),
		"sched_copy_misses":                 nullableInt(firstIntVal(raw, "sched_copy_misses")),
		"sched_copy_miss_bytes":             nullableInt(firstIntVal(raw, "sched_copy_miss_bytes")),
		"sync_counter":                      nullableInt(firstIntVal(raw, "sync_counter")),
		"graph_recapture_count":             nullableInt(firstIntVal(raw, "graph_recapture_count")),
		"spilled_expert_cpu_fallback_count": nullableInt(firstIntVal(raw, "spilled_expert_cpu_fallback_count", "cpu_experts")),
		"hot_eviction_on_miss_count":        nullableInt(firstIntVal(raw, "hot_eviction_on_miss_count")),
		"gguf_fd_closed":                    ggufFdClosed,
		"gguf_post_boot_read_bytes":         nullableInt(firstIntVal(raw, "gguf_post_boot_read_bytes")),
		"pinned_mib":                        nullableFloatVal(raw["pinned_mib"]),
		"cold_pool_mib":                     nullableFloatVal(raw["cold_pool_mib"]),
		"hot_bank_mib":                      nullableFloatVal(raw["hot_bank_mib"]),
		"meta_split1_syncs":                 nullableInt(firstIntVal(raw, "meta_split1_syncs")),
		"host_call_overhead_pct":            nullableFloatVal(raw["host_call_overhead_pct"]),
		"host_call_us_per_layer":            nullableFloatVal(raw["host_call_us_per_layer"]),
		"per_gpu_hit_pct":                   perGPUAny, "local_per_gpu_hit_pct": perGPUAny,
		"h2d_miss_bytes": missBytes, "exposed_h2d_ms": exposed,
		"exposed_h2d_ms_present": exposedPresent,
		"exposed_pcie_h2d_ms":    exposed,
		"nominal_h2d_ms_at_roof": nominalMs, "hidden_h2d_estimate_ms": hiddenEst,
	}
}
