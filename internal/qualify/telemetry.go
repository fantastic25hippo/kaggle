package qualify

import (
	"encoding/json"
	"math"
	"strings"
)

// Host receipt telemetry helpers: constants, JSON object decoding,
// and MOE record normalization.

const (
	// LocalBarMiB mirrors LOCAL_BAR_MIB (post-teardown VRAM hard bar).
	LocalBarMiB = 256.0
	// H2DBWBytesPerSec mirrors H2D_BW_BYTES_PER_SEC (PCIe Gen3 roof).
	H2DBWBytesPerSec = 12.34e9
)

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
	var countersWired any
	if b, ok := raw["counters_wired"].(bool); ok {
		countersWired = b
	}
	var ledgerMiB any
	if lst := asList(raw["ledger_mib"]); len(lst) > 0 {
		outLedger := make([]any, 0, len(lst))
		allNum := true
		for _, e := range lst {
			if f := Fnum(e); f != nil {
				outLedger = append(outLedger, *f)
			} else {
				allNum = false
				break
			}
		}
		if allNum {
			ledgerMiB = outLedger
		}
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
		"ledger_mib":                        ledgerMiB,
		"counters_wired":                    countersWired,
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
