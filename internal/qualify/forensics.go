package qualify

import (
	"bufio"
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"sort"
	"strconv"
	"strings"
)

// PCIEGen3BytesPerSec is the nominal PCIe gen3 bandwidth used by the
// original Python analyzer (analyze_forensics.py).
const PCIEGen3BytesPerSec = 12.34e9

var requiredTopKeys = []string{"n_layers", "n_expert_max", "n_hot", "n_stage", "n_cold", "n_slots", "hot_policy", "layers"}

// ForensicsError mirrors the Python ForensicsError (fail-closed input).
type ForensicsError struct{ Msg string }

func (e *ForensicsError) Error() string { return e.Msg }

func ferr(format string, args ...any) error {
	return &ForensicsError{Msg: fmt.Sprintf(format, args...)}
}

var errEOF = errors.New("EOF")

// ParseRecords reads candidates (lines containing '{') from r using a
// bufio.Reader (no Scanner token limit), failing closed exactly like the
// Python parse_records: a malformed or non-forensics final candidate is an
// error, earlier bad lines are skipped.
func ParseRecords(r io.Reader) ([]map[string]any, error) {
	br := bufio.NewReader(r)
	var candidates [][]byte
	for {
		line, err := br.ReadBytes('\n')
		if len(line) > 0 && bytes.Contains(line, []byte("{")) {
			candidates = append(candidates, line)
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				break
			}
			return nil, err
		}
	}
	if len(candidates) == 0 {
		return nil, ferr("zero forensics records (no JSON lines found)")
	}
	var records []map[string]any
	lastOK := false
	for idx, line := range candidates {
		isLast := idx == len(candidates)-1
		obj, derr := decodeOneJSON(line[bytes.IndexByte(line, '{'):])
		if derr != nil {
			if isLast {
				return nil, ferr("malformed final forensics record")
			}
			continue
		}
		m, isMap := obj.(map[string]any)
		if isMap && m["event"] == "t4x2_forensics" {
			records = append(records, m)
			lastOK = true
		} else if isLast {
			return nil, ferr("final JSON line is not a t4x2_forensics record")
		}
	}
	if len(records) == 0 || !lastOK {
		return nil, ferr("zero valid forensics records")
	}
	return records, nil
}

func decodeOneJSON(b []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	// Reject trailing garbage like Python's json.loads.
	var extra any
	if err := dec.Decode(&extra); !errors.Is(err, io.EOF) {
		if err == nil {
			return nil, fmt.Errorf("trailing data")
		}
		return nil, err
	}
	return v, nil
}

// LoadRecord parses the final forensics record from r and validates the
// required top-level and per-layer keys, mirroring Python load_record.
func LoadRecord(r io.Reader) (map[string]any, error) {
	records, err := ParseRecords(r)
	if err != nil {
		return nil, err
	}
	rec := records[len(records)-1]
	for _, key := range requiredTopKeys {
		if _, ok := rec[key]; !ok {
			return nil, ferr("forensics record missing required key: %s", key)
		}
	}
	layers, ok := rec["layers"].([]any)
	if !ok || len(layers) == 0 {
		return nil, ferr("forensics record has no layers")
	}
	for _, lv := range layers {
		layer, ok := lv.(map[string]any)
		if !ok {
			return nil, ferr("layer missing required key: il")
		}
		for _, key := range []string{"il", "n_expert", "tg", "pp", "tg_hist", "pp_hist"} {
			if _, ok := layer[key]; !ok {
				return nil, ferr("layer missing required key: %s", key)
			}
		}
	}
	return rec, nil
}

// pythonInt mirrors Python int(x) for JSON-decoded values: floats truncate
// toward zero, decimal strings parse, bools become 1/0.
func pythonInt(v any) (int64, error) {
	switch x := v.(type) {
	case json.Number:
		s := x.String()
		if n, err := strconv.ParseInt(strings.TrimSpace(s), 10, 64); err == nil {
			return n, nil
		}
		f, err := strconv.ParseFloat(s, 64)
		if err != nil {
			return 0, err
		}
		return int64(f), nil
	case float64:
		return int64(x), nil
	case int:
		return int64(x), nil
	case int64:
		return x, nil
	case string:
		n, err := strconv.ParseInt(strings.TrimSpace(x), 10, 64)
		if err != nil {
			// Python rejects "8.5"/"1e3" here; keep the failure.
			return 0, err
		}
		return n, nil
	case bool:
		if x {
			return 1, nil
		}
		return 0, nil
	default:
		return 0, fmt.Errorf("int() argument must be a number, not %T", v)
	}
}

func intField(m map[string]any, key string) (int64, error) {
	v, ok := m[key]
	if !ok {
		return 0, ferr("forensics record missing required key: %s", key)
	}
	return pythonInt(v)
}

// Dense expands a sparse {expert: count} histogram to length n, skipping
// unparseable/out-of-range/non-positive entries, like Python dense().
func Dense(histSparse any, n int) []int64 {
	out := make([]int64, n)
	m, ok := histSparse.(map[string]any)
	if !ok {
		return out
	}
	for k, v := range m {
		e, err1 := strconv.ParseInt(strings.TrimSpace(k), 10, 64)
		c, err2 := pythonInt(v)
		if err1 != nil || err2 != nil {
			continue
		}
		if e >= 0 && e < int64(n) && c > 0 {
			out[e] += c
		}
	}
	return out
}

func sumCounts(counts []int64) int64 {
	var t int64
	for _, c := range counts {
		t += c
	}
	return t
}

// EntropyNorm is the normalized (by log2(n)) Shannon entropy, as in Python.
func EntropyNorm(counts []int64) float64 {
	total := sumCounts(counts)
	n := len(counts)
	if total <= 0 || n <= 1 {
		return 0.0
	}
	h := 0.0
	for _, c := range counts {
		if c > 0 {
			p := float64(c) / float64(total)
			h -= p * math.Log2(p)
		}
	}
	return h / math.Log2(float64(n))
}

// Gini computes the Gini coefficient exactly as the Python implementation.
func Gini(counts []int64) float64 {
	total := sumCounts(counts)
	n := len(counts)
	if total <= 0 || n == 0 {
		return 0.0
	}
	xs := append([]int64(nil), counts...)
	sort.Slice(xs, func(i, j int) bool { return xs[i] < xs[j] })
	var cum int64
	for i, x := range xs {
		cum += int64(i+1) * x
	}
	return (2.0*float64(cum))/(float64(n)*float64(total)) - (float64(n)+1.0)/float64(n)
}

func coverage(counts []int64, experts []int) float64 {
	total := sumCounts(counts)
	if total <= 0 {
		return 0.0
	}
	var s int64
	for _, e := range experts {
		if e >= 0 && e < len(counts) {
			s += counts[e]
		}
	}
	return 100.0 * float64(s) / float64(total)
}

func orderByCountDesc(counts []int64) []int {
	order := make([]int, len(counts))
	for i := range order {
		order[i] = i
	}
	sort.Slice(order, func(a, b int) bool {
		ea, eb := order[a], order[b]
		if counts[ea] != counts[eb] {
			return counts[ea] > counts[eb]
		}
		return ea < eb
	})
	return order
}

func topKExperts(counts []int64, k int) []int {
	if k <= 0 {
		return nil
	}
	order := orderByCountDesc(counts)
	if k < len(order) {
		order = order[:k]
	}
	return order
}

// TopKCoverage is the oracle top-k coverage percentage.
func TopKCoverage(counts []int64, k int) float64 {
	if k <= 0 {
		return 0.0
	}
	return coverage(counts, topKExperts(counts, k))
}

// RankedCoverage is the coverage of demand by experts ranked by rankCounts
// descending (tie: lower id first).
func RankedCoverage(demand, rankCounts []int64, k int) float64 {
	if k <= 0 {
		return 0.0
	}
	return coverage(demand, topKExperts(rankCounts, k))
}

// PhaseSummary holds per-phase statistics for a layer or the aggregate.
type PhaseSummary struct {
	TotalSelections            int64    `json:"total_selections"`
	EntropyNorm                float64  `json:"entropy_norm"`
	Gini                       float64  `json:"gini"`
	UniqueExperts              int64    `json:"unique_experts"`
	PrefixCoveragePct          float64  `json:"prefix_coverage_pct"`
	OracleTopNHotCoveragePct   float64  `json:"oracle_topnhot_coverage_pct"`
	OracleTopNCap20CoveragePct *float64 `json:"oracle_topn_cap20_coverage_pct,omitempty"`
}

// LayerResult is the per-layer analysis entry.
type LayerResult struct {
	IL      int64        `json:"il"`
	NExpert int64        `json:"n_expert"`
	Tg      PhaseSummary `json:"tg"`
	Pp      PhaseSummary `json:"pp"`
}

// Overlap holds prefill-to-decode overlap statistics.
type Overlap struct {
	TgSelectionsSeenInPPPct        float64  `json:"tg_selections_seen_in_pp_pct"`
	PPRankedTopNHotTgCoveragePct   float64  `json:"pp_ranked_topnhot_tg_coverage_pct"`
	PPRankedTopNCap20TgCoveragePct *float64 `json:"pp_ranked_topn_cap20_tg_coverage_pct"`
}

// GainsPctPoints holds oracle/pp-ranked gains over the static prefix.
type GainsPctPoints struct {
	OracleMinusPrefixTg   float64 `json:"oracle_minus_prefix_tg"`
	PPRankedMinusPrefixTg float64 `json:"pp_ranked_minus_prefix_tg"`
}

// DecodeMissAnatomy holds aggregated tg decode-miss counters and estimates.
type DecodeMissAnatomy struct {
	HotHits                      int64   `json:"hot_hits"`
	StageHits                    int64   `json:"stage_hits"`
	Misses                       int64   `json:"misses"`
	MissBytesDev0                int64   `json:"miss_bytes_dev0"`
	MissBytesDualGPU2x           int64   `json:"miss_bytes_dual_gpu_2x"`
	TokensEstMeanTgCallsPerLayer float64 `json:"tokens_est_mean_tg_calls_per_layer"`
	ColdMissesPerToken           float64 `json:"cold_misses_per_token"`
	MissesPerLayer               float64 `json:"misses_per_layer"`
	CpuMemcpyMs                  float64 `json:"cpu_memcpy_ms"`
	PumpTotalMs                  float64 `json:"pump_total_ms"`
	PumpOtherMs                  float64 `json:"pump_other_ms"`
	PcieNominalMsDev0            float64 `json:"pcie_nominal_ms_dev0"`
	PcieNominalMsDualGPUTotal    float64 `json:"pcie_nominal_ms_dual_gpu_total"`
}

// Result is the full analysis output (t4x2_forensics_analysis event).
type Result struct {
	Event             string            `json:"event"`
	HotPolicy         any               `json:"hot_policy"`
	NLayers           int64             `json:"n_layers"`
	NExpertMax        int64             `json:"n_expert_max"`
	NHot              int64             `json:"n_hot"`
	NStage            int64             `json:"n_stage"`
	NCold             int64             `json:"n_cold"`
	NSlots            int64             `json:"n_slots"`
	Cap20NHot         *int              `json:"cap20_n_hot"`
	MinGainPct        float64           `json:"min_gain_pct"`
	Boot              any               `json:"boot"`
	Tg                PhaseSummary      `json:"tg"`
	Pp                PhaseSummary      `json:"pp"`
	Overlap           Overlap           `json:"overlap"`
	GainsPctPoints    GainsPctPoints    `json:"gains_pct_points"`
	DecodeMissAnatomy DecodeMissAnatomy `json:"decode_miss_anatomy"`
	Layers            []LayerResult     `json:"layers"`
	Verdict           string            `json:"verdict"`
}

type phaseAgg struct {
	histTotal     int64
	prefixWsum    float64
	oracleWsum    float64
	oracleCapWsum float64
	entropyWsum   float64
	giniWsum      float64
	unique        int64
}

func phaseStats(counts []int64, nHot int, cap20 *int) PhaseSummary {
	total := sumCounts(counts)
	var uniq int64
	for _, c := range counts {
		if c > 0 {
			uniq++
		}
	}
	prefix := make([]int, 0, nHot)
	for e := 0; e < nHot && e < len(counts); e++ {
		prefix = append(prefix, e)
	}
	s := PhaseSummary{
		TotalSelections:          total,
		EntropyNorm:              EntropyNorm(counts),
		Gini:                     Gini(counts),
		UniqueExperts:            uniq,
		PrefixCoveragePct:        coverage(counts, prefix),
		OracleTopNHotCoveragePct: TopKCoverage(counts, nHot),
	}
	if cap20 != nil {
		v := TopKCoverage(counts, *cap20)
		s.OracleTopNCap20CoveragePct = &v
	}
	return s
}

func wavg(wsum float64, total int64) float64 {
	if total > 0 {
		return wsum / float64(total)
	}
	return 0.0
}

func counterInt(m map[string]any, key string) (int64, error) {
	v, ok := m[key]
	if !ok {
		return 0, nil
	}
	return pythonInt(v)
}
