package qualify

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Analyze computes the forensics analysis for a validated record, mirroring
// Python analyze(). cap20NHot may be nil (no Cap20 variants computed).
func Analyze(rec map[string]any, cap20NHot *int, minGainPct float64) (Result, error) {
	nHot64, err := intField(rec, "n_hot")
	if err != nil {
		return Result{}, err
	}
	nExpertMax64, err := intField(rec, "n_expert_max")
	if err != nil {
		return Result{}, err
	}
	nHot := int(nHot64)
	layersRaw, ok := rec["layers"].([]any)
	if !ok {
		return Result{}, ferr("forensics record has no layers")
	}
	agg := map[string]*phaseAgg{"tg": {}, "pp": {}}
	var seenNum, seenDen int64
	var ppRankedNum, ppRankedCapNum float64
	tgMiss := DecodeMissAnatomy{}
	var tgCallsLayers []int64
	var layersOut []LayerResult
	var cpuNs, pumpTotalNs, pumpOtherNs int64

	for _, lv := range layersRaw {
		layer, ok := lv.(map[string]any)
		if !ok {
			return Result{}, ferr("layer missing required key: il")
		}
		ne64, err := pythonInt(layer["n_expert"])
		if err != nil {
			return Result{}, err
		}
		il64, err := pythonInt(layer["il"])
		if err != nil {
			return Result{}, err
		}
		ne := int(ne64)
		tgCounts := Dense(layer["tg_hist"], ne)
		ppCounts := Dense(layer["pp_hist"], ne)
		hists := map[string][]int64{"tg": tgCounts, "pp": ppCounts}
		entry := LayerResult{IL: il64, NExpert: ne64}
		for _, phase := range []string{"tg", "pp"} {
			counts := hists[phase]
			st := phaseStats(counts, nHot, cap20NHot)
			if phase == "tg" {
				entry.Tg = st
			} else {
				entry.Pp = st
			}
			a := agg[phase]
			a.histTotal += st.TotalSelections
			a.prefixWsum += st.PrefixCoveragePct * float64(st.TotalSelections)
			a.oracleWsum += st.OracleTopNHotCoveragePct * float64(st.TotalSelections)
			if cap20NHot != nil && st.OracleTopNCap20CoveragePct != nil {
				a.oracleCapWsum += *st.OracleTopNCap20CoveragePct * float64(st.TotalSelections)
			}
			a.entropyWsum += st.EntropyNorm * float64(st.TotalSelections)
			a.giniWsum += st.Gini * float64(st.TotalSelections)
			a.unique += st.UniqueExperts
		}
		tgTotalLayer := sumCounts(tgCounts)
		for e, c := range tgCounts {
			if ppCounts[e] > 0 {
				seenNum += c
			}
		}
		seenDen += tgTotalLayer
		ppRankedNum += (RankedCoverage(tgCounts, ppCounts, nHot) / 100.0) * float64(tgTotalLayer)
		if cap20NHot != nil {
			ppRankedCapNum += (RankedCoverage(tgCounts, ppCounts, *cap20NHot) / 100.0) * float64(tgTotalLayer)
		}
		tgc, ok := layer["tg"].(map[string]any)
		if !ok {
			return Result{}, fmt.Errorf("'tg' counters must be an object")
		}
		for _, f := range []string{"hot_hits", "stage_hits", "misses", "miss_bytes_dev0", "cpu_memcpy_ns", "pump_total_ns", "pump_other_ns"} {
			v, err := counterInt(tgc, f)
			if err != nil {
				return Result{}, err
			}
			switch f {
			case "hot_hits":
				tgMiss.HotHits += v
			case "stage_hits":
				tgMiss.StageHits += v
			case "misses":
				tgMiss.Misses += v
			case "miss_bytes_dev0":
				tgMiss.MissBytesDev0 += v
			case "cpu_memcpy_ns":
				cpuNs += v
			case "pump_total_ns":
				pumpTotalNs += v
			case "pump_other_ns":
				pumpOtherNs += v
			}
		}
		calls, err := counterInt(tgc, "calls")
		if err != nil {
			return Result{}, err
		}
		if calls > 0 {
			tgCallsLayers = append(tgCallsLayers, calls)
		}
		layersOut = append(layersOut, entry)
	}

	summary := map[string]PhaseSummary{}
	for _, phase := range []string{"tg", "pp"} {
		a := agg[phase]
		s := PhaseSummary{
			TotalSelections:          a.histTotal,
			EntropyNorm:              wavg(a.entropyWsum, a.histTotal),
			Gini:                     wavg(a.giniWsum, a.histTotal),
			UniqueExperts:            a.unique,
			PrefixCoveragePct:        wavg(a.prefixWsum, a.histTotal),
			OracleTopNHotCoveragePct: wavg(a.oracleWsum, a.histTotal),
		}
		if cap20NHot != nil {
			v := wavg(a.oracleCapWsum, a.histTotal)
			s.OracleTopNCap20CoveragePct = &v
		}
		summary[phase] = s
	}

	prefixTg := summary["tg"].PrefixCoveragePct
	oracleTg := summary["tg"].OracleTopNHotCoveragePct
	gainOracle := oracleTg - prefixTg
	ppRankedCov := 0.0
	if seenDen > 0 {
		ppRankedCov = 100.0 * ppRankedNum / float64(seenDen)
	}
	gainPP := ppRankedCov - prefixTg
	var ppRankedCap *float64
	if cap20NHot != nil {
		v := 0.0
		if seenDen > 0 {
			v = 100.0 * ppRankedCapNum / float64(seenDen)
		}
		ppRankedCap = &v
	}

	tokensEst := 0.0
	if len(tgCallsLayers) > 0 {
		var sum int64
		for _, c := range tgCallsLayers {
			sum += c
		}
		tokensEst = float64(sum) / float64(len(tgCallsLayers))
	}
	missBytes := tgMiss.MissBytesDev0
	tgMiss.CpuMemcpyMs = float64(cpuNs) / 1e6
	tgMiss.PumpTotalMs = float64(pumpTotalNs) / 1e6
	tgMiss.PumpOtherMs = float64(pumpOtherNs) / 1e6
	tgMiss.MissBytesDualGPU2x = 2 * missBytes
	tgMiss.TokensEstMeanTgCallsPerLayer = tokensEst
	if tokensEst > 0 {
		tgMiss.ColdMissesPerToken = float64(tgMiss.Misses) / tokensEst
	}
	if len(layersOut) > 0 {
		tgMiss.MissesPerLayer = float64(tgMiss.Misses) / float64(len(layersOut))
	}
	tgMiss.PcieNominalMsDev0 = float64(missBytes) / PCIEGen3BytesPerSec * 1000.0
	tgMiss.PcieNominalMsDualGPUTotal = 2 * float64(missBytes) / PCIEGen3BytesPerSec * 1000.0

	verdict := "STOP_FLAT_ROUTING"
	if math.Max(gainOracle, gainPP) >= minGainPct {
		verdict = "GO_PHASE_B"
	}
	nLayers, err := intField(rec, "n_layers")
	if err != nil {
		return Result{}, err
	}
	nStage, err := intField(rec, "n_stage")
	if err != nil {
		return Result{}, err
	}
	nCold, err := intField(rec, "n_cold")
	if err != nil {
		return Result{}, err
	}
	nSlots, err := intField(rec, "n_slots")
	if err != nil {
		return Result{}, err
	}
	boot, ok := rec["boot"]
	if !ok {
		boot = map[string]any{}
	}
	return Result{
		Event:             "t4x2_forensics_analysis",
		HotPolicy:         rec["hot_policy"],
		NLayers:           nLayers,
		NExpertMax:        nExpertMax64,
		NHot:              nHot64,
		NStage:            nStage,
		NCold:             nCold,
		NSlots:            nSlots,
		Cap20NHot:         cap20NHot,
		MinGainPct:        minGainPct,
		Boot:              boot,
		Tg:                summary["tg"],
		Pp:                summary["pp"],
		Overlap:           Overlap{TgSelectionsSeenInPPPct: seenPct(seenNum, seenDen), PPRankedTopNHotTgCoveragePct: ppRankedCov, PPRankedTopNCap20TgCoveragePct: ppRankedCap},
		GainsPctPoints:    GainsPctPoints{OracleMinusPrefixTg: gainOracle, PPRankedMinusPrefixTg: gainPP},
		DecodeMissAnatomy: tgMiss,
		Layers:            layersOut,
		Verdict:           verdict,
	}, nil
}

func seenPct(num, den int64) float64 {
	if den > 0 {
		return 100.0 * float64(num) / float64(den)
	}
	return 0.0
}

// MarshalResultJSON renders result like Python json.dumps(indent=1,
// sort_keys=True): keys sorted (via a generic map), one-space indent.
func MarshalResultJSON(r Result) ([]byte, error) {
	b, err := json.Marshal(r)
	if err != nil {
		return nil, err
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", " ")
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}

// PythonFloat formats f like Python str(float) (repr shortest, trailing .0).
func PythonFloat(f float64) string {
	if math.IsNaN(f) {
		return "nan"
	}
	if math.IsInf(f, 1) {
		return "inf"
	}
	if math.IsInf(f, -1) {
		return "-inf"
	}
	s := strconv.FormatFloat(f, 'g', -1, 64)
	if !strings.ContainsAny(s, ".eE") {
		s += ".0"
	}
	return s
}

func formatHotPolicy(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case string:
		return x
	case bool:
		if x {
			return "True"
		}
		return "False"
	case json.Number:
		return x.String()
	default:
		return fmt.Sprintf("%v", v)
	}
}

// FormatResult renders the human-readable summary exactly like the Python
// main() non-JSON output.
func FormatResult(r Result) string {
	var b strings.Builder
	fmt.Fprintf(&b, "layers=%d n_expert_max=%d n_hot=%d n_stage=%d n_cold=%d n_slots=%d hot_policy=%s\n",
		r.NLayers, r.NExpertMax, r.NHot, r.NStage, r.NCold, r.NSlots, formatHotPolicy(r.HotPolicy))
	for _, ph := range []struct {
		name string
		s    PhaseSummary
	}{{"tg", r.Tg}, {"pp", r.Pp}} {
		s := ph.s
		fmt.Fprintf(&b, "%s: selections=%d entropy_norm=%.4f gini=%.4f unique=%d prefix_cov=%.2f%% oracle_topn=%.2f%%\n",
			ph.name, s.TotalSelections, s.EntropyNorm, s.Gini, s.UniqueExperts, s.PrefixCoveragePct, s.OracleTopNHotCoveragePct)
	}
	ov := r.Overlap
	fmt.Fprintf(&b, "overlap seen_in_pp=%.2f%% pp_ranked_topnhot_tg_cov=%.2f%%\n", ov.TgSelectionsSeenInPPPct, ov.PPRankedTopNHotTgCoveragePct)
	fmt.Fprintf(&b, "gains(pp): oracle-prefix=%.2fpp pp_ranked-prefix=%.2fpp (threshold %spp)\n",
		r.GainsPctPoints.OracleMinusPrefixTg, r.GainsPctPoints.PPRankedMinusPrefixTg, PythonFloat(r.MinGainPct))
	an := r.DecodeMissAnatomy
	fmt.Fprintf(&b, "decode misses: hot=%d stage=%d misses=%d misses/tok=%.4f misses/layer=%.1f miss_bytes_dev0=%d dual2x=%d cpu_memcpy=%.3fms pump_total=%.3fms pump_other=%.3fms pcie_nominal_dev0=%.3fms dual=%.3fms\n",
		an.HotHits, an.StageHits, an.Misses, an.ColdMissesPerToken, an.MissesPerLayer, an.MissBytesDev0, an.MissBytesDualGPU2x, an.CpuMemcpyMs, an.PumpTotalMs, an.PumpOtherMs, an.PcieNominalMsDev0, an.PcieNominalMsDualGPUTotal)
	fmt.Fprintf(&b, "VERDICT %s\n", r.Verdict)
	return b.String()
}
