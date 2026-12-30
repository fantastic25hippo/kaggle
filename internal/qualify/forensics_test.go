package qualify_test

import (
	"encoding/json"
	"math"
	"strconv"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func fxLayer(il int, tgHist, ppHist map[int]int64, tgCalls int64, tgExtra map[string]int64) map[string]any {
	counters := func() map[string]any {
		return map[string]any{
			"calls": tgCalls, "zero_miss_calls": 0, "hot_hits": 0, "stage_hits": 0,
			"misses": 0, "miss_bytes_dev0": 0, "cpu_memcpy_ns": 0,
			"pump_total_ns": 0, "pump_other_ns": 0,
		}
	}
	tg := counters()
	for k, v := range tgExtra {
		tg[k] = v
	}
	hist := func(h map[int]int64) map[string]any {
		out := map[string]any{}
		for k, v := range h {
			out[strconv.Itoa(k)] = v
		}
		return out
	}
	return map[string]any{
		"il": int64(il), "n_expert": 8, "tg": tg, "pp": counters(),
		"tg_hist": hist(tgHist), "pp_hist": hist(ppHist),
	}
}

func fxRecord(layers []any, nHot int) map[string]any {
	return map[string]any{
		"event": "t4x2_forensics", "n_layers": len(layers), "n_expert_max": 8,
		"n_hot": nHot, "n_stage": 16, "n_cold": 8 - nHot, "n_slots": 128,
		"hot_policy": "prefix_0_n_hot",
		"boot":       map[string]any{"load_ms": 1234, "read_bytes": 34051706464},
		"layers":     layers, "totals": map[string]any{"tg": map[string]any{}, "pp": map[string]any{}},
	}
}

func fxText(t *testing.T, rec map[string]any) string {
	t.Helper()
	b, err := json.Marshal(rec)
	if err != nil {
		t.Fatal(err)
	}
	return string(b) + "\n"
}

func fxAnalyze(t *testing.T, text string, cap20 *int, minGain float64) qualify.Result {
	t.Helper()
	rec, err := qualify.LoadRecord(strings.NewReader(text))
	if err != nil {
		t.Fatal(err)
	}
	res, err := qualify.Analyze(rec, cap20, minGain)
	if err != nil {
		t.Fatal(err)
	}
	return res
}

func fxApprox(t *testing.T, name string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-9 {
		t.Fatalf("%s: got %.17g want %.17g (tol 1e-9)", name, got, want)
	}
}

func fxPtr(v float64) *float64 { return &v }

func skewedText(t *testing.T) string {
	t.Helper()
	l0 := fxLayer(0, map[int]int64{5: 900, 6: 100}, map[int]int64{0: 10, 1: 10, 5: 10, 6: 10}, 200,
		map[string]int64{"hot_hits": 150, "stage_hits": 30, "misses": 20, "miss_bytes_dev0": 1234567, "cpu_memcpy_ns": 2500000, "pump_total_ns": 3000000, "pump_other_ns": 500000})
	l1 := fxLayer(1, map[int]int64{5: 900, 6: 100}, map[int]int64{0: 10, 1: 10, 5: 10, 6: 10}, 100,
		map[string]int64{"hot_hits": 50, "stage_hits": 10, "misses": 5, "miss_bytes_dev0": 765432, "cpu_memcpy_ns": 500000, "pump_total_ns": 1000000, "pump_other_ns": 250000})
	return fxText(t, fxRecord([]any{l0, l1}, 2))
}

func flatText(t *testing.T) string {
	t.Helper()
	uni := map[int]int64{}
	for e := 0; e < 8; e++ {
		uni[e] = 100
	}
	return fxText(t, fxRecord([]any{
		fxLayer(0, uni, uni, 100, nil), fxLayer(1, uni, uni, 100, nil),
	}, 2))
}

// Golden values below were frozen from analyze_forensics.py output.
func TestForensicsSkewedGolden(t *testing.T) {
	res := fxAnalyze(t, skewedText(t), nil, 10.0)
	if res.Verdict != "GO_PHASE_B" {
		t.Fatalf("verdict=%q", res.Verdict)
	}
	if res.Cap20NHot != nil {
		t.Fatalf("cap20=%v want nil", res.Cap20NHot)
	}
	if res.Overlap.PPRankedTopNCap20TgCoveragePct != nil {
		t.Fatalf("overlap cap20=%v want nil", res.Overlap.PPRankedTopNCap20TgCoveragePct)
	}
	fxApprox(t, "tg.entropy", res.Tg.EntropyNorm, 0.15633186452976042)
	fxApprox(t, "tg.gini", res.Tg.Gini, 0.8500000000000001)
	fxApprox(t, "tg.prefix", res.Tg.PrefixCoveragePct, 0)
	fxApprox(t, "tg.oracle", res.Tg.OracleTopNHotCoveragePct, 100)
	if res.Tg.TotalSelections != 2000 || res.Tg.UniqueExperts != 4 {
		t.Fatalf("tg total/unique=%d/%d", res.Tg.TotalSelections, res.Tg.UniqueExperts)
	}
	fxApprox(t, "pp.entropy", res.Pp.EntropyNorm, 0.6666666666666666)
	fxApprox(t, "pp.gini", res.Pp.Gini, 0.5)
	fxApprox(t, "pp.prefix", res.Pp.PrefixCoveragePct, 50)
	fxApprox(t, "pp.oracle", res.Pp.OracleTopNHotCoveragePct, 50)
	if res.Pp.TotalSelections != 80 || res.Pp.UniqueExperts != 8 {
		t.Fatalf("pp total/unique=%d/%d", res.Pp.TotalSelections, res.Pp.UniqueExperts)
	}
	fxApprox(t, "overlap.seen", res.Overlap.TgSelectionsSeenInPPPct, 100)
	fxApprox(t, "overlap.pp_ranked", res.Overlap.PPRankedTopNHotTgCoveragePct, 0)
	fxApprox(t, "gain.oracle", res.GainsPctPoints.OracleMinusPrefixTg, 100)
	fxApprox(t, "gain.pp", res.GainsPctPoints.PPRankedMinusPrefixTg, 0)
	an := res.DecodeMissAnatomy
	if an.HotHits != 200 || an.StageHits != 40 || an.Misses != 25 || an.MissBytesDev0 != 1999999 || an.MissBytesDualGPU2x != 3999998 {
		t.Fatalf("anatomy counters=%+v", an)
	}
	fxApprox(t, "an.tokens_est", an.TokensEstMeanTgCallsPerLayer, 150)
	fxApprox(t, "an.cold_per_token", an.ColdMissesPerToken, 0.16666666666666666)
	fxApprox(t, "an.misses_per_layer", an.MissesPerLayer, 12.5)
	fxApprox(t, "an.cpu_ms", an.CpuMemcpyMs, 3.0)
	fxApprox(t, "an.pump_total_ms", an.PumpTotalMs, 4.0)
	fxApprox(t, "an.pump_other_ms", an.PumpOtherMs, 0.75)
	fxApprox(t, "an.pcie_dev0", an.PcieNominalMsDev0, 0.16207447325769855)
	fxApprox(t, "an.pcie_dual", an.PcieNominalMsDualGPUTotal, 0.3241489465153971)
	l0 := res.Layers[0]
	if l0.Tg.TotalSelections != 1000 || l0.Tg.UniqueExperts != 2 || l0.Pp.UniqueExperts != 4 {
		t.Fatalf("layer0=%+v", l0)
	}
	fxApprox(t, "layer0.tg.oracle", l0.Tg.OracleTopNHotCoveragePct, 100)
}

func TestForensicsCap20Golden(t *testing.T) {
	text := skewedText(t)
	c1 := 1
	res := fxAnalyze(t, text, &c1, 10.0)
	if res.Tg.OracleTopNCap20CoveragePct == nil {
		t.Fatal("tg cap20 nil")
	}
	fxApprox(t, "cap1 tg", *res.Tg.OracleTopNCap20CoveragePct, 90)
	fxApprox(t, "cap1 pp", *res.Pp.OracleTopNCap20CoveragePct, 25)
	fxApprox(t, "cap1 overlap", *res.Overlap.PPRankedTopNCap20TgCoveragePct, 0)
	fxApprox(t, "cap1 layer0 tg", *res.Layers[0].Tg.OracleTopNCap20CoveragePct, 90)
	c3 := 3
	res3 := fxAnalyze(t, text, &c3, 10.0)
	fxApprox(t, "cap3 tg", *res3.Tg.OracleTopNCap20CoveragePct, 100)
	fxApprox(t, "cap3 pp", *res3.Pp.OracleTopNCap20CoveragePct, 75)
	fxApprox(t, "cap3 overlap", *res3.Overlap.PPRankedTopNCap20TgCoveragePct, 90)
}

func TestForensicsFlatGoldenAndBoundary(t *testing.T) {
	res := fxAnalyze(t, flatText(t), nil, 10.0)
	if res.Verdict != "STOP_FLAT_ROUTING" {
		t.Fatalf("verdict=%q", res.Verdict)
	}
	fxApprox(t, "entropy", res.Tg.EntropyNorm, 1.0)
	fxApprox(t, "gini", res.Tg.Gini, 0)
	fxApprox(t, "prefix", res.Tg.PrefixCoveragePct, 25)
	fxApprox(t, "oracle", res.Tg.OracleTopNHotCoveragePct, 25)
	// Boundary: gain (0) >= min_gain (0) -> GO, as in Python.
	res0 := fxAnalyze(t, flatText(t), nil, 0)
	if res0.Verdict != "GO_PHASE_B" {
		t.Fatalf("boundary verdict=%q", res0.Verdict)
	}
	// Skewed gain 100 < threshold 101 -> STOP.
	resStop := fxAnalyze(t, skewedText(t), nil, 101)
	if resStop.Verdict != "STOP_FLAT_ROUTING" {
		t.Fatalf("threshold verdict=%q", resStop.Verdict)
	}
	_ = fxPtr
}

func TestForensicsPPDisjointAndTieBreakGolden(t *testing.T) {
	dis := fxText(t, fxRecord([]any{
		fxLayer(0, map[int]int64{5: 80, 6: 20}, map[int]int64{0: 50, 1: 50}, 100, nil),
		fxLayer(1, map[int]int64{5: 80, 6: 20}, map[int]int64{0: 50, 1: 50}, 100, nil),
	}, 2))
	res := fxAnalyze(t, dis, nil, 10.0)
	fxApprox(t, "disjoint seen", res.Overlap.TgSelectionsSeenInPPPct, 0)
	fxApprox(t, "disjoint pp_ranked", res.Overlap.PPRankedTopNHotTgCoveragePct, 0)
	fxApprox(t, "disjoint entropy", res.Tg.EntropyNorm, 0.24064269829578744)
	fxApprox(t, "disjoint gini", res.Tg.Gini, 0.825)

	tie := fxText(t, fxRecord([]any{
		fxLayer(0, map[int]int64{1: 50, 3: 50, 7: 50, 0: 10}, map[int]int64{3: 100, 1: 100, 7: 100, 0: 100}, 100, nil),
	}, 2))
	tres := fxAnalyze(t, tie, nil, 10.0)
	fxApprox(t, "tie tg entropy", tres.Tg.EntropyNorm, 0.6077308036810326)
	fxApprox(t, "tie tg gini", tres.Tg.Gini, 0.59375)
	fxApprox(t, "tie prefix", tres.Tg.PrefixCoveragePct, 37.5)
	fxApprox(t, "tie oracle", tres.Tg.OracleTopNHotCoveragePct, 62.5)
	// pp tie (0,1,3,7 all 100): ranked top-2 by (-count,id) = {0,1} -> 37.5%.
	fxApprox(t, "tie pp_ranked", tres.Overlap.PPRankedTopNHotTgCoveragePct, 37.5)
	c1 := 1
	tres1 := fxAnalyze(t, tie, &c1, 10.0)
	fxApprox(t, "tie cap1 tg", *tres1.Tg.OracleTopNCap20CoveragePct, 31.25)
	fxApprox(t, "tie cap1 pp_ranked", *tres1.Overlap.PPRankedTopNCap20TgCoveragePct, 6.25)
}

func TestForensicsMalformedFailClosed(t *testing.T) {
	valid := skewedText(t)
	missing := fxRecord([]any{fxLayer(0, map[int]int64{0: 5}, map[int]int64{0: 5}, 100, nil)}, 2)
	delete(missing, "n_hot")
	noLayers := fxRecord([]any{fxLayer(0, map[int]int64{0: 5}, map[int]int64{0: 5}, 100, nil)}, 2)
	noLayers["layers"] = []any{}
	badLayerRec := fxRecord([]any{fxLayer(0, map[int]int64{0: 5}, map[int]int64{0: 5}, 100, nil)}, 2)
	delete(badLayerRec["layers"].([]any)[0].(map[string]any), "tg_hist")

	cases := []struct{ name, text, want string }{
		{"empty", "", "zero forensics records (no JSON lines found)"},
		{"nojson", "garbage only\n", "zero forensics records (no JSON lines found)"},
		{"badjson", "{not json\n", "malformed final forensics record"},
		{"broken_tail", valid + "{broken\n", "malformed final forensics record"},
		{"wrong_event_final", valid + "{\"event\":\"other\"}\n", "final JSON line is not a t4x2_forensics record"},
		{"missing_key", fxText(t, missing), "forensics record missing required key: n_hot"},
		{"no_layers", fxText(t, noLayers), "forensics record has no layers"},
		{"layer_missing", fxText(t, badLayerRec), "layer missing required key: tg_hist"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := qualify.LoadRecord(strings.NewReader(tc.text))
			if err == nil || err.Error() != tc.want {
				t.Fatalf("err=%v want %q", err, tc.want)
			}
		})
	}
}

func TestForensicsPrefixedAndFinalRecordWins(t *testing.T) {
	prefixed := "noise without braces\nT4X2_FORENSICS " + skewedText(t)
	res := fxAnalyze(t, prefixed, nil, 10.0)
	if res.Verdict != "GO_PHASE_B" {
		t.Fatalf("prefixed verdict=%q", res.Verdict)
	}
	// Last valid record wins (flat after skewed -> STOP).
	res2 := fxAnalyze(t, skewedText(t)+flatText(t), nil, 10.0)
	if res2.Verdict != "STOP_FLAT_ROUTING" || res2.Tg.TotalSelections != 1600 {
		t.Fatalf("final-wins verdict=%q total=%d", res2.Verdict, res2.Tg.TotalSelections)
	}
}

func TestForensicsDenseSkipsBadEntries(t *testing.T) {
	hist := map[string]any{"x": 5, "3": 10, "9": 5, "1": -2, "2": 7.9}
	got := qualify.Dense(hist, 4)
	want := []int64{0, 0, 7, 10}
	for i := range want {
		if got[i] != want[i] {
			t.Fatalf("dense=%v want %v", got, want)
		}
	}
	if qualify.TopKCoverage(want, 0) != 0 || qualify.TopKCoverage(want, -1) != 0 {
		t.Fatal("topk k<=0 must be 0")
	}
	fxApprox(t, "topk2", qualify.TopKCoverage(want, 2), 100)
	fxApprox(t, "ranked", qualify.RankedCoverage([]int64{10, 0, 0, 90}, want, 1), 90)
}
