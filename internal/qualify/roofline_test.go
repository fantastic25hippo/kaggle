package qualify_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func f64p(f float64) *float64 { return &f }

func loadTestHW(t *testing.T) config.Hardware {
	t.Helper()
	hw, err := qualify.LoadHardware(filepath.Join(qualifyRepoRoot(t), "configs", "hardware", "t4x2.json"))
	if err != nil {
		t.Fatalf("LoadHardware: %v", err)
	}
	return hw
}

func TestRooflineMath(t *testing.T) {
	hw := loadTestHW(t)
	ro := qualify.ComputeRooflineMetrics(hw, "tg", f64p(50.0), f64p(2.6262), f64p(5.893e9), 12340000, 0.8, f64p(2.0))
	roofs := ro["roofs"].(map[string]any)
	if roofs["dual_gddr6_gb_s"] != hw.PureReadBWGBSDual || roofs["dual_fp16_tflops"] != hw.FP16C32FTFLOPSDual || roofs["pcie_gen3_gb_s"] != 12.34 {
		t.Fatalf("roofs=%v want gddr6=%v fp16=%v", roofs, hw.PureReadBWGBSDual, hw.FP16C32FTFLOPSDual)
	}
	bw := 2.6262 * 50.0
	approxEq(t, "achieved_bw_gb_s", ro["achieved_bw_gb_s"], bw)
	approxEq(t, "gddr6 util", ro["gddr6_dual_utilization_pct"], 100.0*bw/hw.PureReadBWGBSDual)
	tf := 5.893e9 * 50.0 / 1e12
	approxEq(t, "achieved_tflops", ro["achieved_tflops"], tf)
	approxEq(t, "fp16 util", ro["fp16_dual_utilization_pct"], 100.0*tf/hw.FP16C32FTFLOPSDual)
	approxEq(t, "h2d nominal ms", ro["h2d_nominal_ms_at_roof"], 1.0)
	approxEq(t, "h2d hidden ms", ro["h2d_hidden_estimate_ms"], 0.2)
	approxEq(t, "exposed fraction", ro["h2d_exposed_fraction_of_nominal_pct"], 80.0)
	approxEq(t, "pcie effective", ro["pcie_effective_gb_s"], 12340000/2.0/1e9)
	approxEq(t, "pcie util", ro["pcie_gen3_utilization_pct"], 100.0*(12340000/2.0/1e9)/12.34)
	if ro["pcie_utilization_method"] != "wall_elapsed" {
		t.Fatalf("method=%v", ro["pcie_utilization_method"])
	}

	roExposed := qualify.ComputeRooflineMetrics(hw, "pp", nil, f64p(2.6262), f64p(5.893e9), 12340000, 1.0, nil)
	if roExposed["achieved_bw_gb_s"] != nil {
		t.Fatalf("achieved_bw must be nil without tok_s: %v", roExposed["achieved_bw_gb_s"])
	}
	approxEq(t, "exposed pcie eff", roExposed["pcie_effective_gb_s"], 12.34)
	approxEq(t, "exposed pcie util", roExposed["pcie_gen3_utilization_pct"], 100.0)
	if roExposed["pcie_utilization_method"] != "exposed_window" {
		t.Fatalf("method=%v", roExposed["pcie_utilization_method"])
	}
}

func TestModelPhysicsLookupQwenAndNemochonk(t *testing.T) {
	root := qualifyRepoRoot(t)
	modelsDir := filepath.Join(root, "configs", "models")
	oracleDir := filepath.Join(root, "t4x2-kaggle-engine", "oracles")
	readOracle := func(name string) map[string]any {
		raw, err := os.ReadFile(filepath.Join(oracleDir, name))
		if err != nil {
			t.Fatal(err)
		}
		var m map[string]any
		if err := json.Unmarshal(raw, &m); err != nil {
			t.Fatal(err)
		}
		return m
	}
	physQ := qualify.LoadModelPhysics(0, 0, "qwen36", readOracle("qwen36_oracle_summary.json"), modelsDir)
	approxEq(t, "qwen active", physQ["active_bytes_gb_per_token"], 2.6262)
	approxEq(t, "qwen flops", physQ["flops_per_token"], 5.893e9)
	if src, _ := physQ["source"].(string); !strings.HasPrefix(src, "configs.models.") {
		t.Fatalf("qwen source=%v", physQ["source"])
	}
	physN := qualify.LoadModelPhysics(0, 0, "nemochonk", readOracle("nemochonk_iq2s_oracle_summary.json"), modelsDir)
	// Hardcoded 3.0964 GB/tok fallback deleted: no configs/models
	// nemochonk entry yet => None (fail-closed), golden from python test.
	if physN["active_bytes_gb_per_token"] != nil || physN["flops_per_token"] != nil {
		t.Fatalf("nemochonk physics must be nil: %v", physN)
	}
}

func TestStepProfilesJSONLPPTG(t *testing.T) {
	hw := loadTestHW(t)
	physics := map[string]any{
		"active_bytes_gb_per_token": 2.6262, "flops_per_token": 5.893e9, "source": "test",
	}
	moeLines := []map[string]any{
		{"phase": "pp", "global_hit_count": 3, "global_hit_bytes": 3000,
			"h2d_miss_bytes": 1000, "per_gpu_hit_pct": []any{75.0, 75.0}, "exposed_h2d_ms": 0.01},
		{"phase": "tg", "global_hit_count": 9, "global_hit_bytes": 9000,
			"h2d_miss_bytes": 1000, "per_gpu_hit_pct": []any{90.0, 90.0}, "exposed_h2d_ms": 0.02},
	}
	recs := qualify.BuildStepProfiles(hw, moeLines,
		map[string]*float64{"pp": f64p(200), "tg": f64p(50)},
		map[string]*float64{"pp": f64p(0.01), "tg": f64p(1.0)}, physics, "test")
	if len(recs) != 2 || recs[0]["phase"] != "pp" || recs[1]["phase"] != "tg" {
		t.Fatalf("recs=%v", recs)
	}
	for _, rec := range recs {
		if rec["event"] != "step_profile" || rec["schema"] != "t4x2_step_profile_v1" ||
			rec["moe_telemetry_present"] != true ||
			rec["global_hit_pct_count_method"] != "estimated_from_avg_hit_bytes" ||
			rec["roofline"] == nil {
			t.Fatalf("rec=%v", rec)
		}
	}
	approxEq(t, "pp pct bytes", recs[0]["global_hit_pct_bytes"], 75.0)
	approxEq(t, "tg pct bytes", recs[1]["global_hit_pct_bytes"], 90.0)
	approxEq(t, "pp bw", recs[0]["roofline"].(map[string]any)["achieved_bw_gb_s"], 2.6262*200.0)
	approxEq(t, "tg bw", recs[1]["roofline"].(map[string]any)["achieved_bw_gb_s"], 2.6262*50.0)
	path, err := qualify.WriteStepProfiles(t.TempDir(), recs)
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := os.ReadFile(path)
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) != 2 {
		t.Fatalf("jsonl lines=%d", len(lines))
	}
	var first map[string]any
	_ = json.Unmarshal([]byte(lines[0]), &first)
	if first["phase"] != "pp" {
		t.Fatalf("first=%v", first)
	}
	// Unphased destructor snapshot maps to both pp and tg.
	unphased := qualify.BuildStepProfiles(hw,
		[]map[string]any{{"global_hit_count": 1, "global_hit_bytes": 100, "h2d_miss_bytes": 0}},
		map[string]*float64{"pp": f64p(10), "tg": f64p(5)}, nil, physics, "log")
	if len(unphased) != 2 || unphased[0]["phase"] != "pp" || unphased[1]["phase"] != "tg" {
		t.Fatalf("unphased=%v", unphased)
	}
}

func dumpRec(layer int, residency string, rel, mad float64) map[string]any {
	return map[string]any{
		"layer": layer, "residency": residency, "nan_count": 0, "inf_count": 0,
		"relative_l2": rel, "max_abs_diff": mad,
	}
}

func failuresContain(rec map[string]any, needle string) bool {
	for _, f := range rec["failures"].([]string) {
		if strings.Contains(f, needle) {
			return true
		}
	}
	return false
}

func TestDumpResidentAndSpilledBounds(t *testing.T) {
	okRes := qualify.EvaluateDumpRecord(dumpRec(0, "resident", 0.001, 0.0005), "resident", nil)
	if okRes["pass"] != true || okRes["max_abs_limit"] != 1e-3 {
		t.Fatalf("resident ok=%v", okRes)
	}
	badRes := qualify.EvaluateDumpRecord(dumpRec(0, "resident", 0.001, 0.002), "resident", nil)
	if badRes["pass"] != false || !failuresContain(badRes, "max_abs") {
		t.Fatalf("resident bad=%v", badRes)
	}
	okSp := qualify.EvaluateDumpRecord(dumpRec(1, "spilled", 0.004, 0.04), "spilled", nil)
	if okSp["pass"] != true || okSp["max_abs_limit"] != 5e-2 {
		t.Fatalf("spilled ok=%v", okSp)
	}
	badSp := qualify.EvaluateDumpRecord(dumpRec(1, "spilled", 0.004, 0.06), "spilled", nil)
	if badSp["pass"] != false {
		t.Fatalf("spilled bad=%v", badSp)
	}
	sameAsResident := qualify.EvaluateDumpRecord(dumpRec(1, "resident", 0.004, 0.04), "resident", nil)
	if sameAsResident["pass"] != false {
		t.Fatal("resident bound must be stricter than spilled")
	}
	relBad := qualify.EvaluateDumpRecord(dumpRec(2, "spilled", 0.02, 0.001), "spilled", nil)
	if relBad["pass"] != false || !failuresContain(relBad, "relative_L2") {
		t.Fatalf("rel bad=%v", relBad)
	}
}

func TestDumpNonfiniteAndErrorFlagsFail(t *testing.T) {
	nan := qualify.EvaluateDumpRecord(map[string]any{
		"layer": 0, "residency": "spilled", "nan_count": 1, "inf_count": 0,
		"relative_l2": 0.0, "max_abs_diff": 0.0}, "spilled", nil)
	if nan["pass"] != false || nan["nan_inf_ok"] != false {
		t.Fatalf("nan=%v", nan)
	}
	inf := qualify.EvaluateDumpRecord(map[string]any{
		"layer": 0, "residency": "spilled", "nan_count": 0, "inf_count": 2,
		"relative_l2": 0.0, "max_abs_diff": 0.0}, "spilled", nil)
	if inf["pass"] != false || inf["nan_inf_ok"] != false {
		t.Fatalf("inf=%v", inf)
	}
	errRec := qualify.EvaluateDumpRecord(map[string]any{
		"layer": 3, "residency": "spilled", "ok": true, "error": "bad tap",
		"relative_l2": 0.0, "max_abs_diff": 0.0}, "spilled", nil)
	if errRec["pass"] != false || !failuresContain(errRec, "error=") {
		t.Fatalf("err=%v", errRec)
	}
}

func TestDumpRefParityDiffAndLengthMismatch(t *testing.T) {
	actual := map[string]any{"layer": 0, "values": []any{10.0, 20.0}}
	refOK := map[string]any{"layer": 0, "values": []any{10.0, 20.04}}
	spilled := qualify.EvaluateDumpRecord(actual, "spilled", refOK)
	if spilled["pass"] != true {
		t.Fatalf("spilled ref=%v", spilled["failures"])
	}
	approxEq(t, "spilled max_abs", spilled["max_abs"], 0.04)
	resident := qualify.EvaluateDumpRecord(actual, "resident", refOK)
	if resident["pass"] != false {
		t.Fatal("resident ref diff 0.04 must fail 1e-3 bound")
	}
	refLen := map[string]any{"layer": 0, "values": []any{10.0, 20.0, 30.0}}
	badLen := qualify.EvaluateDumpRecord(actual, "spilled", refLen)
	if badLen["pass"] != false || !failuresContain(badLen, "length mismatch") {
		t.Fatalf("bad len=%v", badLen)
	}
	embedded := qualify.EvaluateDumpRecord(map[string]any{
		"layer": 2, "residency": "spilled", "values": []any{1.0, 2.0}, "reference": []any{1.0, 2.001},
	}, "spilled", nil)
	if embedded["pass"] != true {
		t.Fatalf("embedded=%v", embedded["failures"])
	}
}

func writeDumpFile(t *testing.T, path string, obj map[string]any) {
	t.Helper()
	raw, _ := json.Marshal(obj)
	if err := os.WriteFile(path, append(raw, '\n'), 0o644); err != nil {
		t.Fatal(err)
	}
}

func TestCollectLayerDumpsFilesAndRefParity(t *testing.T) {
	td := t.TempDir()
	candDir := filepath.Join(td, "cand")
	okDir := filepath.Join(td, "ref_ok")
	badDir := filepath.Join(td, "ref_bad")
	for _, d := range []string{candDir, okDir, badDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	writeDumpFile(t, filepath.Join(candDir, "layer_0.jsonl"), map[string]any{
		"layer": 0, "residency": "spilled", "ok": true, "nan_count": 0, "inf_count": 0,
		"relative_l2": 0.002, "max_abs_diff": 0.03})
	writeDumpFile(t, filepath.Join(okDir, "layer_0.jsonl"), map[string]any{"layer": 0, "residency": "spilled"})
	writeDumpFile(t, filepath.Join(badDir, "layer_0.jsonl"), map[string]any{"layer": 7, "residency": "spilled"})

	resOK := qualify.CollectLayerDumps(candDir, okDir, "cap", td, nil)
	if resOK["pass"] != true || resOK["checked"] != 1 || resOK["nan_inf_zero"] != true {
		t.Fatalf("res_ok=%v failures=%v", resOK["pass"], resOK["failures"])
	}
	resBad := qualify.CollectLayerDumps(candDir, badDir, "cap", td, nil)
	if resBad["pass"] != false {
		t.Fatalf("res_bad must fail: %v", resBad)
	}
	found := false
	for _, f := range resBad["failures"].([]string) {
		if strings.Contains(f, "no matching reference dump") {
			found = true
		}
	}
	if !found {
		t.Fatalf("res_bad failures=%v", resBad["failures"])
	}

	obsDir := filepath.Join(td, "obs")
	if err := os.MkdirAll(obsDir, 0o755); err != nil {
		t.Fatal(err)
	}
	writeDumpFile(t, filepath.Join(obsDir, "layer_dump.jsonl"), map[string]any{
		"layer": 4, "residency": "resident", "ok": true, "nan_count": 0, "inf_count": 0,
		"relative_l2": 0.001, "max_abs_diff": 0.0002})
	resScan := qualify.CollectLayerDumps("", "", "full", obsDir, nil)
	if resScan["pass"] != true || resScan["checked"] != 1 {
		t.Fatalf("res_scan pass=%v checked=%v failures=%v", resScan["pass"], resScan["checked"], resScan["failures"])
	}

	resMissing := qualify.CollectLayerDumps(filepath.Join(td, "nope.jsonl"), "", "full", obsDir, nil)
	if resMissing["pass"] != false {
		t.Fatal("missing dump file must fail")
	}
	found = false
	for _, f := range resMissing["failures"].([]string) {
		if strings.Contains(f, "no layer dump found") {
			found = true
		}
	}
	if !found {
		t.Fatalf("res_missing failures=%v", resMissing["failures"])
	}
}
