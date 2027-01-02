package qualify

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

// Roofline, step-profile, and IMPOSSIBLE.md helpers. Hardware ceilings
// (dual GDDR6 bandwidth and dual FP16 TFLOPS) are loaded from
// config.Hardware rather than hardcoded.

const (
	RoofPCIeGen3GBs = 12.34

	DumpRelL2Limit          = 1e-2
	DumpMaxAbsLimitSpilled  = 5e-2
	DumpMaxAbsLimitResident = 1e-3
)

// HardwareRoofs extracts the dual GDDR6 bandwidth and dual FP16 compute
// ceilings from config.Hardware (preferring fp16_c32f_tflops_dual, falling
// back to fp16_c16f_tflops_dual when c32f is unset).
func HardwareRoofs(hw config.Hardware) RooflineRoofs {
	fp16 := hw.FP16C32FTFLOPSDual
	if fp16 <= 0 {
		fp16 = hw.FP16C16FTFLOPSDual
	}
	return RooflineRoofs{
		DualGDDR6GBs:   hw.PureReadBWGBSDual,
		DualFP16TFLOPs: fp16,
		PCIeGen3GBs:    RoofPCIeGen3GBs,
	}
}

// RooflineConstants returns the roofline_constants receipt block for hw.
func RooflineConstants(hw config.Hardware) map[string]any {
	roofs := HardwareRoofs(hw)
	return map[string]any{
		"dual_gddr6_gb_s":        roofs.DualGDDR6GBs,
		"dual_fp16_tflops":       roofs.DualFP16TFLOPs,
		"pcie_gen3_gb_s":         roofs.PCIeGen3GBs,
		"local_teardown_bar_mib": LocalBarMiB,
	}
}

// ComputeRooflineMetrics computes achieved bandwidth/compute and utilization
// against hardware ceilings loaded from config.Hardware. Nil pointers mean
// "not measured". tokS/active/flops must be finite to produce utilization.
func ComputeRooflineMetrics(hw config.Hardware, phase string, tokS, activeBytesGBPerToken, flopsPerToken *float64, h2dMissBytes int64, exposedPcieH2DMs float64, elapsedS *float64) map[string]any {
	roofs := HardwareRoofs(hw)
	out := map[string]any{
		"phase": phase,
		"roofs": map[string]any{
			"dual_gddr6_gb_s":  roofs.DualGDDR6GBs,
			"dual_fp16_tflops": roofs.DualFP16TFLOPs,
			"pcie_gen3_gb_s":   roofs.PCIeGen3GBs,
		},
		"tok_s":                     nullableFloatPtr(tokS),
		"active_bytes_gb_per_token": nullableFloatPtr(activeBytesGBPerToken),
		"flops_per_token":           nullableFloatPtr(flopsPerToken),
		"achieved_bw_gb_s":          nil, "gddr6_dual_utilization_pct": nil,
		"achieved_tflops": nil, "fp16_dual_utilization_pct": nil,
		"pcie_effective_gb_s": nil, "pcie_gen3_utilization_pct": nil,
		"pcie_utilization_method": nil,
		"h2d_nominal_ms_at_roof":  nil, "h2d_hidden_estimate_ms": nil,
		"h2d_exposed_fraction_of_nominal_pct": nil,
	}
	if tokS != nil && isFinite(*tokS) {
		ts := *tokS
		if activeBytesGBPerToken != nil && *activeBytesGBPerToken > 0 {
			bw := *activeBytesGBPerToken * ts
			out["achieved_bw_gb_s"] = bw
			if roofs.DualGDDR6GBs > 0 {
				out["gddr6_dual_utilization_pct"] = 100.0 * bw / roofs.DualGDDR6GBs
			}
		}
		if flopsPerToken != nil && *flopsPerToken > 0 {
			tf := *flopsPerToken * ts / 1e12
			out["achieved_tflops"] = tf
			if roofs.DualFP16TFLOPs > 0 {
				out["fp16_dual_utilization_pct"] = 100.0 * tf / roofs.DualFP16TFLOPs
			}
		}
	}
	miss := h2dMissBytes
	if miss < 0 {
		miss = 0
	}
	exposed := exposedPcieH2DMs
	if exposed < 0 {
		exposed = 0
	}
	nominalMs := float64(miss) / H2DBWBytesPerSec * 1000.0
	out["h2d_nominal_ms_at_roof"] = nominalMs
	out["h2d_hidden_estimate_ms"] = math.Max(0.0, nominalMs-exposed)
	if nominalMs > 0 {
		out["h2d_exposed_fraction_of_nominal_pct"] = 100.0 * exposed / nominalMs
	}
	if miss > 0 {
		if elapsedS != nil && *elapsedS > 0 {
			eff := float64(miss) / *elapsedS / 1e9
			out["pcie_effective_gb_s"] = eff
			out["pcie_gen3_utilization_pct"] = 100.0 * eff / RoofPCIeGen3GBs
			out["pcie_utilization_method"] = "wall_elapsed"
		} else if exposed > 0 {
			eff := float64(miss) / (exposed / 1000.0) / 1e9
			out["pcie_effective_gb_s"] = eff
			out["pcie_gen3_utilization_pct"] = 100.0 * eff / RoofPCIeGen3GBs
			out["pcie_utilization_method"] = "exposed_window"
		}
	}
	return out
}

func nullableFloatPtr(p *float64) any {
	if p == nil {
		return nil
	}
	return *p
}

func posNum(v any) *float64 {
	if f := Fnum(v); f != nil && *f > 0 {
		return f
	}
	return nil
}

// LoadModelPhysics mirrors load_model_physics: CLI override > oracle
// fields > configs/models/*.json name match. modelsDir "" skips the
// config lookup (fail-closed None, mirroring the deleted hardcoded
// model fallback). modelName is the --model CLI value.
func LoadModelPhysics(activeOverride, flopsOverride float64, modelName string, oracleData map[string]any, modelsDir string) map[string]any {
	active := activeOverride
	flops := flopsOverride
	source := "none"
	if active > 0 || flops > 0 {
		source = "cli"
	}
	if active <= 0 {
		if p := posNum(oracleData["active_bytes_gb_per_token"]); p != nil {
			active = *p
			source = "oracle.active_bytes_gb_per_token"
		}
	}
	if active <= 0 {
		if p := posNum(oracleData["active_bytes_per_tok"]); p != nil {
			active = *p / 1e9
			source = "oracle.active_bytes_per_tok"
		}
	}
	if flops <= 0 {
		if p := posNum(oracleData["active_gflops_per_tok"]); p != nil {
			flops = *p * 1e9
			source = "oracle.active_gflops_per_tok"
		}
	}
	if (active <= 0 || flops <= 0) && modelsDir != "" {
		norm := func(s string) string {
			var b strings.Builder
			for _, r := range strings.ToLower(s) {
				if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
					b.WriteRune(r)
				}
			}
			return b.String()
		}
		cfgs, _ := filepath.Glob(filepath.Join(modelsDir, "*.json"))
		sort.Strings(cfgs)
		arch := strVal(oracleData["architecture"])
		names := []string{strVal(oracleData["model"]), strVal(oracleData["model_filename"]),
			filepath.Base(strings.TrimSuffix(strVal(oracleData["model_filename"]), filepath.Ext(strVal(oracleData["model_filename"])))),
			arch, modelName}
		normNames := make([]string, len(names))
		for i, n := range names {
			normNames[i] = norm(n)
		}
		for _, cfg := range cfgs {
			raw, err := os.ReadFile(cfg)
			if err != nil {
				continue
			}
			var c map[string]any
			if json.Unmarshal(raw, &c) != nil || c == nil {
				continue
			}
			hay := norm(strVal(c["id"]) + " " + strVal(c["display_name"]) + " " + strVal(c["served_model_id"]))
			match := false
			for _, n := range normNames {
				if n != "" && (strings.Contains(hay, n) || strings.Contains(n, hay)) {
					match = true
					break
				}
			}
			if !match {
				continue
			}
			if active <= 0 {
				if p := posNum(c["active_bytes_per_tok"]); p != nil {
					active = *p / 1e9
					source = "configs.models." + filepath.Base(cfg)
				}
			}
			if flops <= 0 {
				if p := posNum(c["active_gflops_per_tok"]); p != nil {
					flops = *p * 1e9
					source = "configs.models." + filepath.Base(cfg)
				}
			}
			break
		}
	}
	var activeAny, flopsAny any
	if active > 0 {
		activeAny = active
	}
	if flops > 0 {
		flopsAny = flops
	}
	return map[string]any{
		"active_bytes_gb_per_token": activeAny,
		"flops_per_token":           flopsAny,
		"source":                    source,
	}
}

// BuildStepProfile builds one step_profile record against hw ceilings.
func BuildStepProfile(hw config.Hardware, phase string, moeLine map[string]any, tokS, elapsedS *float64, physics map[string]any, source string) map[string]any {
	if physics == nil {
		physics = map[string]any{}
	}
	if source == "" {
		source = "verify_e2e"
	}
	rec := map[string]any{
		"event": "step_profile", "schema": "t4x2_step_profile_v1",
		"phase": phase, "source": source,
		"tok_s":                 nullableFloatPtr(tokS),
		"moe_telemetry_present": moeLine != nil,
		"global_hit_pct_count":  nil, "global_hit_pct_count_method": "unavailable",
		"global_hit_pct_bytes": nil, "per_gpu_hit_pct": nil,
		"h2d_miss_bytes": nil, "exposed_pcie_h2d_ms": nil,
		"hidden_h2d_estimate_ms": nil,
	}
	var miss int64
	exposed := 0.0
	if moeLine != nil {
		norm := NormalizeMoeRecord(moeLine)
		for k, v := range norm {
			rec[k] = v
		}
		if f := Fnum(norm["h2d_miss_bytes"]); f != nil {
			miss = int64(*f)
		}
		if f := Fnum(norm["exposed_pcie_h2d_ms"]); f != nil {
			exposed = *f
		}
	}
	rec["roofline"] = ComputeRooflineMetrics(hw, phase, tokS,
		Fnum(physics["active_bytes_gb_per_token"]), Fnum(physics["flops_per_token"]),
		miss, exposed, elapsedS)
	rec["model_physics"] = physics
	return rec
}

// BuildStepProfiles builds step_profile records for pp/tg: last explicit
// pp/tg line wins per phase; a single unphased line maps to both phases.
func BuildStepProfiles(hw config.Hardware, moeLines []map[string]any, phaseTokS, phaseElapsedS map[string]*float64, physics map[string]any, source string) []map[string]any {
	if physics == nil {
		physics = map[string]any{}
	}
	if phaseElapsedS == nil {
		phaseElapsedS = map[string]*float64{}
	}
	explicit := map[string][]map[string]any{"pp": {}, "tg": {}}
	var unphased []map[string]any
	for _, obj := range moeLines {
		if obj == nil {
			continue
		}
		switch strings.ToLower(strVal(obj["phase"])) {
		case "pp", "prefill":
			explicit["pp"] = append(explicit["pp"], obj)
		case "tg", "decode":
			explicit["tg"] = append(explicit["tg"], obj)
		default:
			unphased = append(unphased, obj)
		}
	}
	var records []map[string]any
	for _, ph := range []string{"pp", "tg"} {
		var line map[string]any
		if len(explicit[ph]) > 0 {
			line = explicit[ph][len(explicit[ph])-1]
		} else if len(unphased) > 0 {
			line = unphased[len(unphased)-1]
		}
		if line == nil && phaseTokS[ph] == nil && len(explicit[ph]) == 0 {
			continue
		}
		records = append(records, BuildStepProfile(hw, ph, line, phaseTokS[ph], phaseElapsedS[ph], physics, source))
	}
	if records == nil {
		records = []map[string]any{}
	}
	return records
}

// WriteStepProfiles mirrors write_step_profiles (compact JSONL).
func WriteStepProfiles(obsDir string, records []map[string]any) (string, error) {
	if err := os.MkdirAll(obsDir, 0o755); err != nil {
		return "", err
	}
	path := filepath.Join(obsDir, "step_profiles.jsonl")
	var b strings.Builder
	for _, rec := range records {
		raw, err := json.Marshal(rec)
		if err != nil {
			return "", err
		}
		b.Write(raw)
		b.WriteByte('\n')
	}
	if err := os.WriteFile(path, []byte(b.String()), 0o644); err != nil {
		return "", err
	}
	return path, nil
}

// ImpossibleDiagnoses mirrors IMPOSSIBLE_DIAGNOSES.
var ImpossibleDiagnoses = []string{"underspecified", "missing-check", "model-ceiling"}

// stringListOK converts []string or []any of strings (EvaluateReceiptOK
// writes []string; JSON fragments carry []any).
func stringListOK(v any) []string {
	if ss, ok := v.([]string); ok {
		return ss
	}
	var out []string
	for _, e := range asList(v) {
		out = append(out, fmt.Sprintf("%v", e))
	}
	return out
}

// FormatImpossibleEntry formats an IMPOSSIBLE.md entry for a failing receipt.
func FormatImpossibleEntry(receipt map[string]any, diagnosis, goal, nextTry string) (string, error) {
	if diagnosis == "" {
		diagnosis = "model-ceiling"
	}
	valid := false
	for _, d := range ImpossibleDiagnoses {
		if d == diagnosis {
			valid = true
		}
	}
	if !valid {
		return "", fmt.Errorf("diagnosis must be one of %v, got %q", ImpossibleDiagnoses, diagnosis)
	}
	failing := stringListOK(receipt["failure_reasons"])
	if len(failing) == 0 {
		if cr := asMap(receipt["clause_results"]); cr != nil {
			for k, v := range cr {
				if b, ok := v.(bool); ok && !b {
					failing = append(failing, k)
				}
			}
		}
	}
	if len(failing) == 0 {
		failing = []string{"unknown failing check"}
	}
	model := strVal(receipt["model"])
	if model == "" {
		model = strVal(receipt["oracle_model"])
	}
	if model == "" {
		model = "unknown-model"
	}
	phase := strVal(receipt["phase_profile"])
	if phase == "" {
		phase = "unknown"
	}
	receiptPath := strVal(receipt["receipt_path"])
	if receiptPath == "" {
		receiptPath = strVal(receipt["_receipt_path"])
	}
	if receiptPath == "" {
		receiptPath = "<receipt path unknown>"
	}
	residualTxt := "unmeasured; rerun requires nsys <= 5% residual"
	if f := Fnum(receipt["nsys_residual_pct"]); f != nil {
		residualTxt = fmt.Sprintf("%v%% (<= 5%% required)", fnumDisplay(*f))
	}
	goalTxt := goal
	if goalTxt == "" {
		goalTxt = fmt.Sprintf("9-clause qualification PASS (%s)", phase)
	}
	nextTxt := nextTry
	if nextTxt == "" {
		nextTxt = "rerun only on check/code/model change (see Exact Failing Check)"
	}
	return fmt.Sprintf("## IMPOSSIBLE — %s\n"+
		"- Status: FAIL (receipt ok=False, phase_profile=%s)\n"+
		"- Diagnosis: %s\n"+
		"- Model/Harness: %s / kgrun qualify\n"+
		"- Goal: %s\n"+
		"- Exact Failing Check + Receipt Path: %s | receipt: %s\n"+
		"- nsys <= 5%% residual: %s\n"+
		"- Next Time Try: %s\n",
		model, phase, diagnosis, model, goalTxt,
		strings.Join(failing, "; "), receiptPath, residualTxt, nextTxt), nil
}

func fnumDisplay(f float64) string {
	if f == math.Trunc(f) && !math.IsInf(f, 0) {
		return fmt.Sprintf("%d", int64(f))
	}
	return regexp.MustCompile(`\d`).ReplaceAllString(fmt.Sprintf("%v", f), "$0")
}

// AppendImpossibleEntry mirrors append_impossible_entry: no-op ("")
// for passing receipts; appends entry + blank line otherwise.
func AppendImpossibleEntry(path string, receipt map[string]any, diagnosis, goal, nextTry string) (string, error) {
	if b, ok := receipt["ok"].(bool); ok && b {
		return "", nil
	}
	entry, err := FormatImpossibleEntry(receipt, diagnosis, goal, nextTry)
	if err != nil {
		return "", err
	}
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return "", err
		}
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return "", err
	}
	defer f.Close()
	if _, err := f.WriteString(entry + "\n"); err != nil {
		return "", err
	}
	return entry, nil
}

// DiagnoseFailure mirrors _diagnose_failure.
func DiagnoseFailure(receipt map[string]any) string {
	reasons := ""
	for _, f := range stringListOK(receipt["failure_reasons"]) {
		reasons += f + " "
	}
	if strings.Contains(reasons, "missing") || strings.Contains(reasons, "unwired") {
		return "missing-check"
	}
	if strings.Contains(reasons, "clause9") {
		return "model-ceiling"
	}
	return "underspecified"
}

// WriteReceipt mirrors write_receipt (compact JSON + trailing newline).
func WriteReceipt(path string, receipt map[string]any) error {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return err
		}
	}
	raw, err := json.Marshal(receipt)
	if err != nil {
		return err
	}
	return os.WriteFile(path, append(raw, '\n'), 0o644)
}
