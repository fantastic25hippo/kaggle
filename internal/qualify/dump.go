package qualify

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Layer-dump tensor-parity ported from verify_e2e.py
// load_dump_records / evaluate_dump_record / collect_layer_dumps
// (split from roofline.go for the <=500-line rule).

func asValues(obj map[string]any) []float64 {
	if obj == nil {
		return nil
	}
	for _, key := range []string{"values", "tensor", "data"} {
		if lst := asList(obj[key]); lst != nil {
			out := make([]float64, len(lst))
			for i, e := range lst {
				f := Fnum(e)
				if f == nil {
					// encoding/json float64 NaN cannot occur; treat
					// non-numeric as 0 like float(x) failure → None.
					return nil
				}
				out[i] = *f
			}
			return out
		}
	}
	return nil
}

func tensorStats(values []float64) (nanCount, infCount int, l2, maxAbs float64) {
	var sq float64
	for _, x := range values {
		if math.IsNaN(x) {
			nanCount++
		}
		if math.IsInf(x, 0) {
			infCount++
		}
		if finiteVal(x) {
			sq += x * x
			if a := math.Abs(x); a > maxAbs {
				maxAbs = a
			}
		}
	}
	return nanCount, infCount, math.Sqrt(sq), maxAbs
}

func diffMetrics(actual, reference []float64) (map[string]any, bool) {
	nanCount, infCount := 0, 0
	for _, x := range actual {
		if math.IsNaN(x) {
			nanCount++
		}
		if math.IsInf(x, 0) {
			infCount++
		}
	}
	for _, x := range reference {
		if math.IsNaN(x) {
			nanCount++
		}
		if math.IsInf(x, 0) {
			infCount++
		}
	}
	if len(actual) != len(reference) {
		return map[string]any{
			"error":     fmt.Sprintf("tensor length mismatch %d != %d", len(actual), len(reference)),
			"nan_count": nanCount, "inf_count": infCount,
		}, false
	}
	var refSq, diffSq, maxAbsDiff float64
	for i := range actual {
		r := reference[i]
		refSq += r * r
		if finiteVal(actual[i]) && finiteVal(r) {
			d := actual[i] - r
			diffSq += d * d
			if a := math.Abs(d); a > maxAbsDiff {
				maxAbsDiff = a
			}
		}
	}
	refL2 := math.Sqrt(refSq)
	diffL2 := math.Sqrt(diffSq)
	rel := 0.0
	if refL2 > 0 {
		rel = diffL2 / refL2
	} else if diffL2 != 0 {
		rel = math.Inf(1)
	}
	return map[string]any{
		"nan_count": nanCount, "inf_count": infCount,
		"relative_l2": rel, "max_abs_diff": maxAbsDiff,
	}, true
}

var dumpRecordKeys = []string{"layer", "nan_count", "relative_L2", "relative_l2", "values", "max_abs_diff"}

// LoadDumpRecords mirrors load_dump_records: per-line JSON objects with
// dump keys, falling back to whole-file JSON object/array.
func LoadDumpRecords(path string) []map[string]any {
	info, err := os.Stat(path)
	if err != nil {
		return nil
	}
	var files []string
	if info.IsDir() {
		_ = filepath.WalkDir(path, func(p string, d os.DirEntry, err error) error {
			if err == nil && !d.IsDir() {
				files = append(files, p)
			}
			return nil
		})
		sort.Strings(files)
	} else {
		files = []string{path}
	}
	var out []map[string]any
	for _, f := range files {
		raw, err := os.ReadFile(f) //nolint:gosec // reads caller-specified dump JSON/JSONL file
		if err != nil {
			continue
		}
		text := string(raw)
		parsedAny := false
		for _, rawLine := range strings.Split(text, "\n") {
			line := strings.TrimSpace(rawLine)
			if line == "" || !strings.Contains(line, "{") {
				continue
			}
			obj := DecodeObjectAt(line, strings.Index(line, "{"))
			if obj == nil {
				continue
			}
			for _, k := range dumpRecordKeys {
				if _, ok := obj[k]; ok {
					out = append(out, obj)
					parsedAny = true
					break
				}
			}
		}
		if !parsedAny {
			dec := json.NewDecoder(strings.NewReader(text))
			var whole any
			if dec.Decode(&whole) == nil {
				switch w := whole.(type) {
				case map[string]any:
					out = append(out, w)
				case []any:
					for _, e := range w {
						if m := asMap(e); m != nil {
							out = append(out, m)
						}
					}
				}
			}
		}
	}
	if out == nil {
		out = []map[string]any{}
	}
	return out
}

func numOrNilPtr(v any) *float64 { return Fnum(v) }

// EvaluateDumpRecord mirrors evaluate_dump_record. refObj may be nil.
func EvaluateDumpRecord(obj map[string]any, defaultResidency string, refObj map[string]any) map[string]any {
	residency := strings.ToLower(strVal(obj["residency"]))
	if residency == "" {
		residency = defaultResidency
	}
	if residency != "resident" && residency != "spilled" {
		residency = defaultResidency
	}
	maxAbsLimit := DumpMaxAbsLimitSpilled
	if residency == "resident" {
		maxAbsLimit = DumpMaxAbsLimitResident
	}
	values := asValues(obj)
	var refValues []float64
	if refObj != nil {
		refValues = asValues(refObj)
	}
	var failures []string
	layer := obj["layer"]
	nanP := numOrNilPtr(obj["nan_count"])
	infP := numOrNilPtr(obj["inf_count"])
	relP := numOrNilPtr(obj["relative_L2"])
	if relP == nil {
		relP = numOrNilPtr(obj["relative_l2"])
	}
	madP := numOrNilPtr(obj["max_abs_diff"])
	maxAbsBasis := ""
	if madP != nil {
		maxAbsBasis = "max_abs_diff"
	}
	applyDiff := func(dm map[string]any, ok bool) {
		if !ok {
			failures = append(failures, strVal(dm["error"]))
			return
		}
		nanP = fptr(float64(dm["nan_count"].(int)))
		infP = fptr(float64(dm["inf_count"].(int)))
		relP = numOrNilPtr(dm["relative_l2"])
		madP = numOrNilPtr(dm["max_abs_diff"])
		maxAbsBasis = "computed_values_diff"
	}
	if refObj != nil && refValues != nil && values != nil {
		dm, ok := diffMetrics(values, refValues)
		applyDiff(dm, ok)
	} else if values != nil && asList(obj["reference"]) != nil {
		ref := asValues(map[string]any{"values": obj["reference"]})
		if ref == nil {
			failures = append(failures, "invalid embedded reference tensor values")
		} else {
			dm, ok := diffMetrics(values, ref)
			applyDiff(dm, ok)
		}
	}
	if values != nil {
		nc, ic, _, _ := tensorStats(values)
		cur := 0.0
		if nanP != nil {
			cur = *nanP
		}
		if float64(nc) > cur {
			nanP = fptr(float64(nc))
		}
		cur = 0.0
		if infP != nil {
			cur = *infP
		}
		if float64(ic) > cur {
			infP = fptr(float64(ic))
		}
	}
	nanCount := int64(0)
	if nanP != nil {
		nanCount = int64(*nanP)
	}
	infCount := int64(0)
	if infP != nil {
		infCount = int64(*infP)
	}
	if madP == nil {
		if _, hasL2 := obj["l2"]; !hasL2 {
			if mp := numOrNilPtr(obj["max_abs"]); mp != nil {
				madP = mp
				maxAbsBasis = "max_abs"
			}
		}
	}
	if refObj != nil && relP == nil && madP == nil {
		failures = append(failures, fmt.Sprintf("layer %v: reference provided but no tensor values/diff metrics", layer))
	}
	if nanCount != 0 || infCount != 0 {
		failures = append(failures, fmt.Sprintf("layer %v: non-finite dump nan=%d inf=%d", layer, nanCount, infCount))
	}
	var relOK, madOK *bool
	if relP != nil {
		ok2 := finiteVal(*relP) && *relP <= DumpRelL2Limit
		relOK = &ok2
		if !ok2 {
			failures = append(failures, fmt.Sprintf("layer %v: relative_L2 %v > %v", layer, *relP, DumpRelL2Limit))
		}
	}
	if madP != nil {
		ok2 := finiteVal(*madP) && *madP <= maxAbsLimit
		madOK = &ok2
		if !ok2 {
			failures = append(failures, fmt.Sprintf("layer %v: max_abs %v > %v (%s)", layer, *madP, maxAbsLimit, residency))
		}
	}
	if relP == nil && madP == nil && len(failures) == 0 {
		failures = append(failures, fmt.Sprintf("layer %v: no relative_L2/max_abs parity metrics", layer))
	}
	if b, ok := obj["ok"].(bool); ok && !b {
		failures = append(failures, fmt.Sprintf("layer %v: dump ok=false (%s)", layer, strVal(obj["error"])))
	} else if errTxt := strVal(obj["error"]); errTxt != "" {
		failures = append(failures, fmt.Sprintf("layer %v: dump error=%s", layer, errTxt))
	}
	if failures == nil {
		failures = []string{}
	}
	return map[string]any{
		"layer": layer, "residency": residency,
		"nan_count": nanCount, "inf_count": infCount,
		"nan_inf_ok":  nanCount == 0 && infCount == 0,
		"relative_L2": nullableFloatPtr(relP), "relative_L2_ok": boolPtrOrNil(relOK),
		"max_abs": nullableFloatPtr(madP), "max_abs_basis": maxAbsBasisOrNil(maxAbsBasis, madP),
		"max_abs_ok": boolPtrOrNil(madOK), "max_abs_limit": maxAbsLimit,
		"hard_max_abs_limit":     DumpMaxAbsLimitSpilled,
		"resident_max_abs_limit": DumpMaxAbsLimitResident,
		"relative_L2_limit":      DumpRelL2Limit,
		"pass":                   len(failures) == 0, "failures": failures,
	}
}

func boolPtrOrNil(p *bool) any {
	if p == nil {
		return nil
	}
	return *p
}

func maxAbsBasisOrNil(basis string, madP *float64) any {
	if madP == nil || basis == "" {
		return nil
	}
	return basis
}

// CollectLayerDumps mirrors collect_layer_dumps.
func CollectLayerDumps(dumpLayer, dumpLayerRef, mode, obsDir string, backendDumpObjs []map[string]any) map[string]any {
	defaultResidency := "resident"
	if mode != "full" {
		defaultResidency = "spilled"
	}
	candidateObjs := []map[string]any{}
	for _, o := range backendDumpObjs {
		if o != nil {
			candidateObjs = append(candidateObjs, o)
		}
	}
	var refObjs []map[string]any
	refSeen := map[string]bool{}
	if dumpLayerRef != "" {
		refObjs = LoadDumpRecords(dumpLayerRef)
		if info, err := os.Stat(dumpLayerRef); err == nil {
			if info.IsDir() {
				_ = filepath.WalkDir(dumpLayerRef, func(p string, d os.DirEntry, err error) error {
					if err == nil && !d.IsDir() {
						if resolved, err := filepath.EvalSymlinks(p); err == nil {
							refSeen[resolved] = true
						}
					}
					return nil
				})
			} else if resolved, err := filepath.EvalSymlinks(dumpLayerRef); err == nil {
				refSeen[resolved] = true
			}
		}
	}
	if dumpLayer != "" {
		candidateObjs = append(candidateObjs, LoadDumpRecords(dumpLayer)...)
	} else if obsDir != "" {
		var scanFiles []string
		_ = filepath.WalkDir(obsDir, func(p string, d os.DirEntry, err error) error {
			if err == nil && !d.IsDir() {
				name := strings.ToLower(d.Name())
				if strings.Contains(name, "dump") || strings.Contains(name, "layer_tap") || strings.HasSuffix(name, ".tap") {
					resolved, _ := filepath.EvalSymlinks(p)
					if !refSeen[resolved] {
						scanFiles = append(scanFiles, p)
					}
				}
			}
			return nil
		})
		for _, fp := range scanFiles {
			candidateObjs = append(candidateObjs, LoadDumpRecords(fp)...)
		}
	}
	refMap := map[string]map[string]any{}
	refHasStrKey := map[string]any{}
	for idx, robj := range refObjs {
		layer := robj["layer"]
		key := fmt.Sprintf("%v|%T", layer, layer)
		if layer == nil {
			key = fmt.Sprintf("%d|int", idx)
			robj = cloneWithLayer(robj, idx)
		}
		refMap[key] = robj
		refHasStrKey[key] = layer
	}
	var records []map[string]any
	var failures []string
	for idx, obj := range candidateObjs {
		layer := obj["layer"]
		var refObj map[string]any
		if len(refMap) > 0 {
			key := fmt.Sprintf("%v|%T", layer, layer)
			if layer == nil {
				key = fmt.Sprintf("%d|int", idx)
			}
			refObj = refMap[key]
			if refObj == nil {
				// python keys layer values as-is (ints from JSON are
				// ints); float64(0) from Go JSON must match int 0.
				for _, robj := range refObjs {
					rl := robj["layer"]
					if layerEquals(rl, layer) {
						refObj = robj
						break
					}
					// indexed ref matching by position handled below
				}
			}
			if refObj == nil {
				failures = append(failures, fmt.Sprintf("layer %v: no matching reference dump", layerDisplay(layer, idx)))
			}
		}
		records = append(records, EvaluateDumpRecord(obj, defaultResidency, refObj))
	}
	if dumpLayer != "" && len(records) == 0 {
		failures = append(failures, "--dump-layer specified but no layer dump found")
	}
	if len(refMap) > 0 && len(refMap) != len(candidateObjs) {
		failures = append(failures, fmt.Sprintf("reference/candidate dump count mismatch %d != %d", len(refMap), len(candidateObjs)))
	}
	var maxRel, maxAbs *float64
	nanInfZero := true
	relAllOK := true
	madAllOK := true
	for _, rec := range records {
		failures = append(failures, rec["failures"].([]string)...)
		if f := Fnum(rec["relative_L2"]); f != nil && (maxRel == nil || *f > *maxRel) {
			maxRel = f
		}
		if f := Fnum(rec["max_abs"]); f != nil && (maxAbs == nil || *f > *maxAbs) {
			maxAbs = f
		}
		if rec["nan_inf_ok"] != true {
			nanInfZero = false
		}
		if b, ok := rec["relative_L2_ok"].(bool); ok && !b {
			relAllOK = false
		}
		if b, ok := rec["max_abs_ok"].(bool); ok && !b {
			madAllOK = false
		}
	}
	if records == nil {
		records = []map[string]any{}
	}
	if failures == nil {
		failures = []string{}
	}
	pass := len(failures) == 0 && (dumpLayer == "" || len(records) > 0)
	return map[string]any{
		"checked": len(records), "pass": pass, "nan_inf_zero": nanInfZero,
		"relative_L2_ok": relAllOK, "max_abs_ok": madAllOK,
		"relative_L2_limit":        DumpRelL2Limit,
		"max_abs_limit_spilled":    DumpMaxAbsLimitSpilled,
		"max_abs_limit_resident":   DumpMaxAbsLimitResident,
		"max_relative_L2_observed": nullableFloatPtr(maxRel),
		"max_abs_observed":         nullableFloatPtr(maxAbs),
		"records":                  records, "failures": failures,
	}
}

func cloneWithLayer(obj map[string]any, idx int) map[string]any {
	out := make(map[string]any, len(obj)+1)
	for k, v := range obj {
		out[k] = v
	}
	out["layer"] = idx
	return out
}

func layerEquals(a, b any) bool {
	if a == nil || b == nil {
		return false
	}
	fa, fb := Fnum(a), Fnum(b)
	if fa != nil && fb != nil {
		return *fa == *fb
	}
	return fmt.Sprintf("%v", a) == fmt.Sprintf("%v", b)
}

func layerDisplay(layer any, idx int) any {
	if layer == nil {
		return idx
	}
	return layer
}
