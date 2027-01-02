package qualify

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"unicode/utf8"
)

// Port of lint_receipts.py: fail-closed schema lint for committed receipts.
// Tiers: (1) all receipts: JSON validity, object root, secret patterns;
// (2) v1 receipts (run*_receipt.json or --strict-v1): /tmp ban, size,
// schema/evidence fields, teardown, argv length; (3) run3/run4 receipts:
// committed machine_predicate_evaluation must equal the freshly computed
// 9-clause evaluate_receipt_ok verdict.

var SecretPatterns = []string{
	"kaggle.com/kernels",
	"token=",
	"bearer ",
	"kaggle_key",
	"kgrun.url",
	"proxy-",
	"x-xsrftoken",
}

var tmpPathRe = regexp.MustCompile(`/tmp/[A-Za-z0-9_.-]`)

const (
	MaxV1Bytes   = 32768
	MaxArgvChars = 512
)

// IsV1ReceiptName mirrors is_v1.
func IsV1ReceiptName(base string, strictAll bool) bool {
	return strictAll || (strings.HasPrefix(base, "run") && strings.HasSuffix(base, "_receipt.json"))
}

// WalkedValue is one leaf from walk_values.
type WalkedValue struct {
	Path  string
	Value any
}

// WalkValues collects leaf (path, value) pairs like Python walk_values
// (dict keys sorted here for determinism; Python preserves file order).
func WalkValues(obj any, path string, out *[]WalkedValue) {
	switch x := obj.(type) {
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			WalkValues(x[k], path+"/"+k, out)
		}
	case []any:
		for _, v := range x {
			WalkValues(v, path, out)
		}
	default:
		*out = append(*out, WalkedValue{Path: path, Value: obj})
	}
}

func medianFloat(vals any) any {
	list := asList(vals)
	var fs []float64
	for _, v := range list {
		if f, ok := medianNum(v); ok {
			fs = append(fs, f)
		}
	}
	if len(fs) == 0 {
		return nil
	}
	sort.Float64s(fs)
	mid := len(fs) / 2
	if len(fs)%2 == 1 {
		return fs[mid]
	}
	return (fs[mid-1] + fs[mid]) / 2.0
}

func medianNum(v any) (float64, bool) {
	switch x := v.(type) {
	case bool:
		if x {
			return 1, true
		}
		return 0, true
	}
	f := Fnum(v)
	if f == nil {
		return 0, false
	}
	return *f, true
}

func ppTokS(thr map[string]any, keys ...string) any {
	for _, k := range keys {
		v := thr[k]
		if m, ok := v.(map[string]any); ok {
			return m["tok_s"]
		}
		if _, ok := medianNum(v); ok {
			if _, isBool := v.(bool); !isBool {
				return v
			}
		}
	}
	return nil
}

func intOrZero(v any) int64 {
	if !pyTruthy(v) {
		return 0
	}
	n, err := pythonInt(v)
	if err != nil {
		return 0
	}
	return n
}

func falsyMap(m map[string]any, key string) map[string]any {
	v := m[key]
	if !pyTruthy(v) {
		return map[string]any{}
	}
	return asMap(v)
}

// NormalizeCommittedV1Receipt maps a committed Run 3/4 receipt cell onto
// evaluate_receipt_ok's input shape honestly (missing stays missing).
// Returns profile ("phase2"/"phase3") and whether a profile applies.
func NormalizeCommittedV1Receipt(data map[string]any, cell string) (string, map[string]any, bool) {
	if cell == "" {
		cell = "full_cell"
	}
	schema := pyStr(data["schema"])
	profile := ""
	hasProfile := true
	switch {
	case strings.Contains(schema, "run3"):
		profile = "phase2"
	case strings.Contains(schema, "run4"):
		profile = "phase3"
	default:
		hasProfile = false
	}
	c := asMap(data[cell])
	mode := "full"
	if strings.HasPrefix(cell, "cap") {
		mode = "cap"
	}
	parityIn := falsyMap(c, "parity")
	promptSrc := asList(parityIn["prompts"])
	prompts := make([]any, 0, len(promptSrc))
	for _, pv := range promptSrc {
		p := asMap(pv)
		n := intOrZero(p["match_prefix64"])
		expected := make([]any, n)
		actual := make([]any, n)
		margins := make([]any, n)
		for i := range margins {
			margins[i] = p["margin_at_first_diff_top1_top2"]
		}
		prompts = append(prompts, map[string]any{
			"id":                          p["id"],
			"expected_token_ids":          expected,
			"actual_token_ids":            actual,
			"margins":                     margins,
			"first_diff":                  p["first_diff"],
			"max_abs_chosen_logprob_diff": p["max_abs_lp_diff_prefix64"],
		})
	}
	obs := falsyMap(c, "obs_final")
	cg := falsyMap(c, "cgroup")
	thrVal := orPick(c["throughput"], c["throughput_from_server_slot_logs"])
	thr := asMap(thrVal)
	decodeMed := medianFloat(thr["decode256_tok_s"])
	peak := asMap(c["peak_vram_mib"])
	var fullDecode, capDecode any
	if mode == "full" {
		fullDecode = decodeMed
	} else {
		capDecode = decodeMed
	}
	mib := func(v any) any {
		f := Fnum(v)
		if f == nil {
			return nil
		}
		return *f / 1048576
	}
	rec := map[string]any{
		"mode":                      mode,
		"parity":                    map[string]any{"prompts": prompts, "pass": false, "failures": []any{}},
		"gguf_fd_closed":            pyTruthy(c["gguf_fd_closed"]),
		"gguf_post_boot_read_bytes": c["gguf_post_boot_read_bytes"],
		"rchar_delta":               c["rchar_delta_post_workload"],
		"cgroup": map[string]any{
			"oom_kill":        cg["oom_kill_delta"],
			"anon_mib":        mib(cg["anon_bytes"]),
			"file_mib":        mib(cg["file_bytes"]),
			"memory_peak_mib": mib(cg["memory_peak_bytes"]),
		},
		"vram_peak_mib":     []any{peak["gpu0"], peak["gpu1"]},
		"pinned_mib":        c["pinned_mib"],
		"teardown_vram_mib": c["teardown_vram_mib"],
		"meta_split1_syncs": obs["sync_counter"],
		"counters_wired":    false,
		"moe_telemetry": map[string]any{
			"sync_counter":                      obs["sync_counter"],
			"graph_recapture_count":             obs["graph_recapture_count"],
			"spilled_expert_cpu_fallback_count": obs["spilled_expert_cpu_fallback_count"],
			"hot_eviction_on_miss_count":        obs["hot_eviction_on_miss_count"],
			"exposed_h2d_ms":                    obs["exposed_h2d_ms"],
			"counters_wired":                    false,
		},
		"throughput": map[string]any{
			"full_decode_tok_s":  fullDecode,
			"cap20_decode_tok_s": capDecode,
			"decode_tok_s":       decodeMed,
			"pp256_tok_s":        ppTokS(thr, "pp256", "pp256_tok_s"),
			"pp1024_tok_s":       ppTokS(thr, "pp1024", "pp1024_tok_s"),
		},
	}
	return profile, rec, hasProfile
}

// MachinePredEval mirrors machine_predicate_evaluation's return dict.
type MachinePredEval struct {
	OK            bool            `json:"ok"`
	Profile       string          `json:"profile"`
	ClausesPassed int             `json:"clauses_passed"`
	ClauseResults map[string]bool `json:"clause_results"`
	FailedClauses []string        `json:"failed_clauses"`
}

// MachinePredicateEvaluation computes the expected machine gate for a
// receipt, or nil when no run3/run4 profile applies.
func MachinePredicateEvaluation(data map[string]any, hw map[string]any) (*MachinePredEval, error) {
	profile, rec, has := NormalizeCommittedV1Receipt(data, "full_cell")
	if !has {
		return nil, nil
	}
	ok, err := EvaluateReceiptOK(rec, hw, profile)
	if err != nil {
		return nil, err
	}
	clauses := map[string]bool{}
	if cr, ok2 := rec["clause_results"].(map[string]bool); ok2 {
		clauses = cr
	}
	passed := 0
	var failed []string
	for k, v := range clauses {
		if v {
			passed++
		} else {
			failed = append(failed, k)
		}
	}
	sort.Strings(failed)
	if failed == nil {
		failed = []string{}
	}
	return &MachinePredEval{OK: ok, Profile: profile, ClausesPassed: passed, ClauseResults: clauses, FailedClauses: failed}, nil
}

func decodeStrictJSON(raw []byte) (any, error) {
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var v any
	if err := dec.Decode(&v); err != nil {
		return nil, err
	}
	var extra any
	if err := dec.Decode(&extra); err == nil {
		return nil, fmt.Errorf("trailing data after JSON value")
	}
	return v, nil
}

func teardownIs00(v any) bool {
	list, ok := v.([]any)
	if !ok || len(list) != 2 {
		return false
	}
	return pyEqual(list[0], 0) && pyEqual(list[1], 0)
}

// CheckReceiptBytes lints one receipt's bytes (name used in messages).
func CheckReceiptBytes(name string, raw []byte, strictAll bool, hw map[string]any) []string {
	var errors []string
	decoded, err := decodeStrictJSON(raw)
	if err != nil || !utf8.Valid(raw) {
		if err == nil {
			err = fmt.Errorf("input is not valid UTF-8")
		}
		return []string{fmt.Sprintf("%s: invalid JSON/text: %v", name, err)}
	}
	data, ok := decoded.(map[string]any)
	if !ok {
		return []string{fmt.Sprintf("%s: root must be a JSON object", name)}
	}
	text := string(raw)
	lowered := strings.ToLower(text)
	for _, pat := range SecretPatterns {
		if strings.Contains(lowered, pat) {
			errors = append(errors, fmt.Sprintf("%s: forbidden secret/URL pattern %s", name, pyRepr(pat)))
		}
	}
	if !IsV1ReceiptName(name, strictAll) {
		return errors
	}
	if loc := tmpPathRe.FindStringIndex(text); loc != nil {
		idx := loc[0]
		end := idx + 60
		if end > len(text) {
			end = len(text)
		}
		snippet := strings.Split(text[idx:end], "\"")[0]
		errors = append(errors, fmt.Sprintf("%s: forbidden /tmp/ path: %s", name, pyRepr(snippet)))
	}
	if len(raw) > MaxV1Bytes {
		errors = append(errors, fmt.Sprintf("%s: size %d > %d bytes", name, len(raw), MaxV1Bytes))
	}
	for _, key := range []string{"schema", "evidence_label"} {
		if !pyTruthy(data[key]) {
			errors = append(errors, fmt.Sprintf("%s: missing required v1 field %s", name, pyRepr(key)))
		}
	}
	if !teardownIs00(data["teardown_vram_mib"]) {
		errors = append(errors, fmt.Sprintf("%s: teardown_vram_mib != [0, 0]", name))
	}
	var walked []WalkedValue
	WalkValues(data, "", &walked)
	for _, w := range walked {
		s, isStr := w.Value.(string)
		if !isStr {
			continue
		}
		lp := strings.ToLower(w.Path)
		if (strings.Contains(lp, "argv") || strings.Contains(lp, "command")) && utf8.RuneCountInString(s) > MaxArgvChars {
			errors = append(errors, fmt.Sprintf("%s: argv/command %s exceeds %d chars", name, w.Path, MaxArgvChars))
		}
	}
	expected, merr := MachinePredicateEvaluation(data, hw)
	if merr != nil {
		errors = append(errors, fmt.Sprintf("%s: machine_predicate_evaluation error: %v", name, merr))
		return errors
	}
	if expected != nil {
		committedRaw, present := data["machine_predicate_evaluation"]
		committed, isMap := committedRaw.(map[string]any)
		if !present || !isMap {
			errors = append(errors, fmt.Sprintf("%s: missing machine_predicate_evaluation (run kgrun qualify / internal/qualify.MachinePredicateEvaluation)", name))
		} else {
			expMap := map[string]any{
				"ok":             expected.OK,
				"profile":        expected.Profile,
				"clauses_passed": expected.ClausesPassed,
				"clause_results": expected.ClauseResults,
				"failed_clauses": expected.FailedClauses,
			}
			for _, key := range []string{"ok", "profile", "clauses_passed", "clause_results", "failed_clauses"} {
				if !pyEqual(committed[key], expMap[key]) {
					errors = append(errors, fmt.Sprintf("%s: machine_predicate_evaluation.%s=%s != evaluate_receipt_ok %s", name, key, pyRepr(committed[key]), pyRepr(expMap[key])))
				}
			}
		}
		if rv, present := data["receipt_ok"]; present && !pyEqual(rv, expected.OK) {
			errors = append(errors, fmt.Sprintf("%s: receipt_ok=%s != evaluate_receipt_ok %s", name, pyRepr(rv), pyRepr(expected.OK)))
		}
	}
	return errors
}

// CheckReceiptFile lints one receipt file from disk.
func CheckReceiptFile(path string, strictAll bool, hw map[string]any) []string {
	raw, err := os.ReadFile(path)
	if err != nil {
		return []string{fmt.Sprintf("%s: invalid JSON/text: %v", filepath.Base(path), err)}
	}
	return CheckReceiptBytes(filepath.Base(path), raw, strictAll, hw)
}

// FindBenchDir locates t4x2-kaggle-engine/bench by walking up from cwd.
func FindBenchDir() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", err
	}
	for {
		p := filepath.Join(dir, "t4x2-kaggle-engine", "bench")
		if st, err := os.Stat(p); err == nil && st.IsDir() {
			return p, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("bench directory not found from %s", dir)
		}
		dir = parent
	}
}

// LintReceipts mirrors lint_receipts.main path handling: args may be files
// or directories (glob *_receipt.json); no args defaults to the bench dir.
// Returns checked paths, lint errors, and a fatal error (missing path /
// no receipts / hardware config), mirroring exit-1-without-lint behavior.
func LintReceipts(args []string, strictAll bool) (checked []string, errs []string, fatal string) {
	var paths []string
	for _, arg := range args {
		p, aerr := filepath.Abs(arg)
		if aerr != nil {
			p = arg
		}
		st, err := os.Stat(p)
		if err != nil {
			return nil, nil, fmt.Sprintf("lint_receipts: missing path: %s", p)
		}
		if st.IsDir() {
			matches, _ := filepath.Glob(filepath.Join(p, "*_receipt.json"))
			sort.Strings(matches)
			paths = append(paths, matches...)
		} else {
			paths = append(paths, p)
		}
	}
	if len(paths) == 0 {
		bench, err := FindBenchDir()
		if err != nil {
			return nil, nil, "lint_receipts: FAIL: no receipts found"
		}
		matches, _ := filepath.Glob(filepath.Join(bench, "*_receipt.json"))
		sort.Strings(matches)
		paths = matches
	}
	if len(paths) == 0 {
		return nil, nil, "lint_receipts: FAIL: no receipts found"
	}
	hw, hwErr := LoadHardwareConfig("")
	for _, p := range paths {
		if hwErr != nil {
			// Machine-gated receipts need the config; surface the same
			// fail-closed reason Python's fail() would produce.
			raw, rerr := os.ReadFile(p)
			if rerr == nil {
				if dv, derr := decodeStrictJSON(raw); derr == nil {
					if dm, ok := dv.(map[string]any); ok {
						if _, _, has := NormalizeCommittedV1Receipt(dm, "full_cell"); has {
							return paths, nil, hwErr.Error()
						}
					}
				}
			}
		}
		errs = append(errs, CheckReceiptFile(p, strictAll, hw)...)
	}
	return paths, errs, ""
}
