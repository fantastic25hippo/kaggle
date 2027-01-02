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

func isV1Receipt(base string, data map[string]any, strictAll bool) bool {
	if IsV1ReceiptName(base, strictAll) {
		return true
	}
	schema := strings.ToLower(fmt.Sprintf("%v", data["schema"]))
	if strings.HasPrefix(schema, "t4x2_run") || strings.Contains(schema, "run3") || strings.Contains(schema, "run4") {
		return true
	}
	if _, hasMPE := data["machine_predicate_evaluation"]; hasMPE {
		return true
	}
	return false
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
	return fnumEq(list[0], 0) && fnumEq(list[1], 0)
}

func mpeEqual(committed, expected any) bool {
	switch exp := expected.(type) {
	case bool:
		b, ok := committed.(bool)
		return ok && b == exp
	case string:
		s, ok := committed.(string)
		return ok && s == exp
	case int:
		return fnumEq(committed, float64(exp))
	case map[string]bool:
		cm, ok := committed.(map[string]any)
		if !ok || len(cm) != len(exp) {
			return false
		}
		for k, v := range exp {
			cb, ok := cm[k].(bool)
			if !ok || cb != v {
				return false
			}
		}
		return true
	case []string:
		cl, ok := committed.([]any)
		if !ok || len(cl) != len(exp) {
			return false
		}
		for i, v := range exp {
			cs, ok := cl[i].(string)
			if !ok || cs != v {
				return false
			}
		}
		return true
	default:
		return committed == expected
	}
}

func formatLintVal(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case bool:
		if x {
			return "True"
		}
		return "False"
	case string:
		return "'" + x + "'"
	case json.Number:
		return x.String()
	case []any:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = formatLintVal(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case []string:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = "'" + e + "'"
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, "'"+k+"': "+formatLintVal(x[k]))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	case map[string]bool:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, "'"+k+"': "+formatLintVal(x[k]))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	default:
		return fmt.Sprintf("%v", v)
	}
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
			errors = append(errors, fmt.Sprintf("%s: forbidden secret/URL pattern '%s'", name, pat))
		}
	}
	if !isV1Receipt(name, data, strictAll) {
		return errors
	}
	if loc := tmpPathRe.FindStringIndex(text); loc != nil {
		idx := loc[0]
		end := idx + 60
		if end > len(text) {
			end = len(text)
		}
		snippet := strings.Split(text[idx:end], "\"")[0]
		errors = append(errors, fmt.Sprintf("%s: forbidden /tmp/ path: '%s'", name, snippet))
	}
	if len(raw) > MaxV1Bytes {
		errors = append(errors, fmt.Sprintf("%s: size %d > %d bytes", name, len(raw), MaxV1Bytes))
	}
	for _, key := range []string{"schema", "evidence_label"} {
		if !isNonEmpty(data[key]) {
			errors = append(errors, fmt.Sprintf("%s: missing required v1 field '%s'", name, key))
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
				if !mpeEqual(committed[key], expMap[key]) {
					errors = append(errors, fmt.Sprintf("%s: machine_predicate_evaluation.%s=%s != evaluate_receipt_ok %s", name, key, formatLintVal(committed[key]), formatLintVal(expMap[key])))
				}
			}
		}
		if rv, present := data["receipt_ok"]; present && !mpeEqual(rv, expected.OK) {
			errors = append(errors, fmt.Sprintf("%s: receipt_ok=%s != evaluate_receipt_ok %s", name, formatLintVal(rv), formatLintVal(expected.OK)))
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
	if len(args) == 0 {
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
