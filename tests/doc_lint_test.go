package tests

import (
	"encoding/json"
	"fmt"
	"go/ast"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// Port of the former t4x2-kaggle-engine/scripts/doc_lint.sh (+ its shell
// fixtures). Check 3's "scripts/doc_lint.sh exists" reference migrates to this
// Go test file, which is the replacement home of the lint.

type docLintOptions struct {
	docPath             string
	hwConfigPath        string
	generatedHeaderPath string // explicit; empty = auto-discover a CMake build
}

type hwConfigValues struct {
	VramPerGPU int `json:"vram_per_gpu_mib"`
	Headroom   int `json:"vram_safety_headroom_mib"`
	Cap20Guard int `json:"engine_cap20_guard_mib"`
	RingMin    int `json:"ring_min_mib"`
	PinnedHard int `json:"pinned_hard_cap_mib"`
}

func docLintExpected(hw hwConfigValues) map[string]int {
	return map[string]int{
		"vram_per_gpu_mib":         hw.VramPerGPU,
		"vram_safety_headroom_mib": hw.Headroom,
		"safety_ceiling_mib":       hw.VramPerGPU - hw.Headroom,
		"engine_cap20_guard_mib":   hw.Cap20Guard,
		"ring_min_mib":             hw.RingMin,
		"pinned_hard_cap_mib":      hw.PinnedHard,
	}
}

var docLintLocked = []struct {
	key string
	val int
}{
	{"vram_per_gpu_mib", 14911},
	{"vram_safety_headroom_mib", 1024},
	{"safety_ceiling_mib", 13887},
	{"engine_cap20_guard_mib", 9600},
	{"ring_min_mib", 128},
	{"pinned_hard_cap_mib", 3072},
}

var docLintHeaderKeys = []string{
	"vram_per_gpu_mib", "vram_safety_headroom_mib", "safety_ceiling_mib",
	"engine_cap20_guard_mib", "ring_min_mib", "pinned_hard_cap_mib",
}

func docLintHasNumber(text string, value int) bool {
	for _, needle := range []string{strconv.Itoa(value), commaGrouped(value)} {
		for start := 0; ; {
			idx := strings.Index(text[start:], needle)
			if idx < 0 {
				break
			}
			pos := start + idx
			beforeOK := pos == 0 || !isDigit(text[pos-1])
			end := pos + len(needle)
			afterOK := end == len(text) || !isDigit(text[end])
			if beforeOK && afterOK {
				return true
			}
			start = pos + 1
		}
	}
	return false
}

func isDigit(b byte) bool { return b >= '0' && b <= '9' }

func commaGrouped(v int) string {
	s := strconv.Itoa(v)
	neg := strings.HasPrefix(s, "-")
	if neg {
		s = s[1:]
	}
	var out []byte
	for i, c := range []byte(s) {
		if i > 0 && (len(s)-i)%3 == 0 {
			out = append(out, ',')
		}
		out = append(out, c)
	}
	if neg {
		return "-" + string(out)
	}
	return string(out)
}

func docLintResolveHeaders(root string, explicit string) []string {
	eng := filepath.Join(root, "t4x2-kaggle-engine")
	if explicit != "" {
		return []string{explicit}
	}
	candidates := []string{
		filepath.Join(eng, "build", "runtime", "t4x2_hardware_config.hpp"),
		filepath.Join(eng, "build", "generated", "t4x2_hardware_config.hpp"),
		filepath.Join(eng, "build", "t4x2_hardware_config.hpp"),
	}
	var found []string
	for _, c := range candidates {
		if _, err := os.Stat(c); err == nil {
			found = append(found, c)
		}
	}
	if len(found) > 0 {
		return found
	}
	// A configured CMake build must yield the generated header; fail closed
	// instead of silently skipping check 4d when a build tree exists.
	if _, err := os.Stat(filepath.Join(eng, "build", "CMakeCache.txt")); err == nil {
		return []string{candidates[0]}
	}
	return nil
}

func docLintCheckCapacity(lines []string) []string {
	headerRe := regexp.MustCompile(`^\|\s*Cell\s*\|\s*Accounted VRAM layout`)
	sepRe := regexp.MustCompile(`^\|\s*-+`)
	labelRe := regexp.MustCompile(`\b(MEASURED|DOCUMENTED|DERIVED|ESTIMATE|GAP)\b`)
	var errs []string
	inCapacity, checked := false, 0
	for i, line := range lines {
		if headerRe.MatchString(line) {
			inCapacity = true
			continue
		}
		if !inCapacity {
			continue
		}
		if !strings.HasPrefix(strings.TrimSpace(line), "|") {
			break
		}
		if sepRe.MatchString(line) || strings.HasPrefix(line, "| Cell ") {
			continue
		}
		checked++
		if !labelRe.MatchString(line) {
			errs = append(errs, fmt.Sprintf("capacity row missing Rule-4 label at line %d: %s", i+1, line))
		}
	}
	if len(errs) == 0 && checked == 0 {
		errs = append(errs, "capacity table not found")
	}
	return errs
}

var docLintHeaderAssignRe = regexp.MustCompile(`(?:#\s*define\s+|constexpr\s+[A-Za-z0-9_:]+\s+|static\s+const\s+int\s+)([A-Za-z_][A-Za-z0-9_]*)\s*(?:=|\s)\s*(\d+)\s*;?`)

func docLintCheck4(docPath, hwPath string, docBytes []byte, headers []string) []string {
	var errs []string
	fail := func(format string, args ...any) {
		errs = append(errs, "doc_lint: "+fmt.Sprintf(format, args...))
	}
	text := string(docBytes)
	if len(docBytes) > 8192 {
		fail("DESIGN.md byte cap exceeded: %d > 8192 bytes", len(docBytes))
	}
	lower := strings.ToLower(text)
	for _, phrase := range []string{"no-mmap", "generic_moe", "O_DIRECT", "13,600", "13600"} {
		if strings.Contains(lower, strings.ToLower(phrase)) {
			fail("forbidden stale phrase %q in %s", phrase, docPath)
		}
	}
	hwBytes, err := os.ReadFile(hwPath)
	if err != nil {
		fail("read hardware config %s: %v", hwPath, err)
		return errs
	}
	var hw hwConfigValues
	if err := json.Unmarshal(hwBytes, &hw); err != nil {
		fail("parse hardware config %s: %v", hwPath, err)
		return errs
	}
	expected := docLintExpected(hw)
	for _, l := range docLintLocked {
		if expected[l.key] != l.val {
			fail("%s: %s=%d != locked %d", hwPath, l.key, expected[l.key], l.val)
		}
	}
	for _, key := range []string{"vram_per_gpu_mib", "safety_ceiling_mib", "engine_cap20_guard_mib", "ring_min_mib", "pinned_hard_cap_mib"} {
		if !docLintHasNumber(text, expected[key]) {
			fail("%s: missing locked %s=%d from %s", docPath, key, expected[key], hwPath)
		}
	}
	for _, headerPath := range headers {
		headerBytes, err := os.ReadFile(headerPath)
		if err != nil {
			fail("missing generated hardware header: %s", headerPath)
			continue
		}
		assigns := map[string]int{}
		for _, m := range docLintHeaderAssignRe.FindAllSubmatch(headerBytes, -1) {
			v, _ := strconv.Atoi(string(m[2]))
			assigns[strings.ToUpper(string(m[1]))] = v
		}
		for _, key := range docLintHeaderKeys {
			sym := strings.ToUpper(key)
			found := false
			for name, got := range assigns {
				if name == sym || strings.HasSuffix(name, "_"+sym) {
					found = true
					if got != expected[key] {
						fail("%s: %s=%d != %s=%d from %s", headerPath, name, got, key, expected[key], hwPath)
					}
				}
			}
			if !found {
				fail("%s: missing constant for %s", headerPath, key)
			}
		}
	}
	return errs
}

// runDesignDocLint returns doc_lint failure strings; empty means PASS.
func runDesignDocLint(root string, opts docLintOptions) []string {
	eng := filepath.Join(root, "t4x2-kaggle-engine")
	docPath := opts.docPath
	if docPath == "" {
		docPath = filepath.Join(eng, "DESIGN.md")
	}
	hwPath := opts.hwConfigPath
	if hwPath == "" {
		hwPath = filepath.Join(root, "configs", "hardware", "t4x2.json")
	}
	docBytes, err := os.ReadFile(docPath)
	if err != nil {
		return []string{fmt.Sprintf("doc_lint: missing doc: %s", docPath)}
	}
	if _, err := os.Stat(hwPath); err != nil {
		return []string{fmt.Sprintf("doc_lint: missing hardware config: %s", hwPath)}
	}
	var errs []string
	lines := strings.Split(strings.ReplaceAll(string(docBytes), "\r\n", "\n"), "\n")
	ephemeralRe := regexp.MustCompile(`/tmp/[A-Za-z0-9_.-]`)
	for i, line := range lines {
		if ephemeralRe.MatchString(line) {
			errs = append(errs, fmt.Sprintf("doc_lint: ephemeral /tmp/ path citation found in %s at line %d: %s", docPath, i+1, line))
		}
	}
	for _, e := range docLintCheckCapacity(lines) {
		errs = append(errs, "doc_lint: "+e)
	}
	errs = append(errs, docLintCheckDeadRefs(string(docBytes), docPath)...)
	oracles, _ := filepath.Glob(filepath.Join(eng, "oracles", "*.json"))
	if len(oracles) == 0 {
		errs = append(errs, "doc_lint: missing referenced repo path: t4x2-kaggle-engine/oracles/*.json")
	}
	if _, err := os.Stat(filepath.Join(root, "tests", "doc_lint_test.go")); err != nil {
		errs = append(errs, "doc_lint: missing referenced repo path: tests/doc_lint_test.go")
	}
	errs = append(errs, docLintCheck4(docPath, hwPath, docBytes, docLintResolveHeaders(root, opts.generatedHeaderPath))...)
	return errs
}

// docLintDeadRefs are scripts deleted in the Pure-Go rewrite; DESIGN.md,
// IMPOSSIBLE.md, and non-comment string literals in internal/qualify/*.go
// must carry zero live references to them (enforcement now lives in Go:
// kgrun qualify / internal/qualify, receipt lint in tests/).
var docLintDeadRefs = []string{
	"verify_e2e.py",
	"verify_e2e.evaluate_receipt_ok",
	"lint_receipts.py",
	"analyze_forensics.py",
	"doc_lint.sh",
	"check_no_legacy_paging_hooks.sh",
	"test_check_no_legacy_paging_hooks.sh",
	"install-pi-provider.sh",
	"install-t3-rule.sh",
}

func docLintCheckDeadRefs(text string, docPath string) []string {
	var errs []string
	for _, ref := range docLintDeadRefs {
		if strings.Contains(text, ref) {
			errs = append(errs, fmt.Sprintf("doc_lint: %s references deleted script %q (live enforcement: kgrun qualify / internal/qualify)", docPath, ref))
		}
	}
	return errs
}

func docLintCheckGoStringLiterals(dir string) []string {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return []string{fmt.Sprintf("doc_lint: read %s: %v", dir, err)}
	}
	fset := token.NewFileSet()
	var errs []string
	scanned := 0
	for _, ent := range entries {
		name := ent.Name()
		if ent.IsDir() || !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		scanned++
		path := filepath.Join(dir, name)
		file, err := parser.ParseFile(fset, path, nil, 0)
		if err != nil {
			errs = append(errs, fmt.Sprintf("doc_lint: parse %s: %v", path, err))
			continue
		}
		ast.Inspect(file, func(n ast.Node) bool {
			lit, ok := n.(*ast.BasicLit)
			if !ok || lit.Kind != token.STRING {
				return true
			}
			val, err := strconv.Unquote(lit.Value)
			if err != nil {
				return true
			}
			pos := fset.Position(lit.Pos())
			errs = append(errs, docLintCheckDeadRefs(val, fmt.Sprintf("%s:%d", path, pos.Line))...)
			return true
		})
	}
	if scanned == 0 {
		return []string{fmt.Sprintf("doc_lint: no non-test Go files found in %s", dir)}
	}
	return errs
}

func docLintWrite(t *testing.T, dir, name, content string) string {
	t.Helper()
	p := filepath.Join(dir, name)
	if err := os.WriteFile(p, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestDesignDocLint(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	eng := filepath.Join(root, "t4x2-kaggle-engine")
	design := filepath.Join(eng, "DESIGN.md")
	hwConfig := filepath.Join(root, "configs", "hardware", "t4x2.json")
	realDesign, err := os.ReadFile(design)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()

	assertFails := func(name string, opts docLintOptions, wantSub string) {
		t.Helper()
		errs := runDesignDocLint(root, opts)
		if len(errs) == 0 {
			t.Fatalf("%s: expected doc_lint failure", name)
		}
		if wantSub != "" && !strings.Contains(strings.Join(errs, "\n"), wantSub) {
			t.Fatalf("%s: expected failure containing %q, got %v", name, wantSub, errs)
		}
	}
	assertPasses := func(name string, opts docLintOptions) {
		t.Helper()
		if errs := runDesignDocLint(root, opts); len(errs) > 0 {
			t.Fatalf("%s: expected doc_lint PASS, got %v", name, errs)
		}
	}

	// Negative: numeric capacity row without Rule-4 label.
	unlabeled := docLintWrite(t, dir, "unlabeled_capacity.md", "# Negative fixture: numeric capacity row without Rule-4 label\n\n| Cell | Accounted VRAM layout vs binding guard |\n|---|---|\n| **Qwen3.6 Full** | 20.61 GiB weights, 10,815 MiB/GPU |\n")
	assertFails("unlabeled capacity row", docLintOptions{docPath: unlabeled}, "capacity row missing Rule-4 label")

	// Negative: ephemeral /tmp path citation.
	ephemeral := docLintWrite(t, dir, "ephemeral_citation.md", "# Negative fixture: ephemeral /tmp path citation\n\nSource: /tmp/foo.json\n\n| Cell | Accounted VRAM layout vs binding guard |\n|---|---|\n| **Qwen3.6 Full** | 20.61 GiB weights (**MEASURED**) |\n")
	assertFails("ephemeral /tmp path citation", docLintOptions{docPath: ephemeral}, "ephemeral /tmp/ path citation")

	// Negative: over-8192B doc (valid content plus harmless padding).
	overCap := docLintWrite(t, dir, "over_cap.md", string(realDesign)+"\n"+strings.Repeat("x", 900)+"\n")
	assertFails("over-8192B doc", docLintOptions{docPath: overCap}, "byte cap exceeded")

	// Negative: each forbidden stale phrase.
	for _, phrase := range []string{"no-mmap", "generic_moe", "O_DIRECT", "13,600", "13600"} {
		stale := docLintWrite(t, dir, "stale.md", string(realDesign)+"\nSTALE: "+phrase+"\n")
		assertFails("stale phrase "+phrase, docLintOptions{docPath: stale}, "forbidden stale phrase")
	}

	// Negative: mismatched t4x2.json constant.
	hwBytes, err := os.ReadFile(hwConfig)
	if err != nil {
		t.Fatal(err)
	}
	var badHw map[string]any
	if err := json.Unmarshal(hwBytes, &badHw); err != nil {
		t.Fatal(err)
	}
	badHw["vram_per_gpu_mib"] = 15360
	badHwBytes, _ := json.Marshal(badHw)
	assertFails("mismatched t4x2.json constant", docLintOptions{docPath: design, hwConfigPath: docLintWrite(t, dir, "bad_t4x2.json", string(badHwBytes))}, "!= locked")

	// Negative: mismatched CMake-generated header constant.
	goodHeader := "#pragma once\n#define T4X2_VRAM_PER_GPU_MIB 14911\n#define T4X2_VRAM_SAFETY_HEADROOM_MIB 1024\n#define T4X2_SAFETY_CEILING_MIB 13887\n#define T4X2_ENGINE_CAP20_GUARD_MIB 9600\n#define T4X2_RING_MIN_MIB 128\n#define T4X2_PINNED_HARD_CAP_MIB 3072\n"
	goodHeaderPath := docLintWrite(t, dir, "good_header.hpp", goodHeader)
	badHeaderPath := docLintWrite(t, dir, "bad_header.hpp", strings.Replace(goodHeader, "T4X2_ENGINE_CAP20_GUARD_MIB 9600", "T4X2_ENGINE_CAP20_GUARD_MIB 9500", 1))
	assertFails("mismatched generated-header constant", docLintOptions{docPath: design, generatedHeaderPath: badHeaderPath}, "!= engine_cap20_guard_mib=")

	// Positive: real DESIGN.md alone and with a matching generated header.
	assertPasses("real DESIGN.md", docLintOptions{docPath: design})
	assertPasses("real DESIGN.md with good header", docLintOptions{docPath: design, generatedHeaderPath: goodHeaderPath})
}

func TestDesignDocNoDeadRefs(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	design := filepath.Join(root, "t4x2-kaggle-engine", "DESIGN.md")
	realDesign, err := os.ReadFile(design)
	if err != nil {
		t.Fatal(err)
	}
	if len(realDesign) > 8192 {
		t.Fatalf("DESIGN.md byte cap exceeded: %d > 8192 bytes", len(realDesign))
	}
	// Real DESIGN.md: zero live references to any deleted script.
	if errs := docLintCheckDeadRefs(string(realDesign), design); len(errs) != 0 {
		t.Fatalf("real DESIGN.md dead refs: %v", errs)
	}
	if errs := runDesignDocLint(root, docLintOptions{docPath: design}); len(errs) != 0 {
		t.Fatalf("real DESIGN.md doc_lint: %v", errs)
	}
	// Real IMPOSSIBLE.md and internal/qualify/*.go: zero dead references.
	impossible := filepath.Join(root, "t4x2-kaggle-engine", "IMPOSSIBLE.md")
	realImpossible, err := os.ReadFile(impossible)
	if err != nil {
		t.Fatal(err)
	}
	if errs := docLintCheckDeadRefs(string(realImpossible), impossible); len(errs) != 0 {
		t.Fatalf("real IMPOSSIBLE.md dead refs: %v", errs)
	}
	qualifyDir := filepath.Join(root, "internal", "qualify")
	if errs := docLintCheckGoStringLiterals(qualifyDir); len(errs) != 0 {
		t.Fatalf("real internal/qualify dead refs: %v", errs)
	}
	// Negative: every dead script name is caught, bare or under scripts/.
	for _, ref := range docLintDeadRefs {
		for _, text := range []string{"see scripts/" + ref + " for enforcement\n", "run " + ref + " now\n"} {
			errs := docLintCheckDeadRefs(text, "fixture.md")
			if len(errs) == 0 || !strings.Contains(strings.Join(errs, "\n"), ref) {
				t.Fatalf("ref %q text %q: errs=%v", ref, text, errs)
			}
		}
	}
	// Negative through the full lint: real doc + one dead reference fails.
	dir := t.TempDir()
	dead := docLintWrite(t, dir, "dead_ref.md", string(realDesign)+"\nSee scripts/verify_e2e.py for enforcement.\n")
	errs := runDesignDocLint(root, docLintOptions{docPath: dead})
	if !strings.Contains(strings.Join(errs, "\n"), "references deleted script \"verify_e2e.py\"") {
		t.Fatalf("full-lint dead-ref negative: %v", errs)
	}
	// Negative IMPOSSIBLE.md fixture: deleted script refs rejected.
	badImp := string(realImpossible) + "\n- machine-evaluated `verify_e2e.evaluate_receipt_ok()` and `test_check_no_legacy_paging_hooks.sh`\n"
	impErrs := strings.Join(docLintCheckDeadRefs(badImp, "IMPOSSIBLE.md"), "\n")
	for _, want := range []string{"verify_e2e.evaluate_receipt_ok", "test_check_no_legacy_paging_hooks.sh"} {
		if !strings.Contains(impErrs, want) {
			t.Fatalf("IMPOSSIBLE.md negative missing %q: %s", want, impErrs)
		}
	}
	// Positive Go fixture: comments, test files, and frozen schema are allowed.
	goodGoDir := filepath.Join(dir, "good_go")
	if err := os.MkdirAll(goodGoDir, 0700); err != nil {
		t.Fatal(err)
	}
	docLintWrite(t, goodGoDir, "ok.go", "package q\n// Ported from verify_e2e.py\nconst schema = \"t4x2_verify_e2e_receipt_v1\"\nconst harness = \"kgrun qualify\"\n")
	docLintWrite(t, goodGoDir, "ok_test.go", "package q\nconst ignored = \"verify_e2e.py\"\n")
	if errs := docLintCheckGoStringLiterals(goodGoDir); len(errs) != 0 {
		t.Fatalf("positive Go fixture falsely flagged: %v", errs)
	}
	// Negative Go fixture: dead ref inside non-comment string literal fails.
	badGoDir := filepath.Join(dir, "bad_go")
	if err := os.MkdirAll(badGoDir, 0700); err != nil {
		t.Fatal(err)
	}
	docLintWrite(t, badGoDir, "bad.go", "package q\nconst msg = \"run verify_e2e.py or verify_e2e.evaluate_receipt_ok\"\n")
	goErrs := strings.Join(docLintCheckGoStringLiterals(badGoDir), "\n")
	for _, want := range []string{"verify_e2e.py", "verify_e2e.evaluate_receipt_ok"} {
		if !strings.Contains(goErrs, want) {
			t.Fatalf("Go string literal negative missing %q: %s", want, goErrs)
		}
	}
	// Positive control: live Go enforcement references are not flagged.
	live := "Receipt gate: `kgrun qualify` (`internal/qualify/`), `tests/doc_lint_test.go`, `tests/engine_hygiene_test.go`.\n"
	if errs := docLintCheckDeadRefs(live, "fixture.md"); len(errs) != 0 {
		t.Fatalf("live refs falsely flagged: %v", errs)
	}
}
