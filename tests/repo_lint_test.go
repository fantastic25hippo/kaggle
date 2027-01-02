package tests

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"testing"
)

var secretOrPIIPatterns = []*regexp.Regexp{
	regexp.MustCompile(`-----BEGIN[^-]*PRIVATE KEY-----`),
	regexp.MustCompile(`\bghp_[A-Za-z0-9]{20,}\b`),
	regexp.MustCompile(`\bgithub_pat_[A-Za-z0-9_]{20,}\b`),
	regexp.MustCompile(`\bAKIA[0-9A-Z]{16}\b`),
	regexp.MustCompile(`\b(KAGGLE_API_KEY|API_KEY|ACCESS_TOKEN|CLIENT_SECRET)\s*[:=]\s*["'][^"'\n]{8,}["']`),
	regexp.MustCompile(`(?i)"(kaggle_api_key|api[_-]?key|access[_-]?token|client[_-]?secret)"\s*[:=]\s*["'][^"'\n]{8,}["']`),
	regexp.MustCompile(`\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]*\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+`),
	regexp.MustCompile(`jupyter-proxy\.kaggle\.net/k/[^"'\s]+`),
	regexp.MustCompile(`/home/[A-Za-z0-9._-]+`),
}

var (
	emailPattern          = regexp.MustCompile(`[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}`)
	placeholderEmailHosts = map[string]bool{
		"example.com":        true,
		"example.org":        true,
		"example.net":        true,
		"example.invalid":    true,
		"noreply.github.com": true,
	}
)

func firstSecretOrPIIViolation(data []byte) (string, string) {
	for _, re := range secretOrPIIPatterns {
		if loc := re.Find(data); loc != nil {
			return string(loc), re.String()
		}
	}
	for _, m := range emailPattern.FindAll(data, -1) {
		addr := string(m)
		if idx := strings.LastIndexByte(addr, '@'); idx >= 0 {
			host := strings.ToLower(addr[idx+1:])
			if placeholderEmailHosts[host] {
				continue
			}
		}
		return addr, "non-placeholder email"
	}
	return "", ""
}

func isTrackedTextLintTarget(rel string) bool {
	slash := filepath.ToSlash(rel)
	base := filepath.Base(slash)
	if strings.HasPrefix(slash, ".git/") || strings.HasSuffix(base, "_test.go") ||
		strings.HasPrefix(base, "test_") && strings.HasSuffix(base, ".cpp") ||
		strings.HasSuffix(base, "_test.cpp") {
		return false
	}
	if strings.HasPrefix(slash, ".githooks/") || base == "Makefile" {
		return true
	}
	switch filepath.Ext(base) {
	case ".md", ".csv", ".json", ".sh", ".go", ".cpp", ".hpp", ".c", ".h", ".cu", ".patch", ".yml", ".yaml", ".toml":
		return true
	default:
		return false
	}
}

func trackedFiles(t *testing.T, root string) []string {
	t.Helper()
	cmd := exec.Command("git", "-C", root, "ls-files", "-z")
	out, err := cmd.Output()
	if err == nil {
		var files []string
		for _, entry := range bytes.Split(out, []byte{0}) {
			if len(entry) == 0 {
				continue
			}
			rel := filepath.ToSlash(string(entry))
			if _, statErr := os.Stat(filepath.Join(root, filepath.FromSlash(rel))); statErr == nil {
				files = append(files, rel)
			}
		}
		sort.Strings(files)
		return files
	}
	var files []string
	walkErr := filepath.WalkDir(root, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil {
			return werr
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "build" {
				return filepath.SkipDir
			}
			return nil
		}
		rel, rerr := filepath.Rel(root, path)
		if rerr != nil {
			return rerr
		}
		files = append(files, filepath.ToSlash(rel))
		return nil
	})
	if walkErr != nil {
		t.Fatalf("walk tracked files: %v", walkErr)
	}
	sort.Strings(files)
	return files
}

func TestTrackedFilesNoSecretsOrPII(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	files := trackedFiles(t, root)
	scanned := 0
	for _, rel := range files {
		if !isTrackedTextLintTarget(rel) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		scanned++
		if match, rule := firstSecretOrPIIViolation(data); match != "" {
			t.Errorf("secret/PII violation in %s: matched %q (%s)", rel, match, rule)
		}
	}
	if scanned == 0 {
		t.Fatal("expected to scan at least one tracked text file")
	}

	// Negative checks: ensure scanner catches synthetic secrets, PII, and personal paths.
	for _, sample := range []string{
		"avoid /home/alice/.cache",
		"contact alice@corp.io",
		"token ghp_1234567890abcdefghij1234",
		"https://jupyter-proxy.kaggle.net/k/123/tok/proxy",
	} {
		if m, _ := firstSecretOrPIIViolation([]byte(sample)); m == "" {
			t.Fatalf("expected secret/PII scanner to reject %q", sample)
		}
	}
	if m, _ := firstSecretOrPIIViolation([]byte("placeholder user@example.com and ~/.t3/scratch")); m != "" {
		t.Fatalf("unexpected secret/PII match on clean placeholder text: %q", m)
	}

	// Workflow/hook/YAML surfaces added by S1 must be scanned: a synthetic
	// token in a .yml-shaped line is caught, and the predicates must cover
	// .yml/.yaml/.toml plus extensionless .githooks entries.
	ymlToken := "env:\n  TOKEN: ghp_1234567890abcdefghij1234\n"
	if m, _ := firstSecretOrPIIViolation([]byte(ymlToken)); m == "" {
		t.Fatalf("expected secret scanner to reject synthetic .yml token %q", ymlToken)
	}
	for _, target := range []string{".github/workflows/ci.yml", "ci.yaml", "config.toml", ".githooks/pre-commit"} {
		if !isTrackedTextLintTarget(target) {
			t.Fatalf("expected %s to be a secret-scan target", target)
		}
	}
}

func loadModelTokens(t *testing.T, root string) []string {
	t.Helper()
	seen := map[string]bool{}
	add := func(tok string) {
		tok = strings.ToLower(strings.TrimSpace(tok))
		if tok != "" {
			seen[tok] = true
		}
	}
	for _, fam := range []string{"nemochonk", "qwen3.6", "qwen36", "muse-glimmer", "mellum"} {
		add(fam)
	}
	modelsDir := filepath.Join(root, "configs", "models")
	err := filepath.WalkDir(modelsDir, func(path string, d fs.DirEntry, werr error) error {
		if werr != nil || d.IsDir() || !strings.HasSuffix(path, ".json") {
			return werr
		}
		raw, rerr := os.ReadFile(path)
		if rerr != nil {
			return rerr
		}
		var cfg struct {
			ID string `json:"id"`
		}
		if jerr := json.Unmarshal(raw, &cfg); jerr != nil {
			return fmt.Errorf("parse %s: %w", path, jerr)
		}
		add(cfg.ID)
		return nil
	})
	if err != nil {
		t.Fatalf("walk configs/models: %v", err)
	}
	var tokens []string
	for tok := range seen {
		tokens = append(tokens, tok)
	}
	sort.Strings(tokens)
	return tokens
}

func isModelAgnosticTarget(rel string) bool {
	if strings.HasPrefix(rel, ".git/") || strings.HasSuffix(rel, "_test.go") {
		return false
	}
	if strings.HasSuffix(rel, ".sh") {
		return true
	}
	if strings.HasSuffix(rel, ".go") && (strings.HasPrefix(rel, "cmd/") || strings.HasPrefix(rel, "internal/")) {
		return true
	}
	if strings.HasPrefix(rel, "t4x2-kaggle-engine/bench/") {
		switch filepath.Ext(rel) {
		case ".cpp", ".hpp", ".c", ".h", ".cu":
			return true
		}
	}
	return false
}

func TestModelAgnosticCode(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	tokens := loadModelTokens(t, root)
	patterns := make([]*regexp.Regexp, 0, len(tokens))
	for _, tok := range tokens {
		patterns = append(patterns, regexp.MustCompile(`(?i)`+regexp.QuoteMeta(tok)))
	}

	scanned := 0
	for _, rel := range trackedFiles(t, root) {
		if !isModelAgnosticTarget(rel) {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			t.Fatalf("read %s: %v", rel, err)
		}
		scanned++
		lines := strings.Split(string(data), "\n")
		for idx, line := range lines {
			for _, re := range patterns {
				if loc := re.FindString(line); loc != "" {
					t.Errorf("hardcoded model token in %s:%d: matched %q", rel, idx+1, loc)
				}
			}
		}
	}
	if scanned == 0 {
		t.Fatal("expected to scan at least one non-test Go/shell/bench file")
	}
}

// deadScriptRefs is the single canonical list of deleted Python/shell
// scripts that must not be referenced live in tracked docs/code. Subsumed
// variants are dropped: "verify_e2e." covers verify_e2e.py and
// verify_e2e.evaluate_receipt_ok; "check_no_legacy_paging_hooks.sh" covers
// the test_-prefixed variant. Dated historical lines annotated with
// "(since replaced by ...)" are exempt (see deadRefExemptLine).
var deadScriptRefs = []string{
	"kaggle/bootstrap.sh",
	"kaggle/profile.sh",
	"/tmp/kgrun/prewarm.py",
	"verify_e2e.",
	"lint_receipts.py",
	"analyze_forensics.py",
	"doc_lint.sh",
	"check_no_legacy_paging_hooks.sh",
	"install-pi-provider.sh",
	"install-t3-rule.sh",
}

// deadRefExemptLine reports whether a dated historical line legitimately
// restores a deleted script name with a "(since replaced by ...)" note.
func deadRefExemptLine(line string) bool {
	return strings.Contains(line, "(since replaced by")
}

func trackedMarkdownFiles(t *testing.T, root string) []string {
	t.Helper()
	cmd := exec.Command("git", "ls-files", "--", "*.md")
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("git ls-files *.md: %v", err)
	}
	var files []string
	for _, line := range strings.Split(strings.ReplaceAll(string(out), "\r\n", "\n"), "\n") {
		if p := strings.TrimSpace(line); p != "" {
			files = append(files, p)
		}
	}
	if len(files) == 0 {
		t.Fatalf("git ls-files returned zero tracked markdown files")
	}
	return files
}

func checkDocsNoDeadScriptRefs(root string, relPaths []string) []string {
	var errs []string
	for _, rel := range relPaths {
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(rel)))
		if err != nil {
			errs = append(errs, fmt.Sprintf("read %s: %v", rel, err))
			continue
		}
		for _, line := range strings.Split(string(data), "\n") {
			if deadRefExemptLine(line) {
				continue
			}
			for _, ref := range deadScriptRefs {
				if strings.Contains(line, ref) {
					errs = append(errs, fmt.Sprintf("%s references deleted script %q", rel, ref))
				}
			}
		}
	}
	return errs
}

type hardwareDocConfig struct {
	VramPerGPU     int `json:"vram_per_gpu_mib"`
	Headroom       int `json:"vram_safety_headroom_mib"`
	HostRAMCeiling int `json:"host_ram_ceiling_mib"`
}

type suiteDocConfig struct {
	ExperimentalVRAMBar int `json:"experimental_vram_bar_mib"`
}

func checkHardwareDocConfigParity(docPath, hwConfigPath, suiteConfigPath string) []string {
	var errs []string
	docBytes, err := os.ReadFile(docPath)
	if err != nil {
		return []string{fmt.Sprintf("read %s: %v", docPath, err)}
	}
	hwBytes, err := os.ReadFile(hwConfigPath)
	if err != nil {
		return []string{fmt.Sprintf("read %s: %v", hwConfigPath, err)}
	}
	suiteBytes, err := os.ReadFile(suiteConfigPath)
	if err != nil {
		return []string{fmt.Sprintf("read %s: %v", suiteConfigPath, err)}
	}
	var hw hardwareDocConfig
	if err := json.Unmarshal(hwBytes, &hw); err != nil {
		return []string{fmt.Sprintf("parse %s: %v", hwConfigPath, err)}
	}
	var suite suiteDocConfig
	if err := json.Unmarshal(suiteBytes, &suite); err != nil {
		return []string{fmt.Sprintf("parse %s: %v", suiteConfigPath, err)}
	}

	locked := []struct {
		name string
		got  int
		want int
	}{
		{"vram_per_gpu_mib", hw.VramPerGPU, 14911},
		{"vram_safety_headroom_mib", hw.Headroom, 1024},
		{"host_ram_ceiling_mib", hw.HostRAMCeiling, 30720},
		{"experimental_vram_bar_mib", suite.ExperimentalVRAMBar, 13887},
	}
	for _, c := range locked {
		if c.got != c.want {
			errs = append(errs, fmt.Sprintf("%s=%d != locked %d", c.name, c.got, c.want))
		}
	}

	text := string(docBytes)
	required := []struct {
		name string
		val  int
	}{
		{"vram_per_gpu_mib", hw.VramPerGPU},
		{"total_vram_dual_mib", 2 * hw.VramPerGPU},
		{"vram_safety_headroom_mib", hw.Headroom},
		{"host_ram_ceiling_mib", hw.HostRAMCeiling},
		{"experimental_vram_bar_mib", suite.ExperimentalVRAMBar},
	}
	for _, r := range required {
		if !docLintHasNumber(text, r.val) {
			errs = append(errs, fmt.Sprintf("%s missing %s=%d", docPath, r.name, r.val))
		}
	}
	for _, stale := range []int{15360, 14000} {
		if docLintHasNumber(text, stale) {
			errs = append(errs, fmt.Sprintf("%s contains forbidden stale VRAM constant %s", docPath, commaGrouped(stale)))
		}
	}
	return errs
}

func TestAllDocsNoDeadScriptRefs(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	mdFiles := trackedMarkdownFiles(t, root)
	if errs := checkDocsNoDeadScriptRefs(root, mdFiles); len(errs) != 0 {
		t.Fatalf("dead script references in tracked docs:\n%s", strings.Join(errs, "\n"))
	}

	// Negative fixtures: every deleted script token must be flagged.
	dir := t.TempDir()
	for i, ref := range deadScriptRefs {
		name := fmt.Sprintf("dead_%d.md", i)
		docLintWrite(t, dir, name, fmt.Sprintf("See %s for details.\n", ref))
		errs := checkDocsNoDeadScriptRefs(dir, []string{name})
		if len(errs) == 0 || !strings.Contains(strings.Join(errs, "\n"), ref) {
			t.Fatalf("expected dead ref %q to fail, got %v", ref, errs)
		}
	}

	// Positive control: live Go/supervisor replacements must not be flagged.
	docLintWrite(t, dir, "live.md", "Live: internal/supervisor/supervisor.sh, internal/qualify/runner.go, kgrun-vm prewarm, kgrun qualify, tests/engine_hygiene_test.go, make install-pi-provider.\n")
	if errs := checkDocsNoDeadScriptRefs(dir, []string{"live.md"}); len(errs) != 0 {
		t.Fatalf("live references falsely flagged: %v", errs)
	}

	// Positive control: dated historical lines restored with an explicit
	// "(since replaced by ...)" annotation are exempt; the same reference
	// without the annotation must still fail.
	docLintWrite(t, dir, "hist.md", "Launching in `kaggle/bootstrap.sh` (since replaced by `internal/supervisor/supervisor.sh`) killed the server.\n")
	if errs := checkDocsNoDeadScriptRefs(dir, []string{"hist.md"}); len(errs) != 0 {
		t.Fatalf("annotated historical reference falsely flagged: %v", errs)
	}
	docLintWrite(t, dir, "hist.md", "Launching in `kaggle/bootstrap.sh` killed the server.\n")
	if errs := checkDocsNoDeadScriptRefs(dir, []string{"hist.md"}); len(errs) == 0 {
		t.Fatal("unannotated dead reference accepted")
	}
}

func TestHardwareDocConfigParity(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	docPath := filepath.Join(root, "docs", "t4x2-hardware.md")
	hwPath := filepath.Join(root, "configs", "hardware", "t4x2.json")
	suitePath := filepath.Join(root, "configs", "suites", "interactive-coding.json")

	if errs := checkHardwareDocConfigParity(docPath, hwPath, suitePath); len(errs) != 0 {
		t.Fatalf("hardware doc parity failed:\n%s", strings.Join(errs, "\n"))
	}

	dir := t.TempDir()
	realDoc, err := os.ReadFile(docPath)
	if err != nil {
		t.Fatal(err)
	}

	// Negative: stale VRAM constants 15,360 and 14,000 must be rejected.
	for _, stale := range []string{"15,360", "14,000"} {
		badDoc := docLintWrite(t, dir, "stale_"+stale+".md", string(realDoc)+"\nstale: "+stale+" MiB\n")
		errs := checkHardwareDocConfigParity(badDoc, hwPath, suitePath)
		if !strings.Contains(strings.Join(errs, "\n"), "forbidden stale VRAM constant") {
			t.Fatalf("stale %s: expected failure, got %v", stale, errs)
		}
	}

	// Negative: missing required constant must be rejected.
	missingDoc := docLintWrite(t, dir, "missing.md", strings.ReplaceAll(string(realDoc), "13,887", "13,000"))
	errs := checkHardwareDocConfigParity(missingDoc, hwPath, suitePath)
	if !strings.Contains(strings.Join(errs, "\n"), "missing experimental_vram_bar_mib=13887") {
		t.Fatalf("missing experimental bar: expected failure, got %v", errs)
	}

	// Negative: drifted config value must be rejected.
	badSuite := docLintWrite(t, dir, "bad_suite.json", `{"experimental_vram_bar_mib": 14000}`)
	errs = checkHardwareDocConfigParity(docPath, hwPath, badSuite)
	if !strings.Contains(strings.Join(errs, "\n"), "experimental_vram_bar_mib=14000 != locked 13887") {
		t.Fatalf("drifted suite config: expected failure, got %v", errs)
	}
}
