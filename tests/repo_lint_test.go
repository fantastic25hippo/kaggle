package tests

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// repoDeadScriptRefs lists deleted Python/shell scripts that must not be
// referenced in any tracked Markdown documentation.
var repoDeadScriptRefs = []string{
	"kaggle/bootstrap.sh",
	"kaggle/profile.sh",
	"/tmp/kgrun/prewarm.py",
	"verify_e2e.",
	"test_check_no_legacy_paging_hooks.sh",
	"verify_e2e.py",
	"lint_receipts.py",
	"analyze_forensics.py",
	"doc_lint.sh",
	"check_no_legacy_paging_hooks.sh",
	"install-pi-provider.sh",
	"install-t3-rule.sh",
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
		text := string(data)
		for _, ref := range repoDeadScriptRefs {
			if strings.Contains(text, ref) {
				errs = append(errs, fmt.Sprintf("%s references deleted script %q", rel, ref))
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
	for i, ref := range repoDeadScriptRefs {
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
