package tests

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

const (
	discoveryLogRelPath        = "KAGGLE_DISCOVERY_LOG.md"
	retiredDiscoveryDocRelPath = "2026-12-24-discovery.md"
	discoveryEngineCfgRelPath  = "configs/engines/llamacpp-t4-7635c1fd.json"
	discoveryHWCfgRelPath      = "configs/hardware/t4x2.json"
)

var (
	discoveryFencedCSVRe    = regexp.MustCompile("(?i)^\\s*(?:`{3,}|~{3,})\\s*csv\\b")
	discoveryEphemeralTmpRe = regexp.MustCompile(`/tmp/[A-Za-z0-9_./-]+\.json\b`)
	discoveryTPBanRe        = regexp.MustCompile(`(?i)\btensor\s+parallelism\b|(?:--split-mode|-sm)\s+tensor\b.*\b(?:no-go|banned|forbidden)\b`)
	discoveryTPAnnotatedRe  = regexp.MustCompile(`(?i)\b(superseded|historical)\b`)
)

type discoveryEngineConfig struct {
	Runtime struct {
		Defaults struct {
			SplitMode string `json:"split_mode"`
		} `json:"defaults"`
	} `json:"runtime"`
}

func checkDiscoveryLogLint(root string, mdRelPaths []string) []string {
	var errs []string
	fail := func(format string, args ...any) {
		errs = append(errs, "discovery_log_lint: "+fmt.Sprintf(format, args...))
	}

	// Rule 5a: retired 2026-12-24-discovery.md must not exist on disk.
	retiredAbs := filepath.Join(root, retiredDiscoveryDocRelPath)
	if _, err := os.Stat(retiredAbs); err == nil {
		fail("retired doc %s must be deleted", retiredDiscoveryDocRelPath)
	} else if !os.IsNotExist(err) {
		fail("stat %s: %v", retiredDiscoveryDocRelPath, err)
	}

	// Rule 5b: no tracked Markdown file may link to or reference 2026-12-24-discovery.md.
	for _, rel := range mdRelPaths {
		normRel := filepath.ToSlash(filepath.Clean(filepath.FromSlash(rel)))
		if normRel == retiredDiscoveryDocRelPath {
			continue
		}
		data, err := os.ReadFile(filepath.Join(root, filepath.FromSlash(normRel)))
		if err != nil {
			fail("read %s: %v", normRel, err)
			continue
		}
		if strings.Contains(string(data), retiredDiscoveryDocRelPath) {
			fail("%s still references deleted %s", normRel, retiredDiscoveryDocRelPath)
		}
	}

	// Verify locked hardware config values (host_ram_ceiling_mib=30720, vram_per_gpu_mib=14911).
	hwPath := filepath.Join(root, filepath.FromSlash(discoveryHWCfgRelPath))
	hwBytes, err := os.ReadFile(hwPath)
	if err != nil {
		fail("read %s: %v", discoveryHWCfgRelPath, err)
	} else {
		var hw hardwareDocConfig
		if err := json.Unmarshal(hwBytes, &hw); err != nil {
			fail("parse %s: %v", discoveryHWCfgRelPath, err)
		} else if hw.VramPerGPU != 14911 || hw.HostRAMCeiling != 30720 {
			fail("%s unexpected hardware constants: vram_per_gpu_mib=%d host_ram_ceiling_mib=%d", discoveryHWCfgRelPath, hw.VramPerGPU, hw.HostRAMCeiling)
		}
	}

	// Verify active engine default split_mode is "tensor".
	engPath := filepath.Join(root, filepath.FromSlash(discoveryEngineCfgRelPath))
	engBytes, err := os.ReadFile(engPath)
	if err != nil {
		fail("read %s: %v", discoveryEngineCfgRelPath, err)
	} else {
		var eng discoveryEngineConfig
		if err := json.Unmarshal(engBytes, &eng); err != nil {
			fail("parse %s: %v", discoveryEngineCfgRelPath, err)
		} else if eng.Runtime.Defaults.SplitMode != "tensor" {
			fail("%s split_mode=%q, want \"tensor\"", discoveryEngineCfgRelPath, eng.Runtime.Defaults.SplitMode)
		}
	}

	logPath := filepath.Join(root, discoveryLogRelPath)
	logBytes, err := os.ReadFile(logPath)
	if err != nil {
		fail("read %s: %v", discoveryLogRelPath, err)
		return errs
	}
	lines := strings.Split(strings.ReplaceAll(string(logBytes), "\r\n", "\n"), "\n")
	for i, line := range lines {
		lineNo := i + 1

		// Rule 2: zero fenced CSV blocks in KAGGLE_DISCOVERY_LOG.md.
		if discoveryFencedCSVRe.MatchString(line) {
			fail("%s:%d contains forbidden fenced csv block (use kaggle_reliability.csv as single ledger)", discoveryLogRelPath, lineNo)
		}

		// Rule 3: zero ephemeral /tmp/*.json artifact paths (runtime scratch /tmp and /tmp/kgrun allowed).
		if loc := discoveryEphemeralTmpRe.FindString(line); loc != "" {
			fail("%s:%d contains ephemeral artifact path %q", discoveryLogRelPath, lineNo, loc)
		}

		// Rule 4: zero stale VRAM constants (15360, 14000, 14336; and 30720 outside host RAM cgroup context).
		for _, stale := range []int{15360, 14000, 14336} {
			if docLintHasNumber(line, stale) {
				fail("%s:%d contains stale VRAM constant %d", discoveryLogRelPath, lineNo, stale)
			}
		}
		if docLintHasNumber(line, 30720) &&
			!strings.Contains(line, "cgroup_memory_max_mib") &&
			!strings.Contains(line, "host_ram_ceiling_mib") {
			fail("%s:%d contains stale VRAM constant 30720 outside host RAM cgroup context", discoveryLogRelPath, lineNo)
		}

		// Rule 6: no unannotated tensor-parallelism ban contradicting split_mode="tensor".
		if discoveryTPBanRe.MatchString(line) && !discoveryTPAnnotatedRe.MatchString(line) {
			fail("%s:%d contains unannotated tensor-parallelism ban contradicting %s split_mode=\"tensor\"", discoveryLogRelPath, lineNo, discoveryEngineCfgRelPath)
		}
	}
	return errs
}

func TestDiscoveryLogLint(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	mdFiles := trackedMarkdownFiles(t, root)
	if errs := checkDiscoveryLogLint(root, mdFiles); len(errs) != 0 {
		t.Fatalf("discovery log lint failed:\n%s", strings.Join(errs, "\n"))
	}
}

func writeValidDiscoveryFixture(t *testing.T, dir string, logContent string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Join(dir, "configs", "hardware"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Join(dir, "configs", "engines"), 0o755); err != nil {
		t.Fatal(err)
	}
	docLintWrite(t, filepath.Join(dir, "configs", "hardware"), "t4x2.json", `{"vram_per_gpu_mib":14911,"vram_safety_headroom_mib":1024,"host_ram_ceiling_mib":30720}`)
	docLintWrite(t, filepath.Join(dir, "configs", "engines"), "llamacpp-t4-7635c1fd.json", `{"runtime":{"defaults":{"split_mode":"tensor"}}}`)
	docLintWrite(t, dir, "README.md", "[KAGGLE_DISCOVERY_LOG.md](KAGGLE_DISCOVERY_LOG.md)\n")
	docLintWrite(t, dir, discoveryLogRelPath, logContent)
}

func TestDiscoveryLogLintFixtures(t *testing.T) {
	t.Parallel()

	validLog := strings.Join([]string{
		"# Discovery Log",
		"- Scratch mounts `/tmp` and `/tmp/kgrun` and `/tmp/kgrun.log` are allowed.",
		"- VRAM `14,911 MiB` per GPU (`29,822 MiB` dual), bar `<= 13,887 MiB`.",
		"- Host RAM `cgroup_memory_max_mib: 30720 MiB` from `configs/hardware/t4x2.json`.",
		"- ~~Tensor Parallelism~~ *(superseded by `7635c1fd` `split_mode: \"tensor\"`)*.",
		"- Ledger: [kaggle_reliability.csv](kaggle_reliability.csv).",
		"",
	}, "\n")

	// Positive fixture: all rules pass.
	posDir := t.TempDir()
	writeValidDiscoveryFixture(t, posDir, validLog)
	if errs := checkDiscoveryLogLint(posDir, []string{"README.md", discoveryLogRelPath}); len(errs) != 0 {
		t.Fatalf("positive fixture unexpectedly failed: %v", errs)
	}

	// Negative fixtures covering every enforced rule.
	cases := []struct {
		name       string
		setup      func(t *testing.T, dir string) []string
		wantSubstr string
	}{
		{
			name: "fenced_csv_block",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog+"```csv\nts,notes\n```\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "forbidden fenced csv block",
		},
		{
			name: "ephemeral_tmp_json",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog+"Source: `/tmp/sweep_results.json`\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "ephemeral artifact path \"/tmp/sweep_results.json\"",
		},
		{
			name: "stale_vram_15360",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog+"Headroom vs `15,360 MiB` GPU total.\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "stale VRAM constant 15360",
		},
		{
			name: "stale_vram_14000",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog+"Below `14000` MiB bar (`exceeds_14000_mib=false`).\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "stale VRAM constant 14000",
		},
		{
			name: "stale_vram_14336",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog+"Safety ceiling `<= 14,336 MiB`.\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "stale VRAM constant 14336",
		},
		{
			name: "stale_vram_30720_vram_context",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog+"Dual VRAM `24,742 / 30,720 MiB`.\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "stale VRAM constant 30720",
		},
		{
			name: "retired_doc_present_on_disk",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog)
				docLintWrite(t, dir, retiredDiscoveryDocRelPath, "# Retired\n")
				return []string{"README.md", discoveryLogRelPath, retiredDiscoveryDocRelPath}
			},
			wantSubstr: "retired doc 2026-12-24-discovery.md must be deleted",
		},
		{
			name: "retired_doc_linked_in_readme",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog)
				docLintWrite(t, dir, "README.md", "[old](2026-12-24-discovery.md)\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "README.md still references deleted 2026-12-24-discovery.md",
		},
		{
			name: "unannotated_tensor_parallelism_ban",
			setup: func(t *testing.T, dir string) []string {
				writeValidDiscoveryFixture(t, dir, validLog+"| Banned | Tensor Parallelism / per-layer NCCL all-reduce |\n")
				return []string{"README.md", discoveryLogRelPath}
			},
			wantSubstr: "unannotated tensor-parallelism ban",
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			mdFiles := tc.setup(t, dir)
			errs := checkDiscoveryLogLint(dir, mdFiles)
			joined := strings.Join(errs, "\n")
			if len(errs) == 0 || !strings.Contains(joined, tc.wantSubstr) {
				t.Fatalf("case %s: expected error containing %q, got %v", tc.name, tc.wantSubstr, errs)
			}
		})
	}
}
