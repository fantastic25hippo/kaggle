package tests

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

// Domain-scoped lint for GRIEVANCES.md (following the tests/*_lint_test.go
// pattern so new prose-to-lint checks do not append to near-ceiling files).
const (
	grievancesMaxBytes      = 2500
	grievancesPrePruneBytes = 6661
)

var (
	grievancesRule4Re          = regexp.MustCompile(`\b(MEASURED|DOCUMENTED|ESTIMATE|DERIVED|GAP)\b`)
	grievancesFixedHeadingRe   = regexp.MustCompile(`(?i)^#{1,6}\s+(fixed|resolved)\b`)
	grievancesOpenHeadingRe    = regexp.MustCompile(`(?i)^#{1,6}\s+open\b`)
	grievancesAnyHeadingRe     = regexp.MustCompile(`^#{1,6}\s+`)
	grievancesResolvedBulletRe = regexp.MustCompile(`(?i)(^[-*]\s*\[x\]|\*\*(resolved|fixed)\b)`)
)

func runGrievancesLint(path string) []string {
	data, err := os.ReadFile(path)
	if err != nil {
		return []string{fmt.Sprintf("grievances_lint: read %s: %v", path, err)}
	}
	var errs []string
	if len(data) > grievancesMaxBytes {
		errs = append(errs, fmt.Sprintf("grievances_lint: GRIEVANCES.md byte cap exceeded: %d > %d bytes", len(data), grievancesMaxBytes))
	}

	section := ""
	lines := strings.Split(strings.ReplaceAll(string(data), "\r\n", "\n"), "\n")
	for i, line := range lines {
		trimmed := strings.TrimSpace(line)
		switch {
		case grievancesFixedHeadingRe.MatchString(trimmed):
			section = "fixed"
			errs = append(errs, fmt.Sprintf("grievances_lint: forbidden ## Fixed section at line %d: %s", i+1, trimmed))
			continue
		case grievancesOpenHeadingRe.MatchString(trimmed):
			section = "open"
			continue
		case grievancesAnyHeadingRe.MatchString(trimmed):
			section = "other"
			continue
		}

		isBullet := strings.HasPrefix(trimmed, "- ") || strings.HasPrefix(trimmed, "* ")
		if !isBullet {
			continue
		}
		if section == "fixed" {
			errs = append(errs, fmt.Sprintf("grievances_lint: resolved bullet under ## Fixed at line %d", i+1))
			continue
		}
		if section == "open" {
			if grievancesResolvedBulletRe.MatchString(trimmed) {
				errs = append(errs, fmt.Sprintf("grievances_lint: resolved bullet entry in ## Open at line %d", i+1))
			}
			if !grievancesRule4Re.MatchString(line) {
				errs = append(errs, fmt.Sprintf("grievances_lint: ## Open bullet missing Rule-4 label at line %d", i+1))
			}
		}
	}
	return errs
}

func TestGrievancesLint(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	realPath := filepath.Join(root, "GRIEVANCES.md")
	dir := t.TempDir()

	assertFails := func(name, path string, wantSubs ...string) {
		t.Helper()
		errs := runGrievancesLint(path)
		if len(errs) == 0 {
			t.Fatalf("%s: expected grievances_lint failure, got PASS", name)
		}
		joined := strings.Join(errs, "\n")
		for _, sub := range wantSubs {
			if !strings.Contains(joined, sub) {
				t.Fatalf("%s: expected failure containing %q, got:\n%s", name, sub, joined)
			}
		}
	}

	// Negative 1: pre-prune 6,661-byte GRIEVANCES.md with ## Fixed backlog.
	preHead := "# Grievances\n\n## Fixed\n\n- 2026-12-26: resolved item ("
	preTail := ")\n\n## Open\n- 2026-12-28: active item (MEASURED).\n"
	pad := grievancesPrePruneBytes - len(preHead) - len(preTail)
	prePrune := preHead + strings.Repeat("x", pad) + preTail
	if len(prePrune) != grievancesPrePruneBytes {
		t.Fatalf("pre-prune fixture length=%d, want %d", len(prePrune), grievancesPrePruneBytes)
	}
	assertFails("pre-prune 6661B GRIEVANCES.md",
		docLintWrite(t, dir, "pre_prune.md", prePrune),
		"byte cap exceeded: 6661 > 2500", "forbidden ## Fixed section", "resolved bullet under ## Fixed",
	)

	// Negative 2: over-cap ## Open-only file (> 2,500 bytes).
	overCap := "# Grievances\n\n## Open\n- 2026-12-30: " + strings.Repeat("a", grievancesMaxBytes) + " (MEASURED)\n"
	assertFails("over-cap GRIEVANCES.md",
		docLintWrite(t, dir, "over_cap.md", overCap),
		"byte cap exceeded",
	)

	// Negative 3: under-cap file containing a ## Fixed section and entry.
	withFixed := "# Grievances\n\n## Fixed\n- 2026-12-26: resolved issue (MEASURED)\n\n## Open\n- 2026-12-30: open issue (GAP)\n"
	assertFails("under-cap with ## Fixed",
		docLintWrite(t, dir, "with_fixed.md", withFixed),
		"forbidden ## Fixed section", "resolved bullet under ## Fixed",
	)

	// Negative 4: ## Open bullet missing a Rule-4 evidence label.
	unlabeled := "# Grievances\n\n## Open\n- 2026-12-30: active issue without evidence label.\n"
	assertFails("unlabeled ## Open bullet",
		docLintWrite(t, dir, "unlabeled.md", unlabeled),
		"missing Rule-4 label",
	)

	// Negative 5: resolved bullet markers inside ## Open.
	resolvedOpen := "# Grievances\n\n## Open\n- [x] 2026-12-30: done item (MEASURED)\n- 2026-12-30: **RESOLVED in v1** (MEASURED)\n"
	assertFails("resolved bullet in ## Open",
		docLintWrite(t, dir, "resolved_open.md", resolvedOpen),
		"resolved bullet entry in ## Open",
	)

	// Positive: real GRIEVANCES.md passes all checks.
	if errs := runGrievancesLint(realPath); len(errs) != 0 {
		t.Fatalf("real GRIEVANCES.md failed grievances_lint:\n%s", strings.Join(errs, "\n"))
	}
}
