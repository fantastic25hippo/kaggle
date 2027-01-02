package tests

import (
	"fmt"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var (
	actionSHAPinRe      = regexp.MustCompile(`^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_./-]+)?@[0-9a-f]{40}$`)
	unsafeShellInterpRe = regexp.MustCompile(`\$\{\{\s*github\.(ref_name|head_ref|event\.)`)
)

func isReleaseWorkflowFile(name string) bool {
	base := strings.ToLower(filepath.Base(name))
	return base == "release.yml" || base == "release.yaml"
}

// isTagOnlyPushTrigger reports whether the workflow's top-level `on:` section
// triggers exclusively on `push` with `tags` patterns starting with `v`.
func isTagOnlyPushTrigger(src string) bool {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	inOn := false
	eventIndent := -1
	inPush := false
	pushPropIndent := -1
	inTags := false
	tagsIndent := -1
	seenPush := false
	seenTags := false
	hasTagPattern := false

	checkTagPattern := func(raw string) bool {
		pat := strings.Trim(strings.TrimSpace(stripYAMLComment(raw)), `"'`)
		return pat != "" && strings.HasPrefix(pat, "v")
	}

	for _, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" || strings.HasPrefix(trimmed, "#") {
			continue
		}
		indent := len(raw) - len(strings.TrimLeft(raw, " "))
		key, val, ok := splitYAMLKeyValue(trimmed)

		if indent == 0 {
			if inOn {
				break
			}
			if ok && key == "on" {
				if stripYAMLComment(val) != "" {
					return false
				}
				inOn = true
			}
			continue
		}
		if !inOn {
			continue
		}
		if eventIndent == -1 {
			eventIndent = indent
		}
		if indent == eventIndent {
			inPush = false
			inTags = false
			pushPropIndent = -1
			if !ok || key != "push" || stripYAMLComment(val) != "" {
				return false
			}
			inPush = true
			seenPush = true
			continue
		}
		if !inPush || indent < eventIndent {
			return false
		}
		if pushPropIndent == -1 {
			pushPropIndent = indent
		}
		if indent == pushPropIndent {
			inTags = false
			if !ok || key != "tags" {
				return false
			}
			seenTags = true
			cleanVal := stripYAMLComment(val)
			if cleanVal != "" {
				if !strings.HasPrefix(cleanVal, "[") || !strings.HasSuffix(cleanVal, "]") {
					return false
				}
				inner := strings.TrimSpace(cleanVal[1 : len(cleanVal)-1])
				if inner == "" {
					return false
				}
				for _, item := range strings.Split(inner, ",") {
					if !checkTagPattern(item) {
						return false
					}
					hasTagPattern = true
				}
			} else {
				inTags = true
				tagsIndent = indent
			}
			continue
		}
		if inTags && indent > tagsIndent && strings.HasPrefix(trimmed, "-") {
			item := strings.TrimSpace(strings.TrimPrefix(trimmed, "-"))
			if !checkTagPattern(item) {
				return false
			}
			hasTagPattern = true
		}
	}
	return seenPush && seenTags && hasTagPattern
}

func isAllowedReleasePublishPerms(scalar string, entries map[string]string, count int) bool {
	if scalar != "" || count != 3 {
		return false
	}
	return entries["contents"] == "write" &&
		entries["id-token"] == "write" &&
		entries["attestations"] == "write"
}

func isTagRefGuard(ifExpr string) bool {
	clean := strings.Trim(strings.TrimSpace(ifExpr), `"'`)
	return strings.Contains(clean, "startsWith(github.ref, 'refs/tags/v')") ||
		strings.Contains(clean, `startsWith(github.ref, "refs/tags/v")`)
}

func validateConcurrencyCancel(name string, isTagRelease, hasCancel bool, cancelVal string) []string {
	if isTagRelease {
		if !hasCancel || cancelVal != "false" {
			return []string{fmt.Sprintf("%s: release concurrency cancel-in-progress must be false (got %q)", name, cancelVal)}
		}
		return nil
	}
	if !hasCancel || cancelVal != "${{ github.ref != 'refs/heads/main' }}" {
		return []string{fmt.Sprintf("%s: concurrency cancel-in-progress must be exactly ${{ github.ref != 'refs/heads/main' }} (got %q)", name, cancelVal)}
	}
	return nil
}

func validateJobPermissions(name string, isTagRelease bool, jobOrder []string, jobPermEntries map[string]map[string]string, jobPermCount map[string]int, jobPermScalar, jobIf map[string]string) []string {
	var violations []string
	for _, job := range jobOrder {
		entries, hasEntries := jobPermEntries[job]
		_, hasCount := jobPermCount[job]
		if !hasEntries && !hasCount && jobPermScalar[job] == "" {
			continue
		}
		if isTagRelease && job == "publish" && isAllowedReleasePublishPerms(jobPermScalar[job], entries, jobPermCount[job]) {
			if !isTagRefGuard(jobIf[job]) {
				violations = append(violations, fmt.Sprintf("%s: release job %q with write permissions must guard if: startsWith(github.ref, 'refs/tags/v') (got %q)", name, job, jobIf[job]))
			}
			continue
		}
		if jobPermScalar[job] != "" || jobPermCount[job] != 1 || entries["contents"] != "read" {
			violations = append(violations, fmt.Sprintf("%s: job %q permissions must be exactly contents: read (scalar=%q entries=%v count=%d)", name, job, jobPermScalar[job], entries, jobPermCount[job]))
		}
	}
	return violations
}

func validateWorkflowPinsAndShell(name, src string) []string {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	var violations []string
	runBlockIndent := -1

	for i, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			continue
		}
		indent := len(raw) - len(strings.TrimLeft(raw, " "))
		if runBlockIndent >= 0 {
			if indent > runBlockIndent {
				if unsafeShellInterpRe.MatchString(raw) {
					violations = append(violations, fmt.Sprintf("%s:%d: unsafe inline shell interpolation in run block (bind via env: instead)", name, i+1))
				}
				continue
			}
			runBlockIndent = -1
		}
		if strings.HasPrefix(trimmed, "#") {
			continue
		}
		lineBody := strings.TrimSpace(strings.TrimPrefix(trimmed, "-"))
		key, val, ok := splitYAMLKeyValue(lineBody)
		if !ok {
			continue
		}
		if key == "uses" {
			ref := strings.Trim(stripYAMLComment(val), `"'`)
			if !strings.HasPrefix(ref, "./") && !strings.HasPrefix(ref, "docker://") && !actionSHAPinRe.MatchString(ref) {
				violations = append(violations, fmt.Sprintf("%s:%d: action %q must be pinned to a full 40-char commit SHA", name, i+1, ref))
			}
		}
		if key == "run" {
			if isYAMLBlockScalar(val) {
				runBlockIndent = indent
			} else if unsafeShellInterpRe.MatchString(val) {
				violations = append(violations, fmt.Sprintf("%s:%d: unsafe inline shell interpolation in run command (bind via env: instead)", name, i+1))
			}
		}
	}
	return violations
}

func TestWorkflowHardeningReleasePolicy(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name        string
		filename    string
		yaml        string
		wantContain string
	}{
		{
			name:     "valid tag-triggered release workflow passes",
			filename: "release.yml",
			yaml: `name: release
on:
  push:
    tags:
      - 'v*'
permissions:
  contents: read
concurrency:
  group: ${{ github.workflow }}-${{ github.ref }}
  cancel-in-progress: false
jobs:
  verify:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1
      - run: go test ./...
  publish:
    needs: verify
    if: startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    timeout-minutes: 15
    permissions:
      contents: write
      id-token: write
      attestations: write
    steps:
      - uses: actions/attest-build-provenance@4d101475d8b20a2381f78447822ac1eab6504dd8 # v4.2.2
`,
			wantContain: "",
		},
		{
			name:     "non-release workflow cannot use publish write permissions",
			filename: "ci.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
permissions:
  contents: read
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}
jobs:
  publish:
    if: startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    timeout-minutes: 15
    permissions:
      contents: write
      id-token: write
      attestations: write
`,
			wantContain: `job "publish" permissions must be exactly contents: read`,
		},
		{
			name:     "release workflow rejects top-level write permissions",
			filename: "release.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
permissions:
  contents: write
concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false
jobs:
  verify:
    runs-on: ubuntu-latest
    timeout-minutes: 15
`,
			wantContain: "top-level permissions must be exactly contents: read",
		},
		{
			name:     "release workflow rejects extra write scope on publish job",
			filename: "release.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
permissions:
  contents: read
concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false
jobs:
  publish:
    if: startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    timeout-minutes: 15
    permissions:
      contents: write
      id-token: write
      attestations: write
      packages: write
`,
			wantContain: `job "publish" permissions must be exactly contents: read`,
		},
		{
			name:     "release workflow rejects write permissions on non-publish job",
			filename: "release.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
permissions:
  contents: read
concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false
jobs:
  build:
    if: startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    timeout-minutes: 15
    permissions:
      contents: write
      id-token: write
      attestations: write
`,
			wantContain: `job "build" permissions must be exactly contents: read`,
		},
		{
			name:     "release workflow rejects non-tag trigger with publish write permissions",
			filename: "release.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
  pull_request:
permissions:
  contents: read
concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false
jobs:
  publish:
    if: startsWith(github.ref, 'refs/tags/v')
    runs-on: ubuntu-latest
    timeout-minutes: 15
    permissions:
      contents: write
      id-token: write
      attestations: write
`,
			wantContain: `job "publish" permissions must be exactly contents: read`,
		},
		{
			name:     "release publish job missing tag ref guard rejected",
			filename: "release.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
permissions:
  contents: read
concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false
jobs:
  publish:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    permissions:
      contents: write
      id-token: write
      attestations: write
`,
			wantContain: `must guard if: startsWith(github.ref, 'refs/tags/v')`,
		},
		{
			name:     "unpinned action rejected",
			filename: "release.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
permissions:
  contents: read
concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false
jobs:
  verify:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
`,
			wantContain: "must be pinned to a full 40-char commit SHA",
		},
		{
			name:     "inline github.ref_name shell interpolation rejected",
			filename: "release.yml",
			yaml: `on:
  push:
    tags:
      - 'v*'
permissions:
  contents: read
concurrency:
  group: release-${{ github.ref }}
  cancel-in-progress: false
jobs:
  verify:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - run: |
          echo ${{ github.ref_name }}
`,
			wantContain: "unsafe inline shell interpolation",
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			violations := validateWorkflowHardening(tc.filename, tc.yaml)
			if tc.wantContain == "" {
				if len(violations) != 0 {
					t.Fatalf("expected no violations, got: %v", violations)
				}
				return
			}
			joined := strings.Join(violations, "\n")
			if !strings.Contains(joined, tc.wantContain) {
				t.Fatalf("expected violation containing %q, got: %v", tc.wantContain, violations)
			}
		})
	}
}
