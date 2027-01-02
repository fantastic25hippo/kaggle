package tests

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"testing"
)

func isYAMLBlockScalar(val string) bool {
	if idx := strings.Index(val, " #"); idx >= 0 {
		val = val[:idx]
	}
	val = strings.TrimSpace(val)
	if len(val) == 0 || (val[0] != '|' && val[0] != '>') {
		return false
	}
	rest := val[1:]
	if len(rest) > 0 && (rest[0] == '-' || rest[0] == '+') {
		rest = rest[1:]
	}
	for i := 0; i < len(rest); i++ {
		if rest[i] < '0' || rest[i] > '9' {
			return false
		}
	}
	return true
}

func stripYAMLComment(val string) string {
	val = strings.TrimSpace(val)
	if val == "" || strings.HasPrefix(val, "#") {
		return ""
	}
	if idx := strings.Index(val, " #"); idx >= 0 {
		val = strings.TrimSpace(val[:idx])
	}
	return val
}

func splitYAMLKeyValue(trimmed string) (key, val string, ok bool) {
	if strings.HasPrefix(trimmed, "-") {
		return "", "", false
	}
	colon := strings.IndexByte(trimmed, ':')
	if colon <= 0 {
		return "", "", false
	}
	if colon+1 < len(trimmed) && trimmed[colon+1] != ' ' && trimmed[colon+1] != '\t' {
		return "", "", false
	}
	key = strings.TrimSpace(trimmed[:colon])
	val = strings.TrimSpace(trimmed[colon+1:])
	return key, val, key != ""
}

// parseInlinePerms parses "{contents: read}" flow maps or scalars.
func parseInlinePerms(val string) (entries map[string]string, count int, scalar string) {
	val = strings.TrimSpace(stripYAMLComment(val))
	if strings.HasPrefix(val, "{") && strings.HasSuffix(val, "}") {
		entries = map[string]string{}
		inner := strings.TrimSpace(val[1 : len(val)-1])
		if inner == "" {
			return entries, 0, ""
		}
		for _, part := range strings.Split(inner, ",") {
			k, v, ok := splitYAMLKeyValue(strings.TrimSpace(part))
			if !ok {
				scalar = val
				return entries, count, scalar
			}
			entries[strings.TrimSpace(k)] = strings.Trim(strings.TrimSpace(stripYAMLComment(v)), `"'`)
			count++
		}
		return entries, count, ""
	}
	return nil, 1, strings.Trim(val, `"'`)
}

func validateWorkflowHardening(name, src string) []string {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")

	var (
		hasPermissionsKey bool
		hasPermissionsVal bool
		hasConcurrencyKey bool
		hasConcurrencyVal bool
		section           string
		jobIndent         = -1
		currentJob        string
		jobPropIndent     = -1
		jobOrder          []string
		jobTimeouts       = map[string]int{}
		jobTimeoutInvalid = map[string]bool{}
		blockScalarIndent = -1
		violations        []string
		permEntries       = map[string]string{}
		permCount         int
		permScalar        string
		cancelVal         string
		hasCancel         bool
		jobPermEntries    = map[string]map[string]string{}
		jobPermCount      = map[string]int{}
		jobPermScalar     = map[string]string{}
		jobPermBlockInd   = -1
	)

	for _, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			continue
		}
		indent := len(raw) - len(strings.TrimLeft(raw, " "))
		if blockScalarIndent >= 0 {
			if indent > blockScalarIndent {
				continue
			}
			blockScalarIndent = -1
		}
		if strings.HasPrefix(trimmed, "#") {
			continue
		}

		key, val, ok := splitYAMLKeyValue(trimmed)
		if ok && isYAMLBlockScalar(val) {
			blockScalarIndent = indent
		}

		if indent == 0 {
			section = ""
			currentJob = ""
			jobPropIndent = -1
			if !ok {
				continue
			}
			cleanVal := stripYAMLComment(val)
			switch key {
			case "permissions":
				hasPermissionsKey = true
				if cleanVal != "" {
					hasPermissionsVal = true
					e, c, s := parseInlinePerms(cleanVal)
					permEntries, permCount, permScalar = e, c, s
				} else {
					section = "permissions"
				}
			case "concurrency":
				hasConcurrencyKey = true
				if cleanVal != "" {
					hasConcurrencyVal = true
					if strings.HasPrefix(cleanVal, "{") {
						// Flow map: extract cancel-in-progress if present.
						if e, _, _ := parseInlinePerms(cleanVal); e != nil {
							if v, present := e["cancel-in-progress"]; present {
								cancelVal, hasCancel = v, true
							}
						}
					}
				} else {
					section = "concurrency"
				}
			case "jobs":
				section = "jobs"
				jobIndent = -1
			}
			continue
		}

		switch section {
		case "permissions":
			if ok && stripYAMLComment(val) != "" {
				hasPermissionsVal = true
				permEntries[key] = strings.Trim(stripYAMLComment(val), `"'`)
				permCount++
			}
		case "concurrency":
			if ok && key == "group" && stripYAMLComment(val) != "" {
				hasConcurrencyVal = true
			}
			if ok && key == "cancel-in-progress" {
				cancelVal, hasCancel = strings.TrimSpace(stripYAMLComment(val)), true
			}
		case "jobs":
			if jobIndent == -1 {
				jobIndent = indent
			}
			if indent == jobIndent {
				currentJob = ""
				jobPropIndent = -1
				jobPermBlockInd = -1
				if ok {
					currentJob = key
					jobOrder = append(jobOrder, currentJob)
					jobTimeouts[currentJob] = 0
				}
				continue
			}
			if currentJob == "" || indent < jobIndent {
				continue
			}
			if jobPropIndent == -1 {
				jobPropIndent = indent
			}
			if jobPermBlockInd >= 0 && indent > jobPermBlockInd && ok {
				if jobPermEntries[currentJob] == nil {
					jobPermEntries[currentJob] = map[string]string{}
				}
				jobPermEntries[currentJob][key] = strings.Trim(stripYAMLComment(val), `"'`)
				jobPermCount[currentJob]++
			}
			if jobPermBlockInd >= 0 && indent <= jobPermBlockInd {
				jobPermBlockInd = -1
			}
			if indent == jobPropIndent && ok && key == "permissions" {
				cleanVal := stripYAMLComment(val)
				if cleanVal != "" {
					e, c, s := parseInlinePerms(cleanVal)
					if e != nil {
						jobPermEntries[currentJob] = e
					}
					jobPermCount[currentJob] = c
					jobPermScalar[currentJob] = s
				} else {
					jobPermBlockInd = indent
					if jobPermEntries[currentJob] == nil {
						jobPermEntries[currentJob] = map[string]string{}
					}
					if _, seen := jobPermCount[currentJob]; !seen {
						jobPermCount[currentJob] = 0
					}
				}
			}
			if indent == jobPropIndent && ok && key == "timeout-minutes" {
				rawTimeout := strings.Trim(stripYAMLComment(val), `"'`)
				n, err := strconv.Atoi(rawTimeout)
				if err != nil || n <= 0 {
					jobTimeoutInvalid[currentJob] = true
					violations = append(violations, fmt.Sprintf("%s: job %q has invalid timeout-minutes %q (must be a positive integer)", name, currentJob, rawTimeout))
				} else {
					jobTimeouts[currentJob] = n
				}
			}
		}
	}

	if !hasPermissionsKey || !hasPermissionsVal {
		violations = append(violations, fmt.Sprintf("%s: missing top-level permissions", name))
	} else if permScalar != "" || permCount != 1 || permEntries["contents"] != "read" {
		violations = append(violations, fmt.Sprintf("%s: top-level permissions must be exactly contents: read (scalar=%q entries=%v count=%d)", name, permScalar, permEntries, permCount))
	}
	if !hasConcurrencyKey || !hasConcurrencyVal {
		violations = append(violations, fmt.Sprintf("%s: missing top-level concurrency", name))
	}
	if !hasCancel || cancelVal != "${{ github.ref != 'refs/heads/main' }}" {
		violations = append(violations, fmt.Sprintf("%s: concurrency cancel-in-progress must be exactly ${{ github.ref != 'refs/heads/main' }} (got %q)", name, cancelVal))
	}
	for _, job := range jobOrder {
		entries, hasEntries := jobPermEntries[job]
		_, hasCount := jobPermCount[job]
		if !hasEntries && !hasCount && jobPermScalar[job] == "" {
			continue
		}
		if jobPermScalar[job] != "" || jobPermCount[job] != 1 || entries["contents"] != "read" {
			violations = append(violations, fmt.Sprintf("%s: job %q permissions must be exactly contents: read (scalar=%q entries=%v count=%d)", name, job, jobPermScalar[job], entries, jobPermCount[job]))
		}
	}
	if len(jobOrder) == 0 {
		violations = append(violations, fmt.Sprintf("%s: no jobs defined", name))
	}
	for _, job := range jobOrder {
		if !jobTimeoutInvalid[job] && jobTimeouts[job] <= 0 {
			violations = append(violations, fmt.Sprintf("%s: job %q missing positive timeout-minutes", name, job))
		}
	}
	return violations
}

func TestWorkflowHardening(t *testing.T) {
	t.Parallel()
	dir := filepath.Join(repoRoot(t), ".github", "workflows")
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("read %s: %v", dir, err)
	}

	var workflows []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".yml" || ext == ".yaml" {
			workflows = append(workflows, e.Name())
		}
	}
	slices.Sort(workflows)
	if len(workflows) == 0 {
		t.Fatalf("no workflow files found in %s", dir)
	}

	var allViolations []string
	for _, name := range workflows {
		data, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read workflow %s: %v", name, err)
		}
		allViolations = append(allViolations, validateWorkflowHardening(name, string(data))...)
	}
	if len(allViolations) > 0 {
		t.Fatalf("workflow hardening violations:\n%s", strings.Join(allViolations, "\n"))
	}
}

func TestWorkflowHardeningRejectsMissingControls(t *testing.T) {
	t.Parallel()

	cases := []struct {
		name        string
		yaml        string
		wantContain string
	}{
		{
			name: "valid workflow passes",
			yaml: `permissions:
  contents: read
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - run: echo ok
`,
			wantContain: "",
		},
		{
			name: "missing permissions",
			yaml: `name: CI
on: [push]
concurrency:
  group: ci-${{ github.ref }}
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
`,
			wantContain: "missing top-level permissions",
		},
		{
			name: "missing concurrency",
			yaml: `permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
`,
			wantContain: "missing top-level concurrency",
		},
		{
			name: "missing timeout-minutes on job",
			yaml: `permissions:
  contents: read
concurrency:
  group: ci-${{ github.ref }}
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - name: step timeout does not satisfy job timeout
        timeout-minutes: 5
        run: echo ok
`,
			wantContain: `job "build" missing positive timeout-minutes`,
		},
		{
			name: "non-positive timeout-minutes",
			yaml: `permissions: { contents: read }
concurrency:
  group: ci-${{ github.ref }}
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 0
`,
			wantContain: `job "build" has invalid timeout-minutes`,
		},
		{
			name: "second job missing timeout-minutes",
			yaml: `permissions:
  contents: read
concurrency:
  group: ci-${{ github.ref }}
jobs:
  lint:
    runs-on: ubuntu-latest
    timeout-minutes: 10
  test:
    runs-on: ubuntu-latest
`,
			wantContain: `job "test" missing positive timeout-minutes`,
		},
		{
			name: "permissions write-all scalar rejected",
			yaml: `permissions: write-all
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
`,
			wantContain: "top-level permissions must be exactly contents: read",
		},
		{
			name: "permissions contents write rejected",
			yaml: `permissions:
  contents: write
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
`,
			wantContain: "top-level permissions must be exactly contents: read",
		},
		{
			name: "permissions extra key rejected",
			yaml: `permissions:
  contents: read
  id-token: write
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
`,
			wantContain: "top-level permissions must be exactly contents: read",
		},
		{
			name: "job permissions widening rejected",
			yaml: `permissions:
  contents: read
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: ${{ github.ref != 'refs/heads/main' }}
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    permissions:
      id-token: write
`,
			wantContain: `job "build" permissions must be exactly contents: read`,
		},
		{
			name: "cancel-in-progress true rejected",
			yaml: `permissions:
  contents: read
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true
jobs:
  build:
    runs-on: ubuntu-latest
    timeout-minutes: 15
`,
			wantContain: "concurrency cancel-in-progress must be exactly",
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			violations := validateWorkflowHardening("fixture.yml", tc.yaml)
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
