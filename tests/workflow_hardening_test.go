package tests

import (
	"fmt"
	"os"
	"path/filepath"
	"sort"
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
				} else {
					section = "permissions"
				}
			case "concurrency":
				hasConcurrencyKey = true
				if cleanVal != "" {
					hasConcurrencyVal = true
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
			}
		case "concurrency":
			if ok && key == "group" && stripYAMLComment(val) != "" {
				hasConcurrencyVal = true
			}
		case "jobs":
			if jobIndent == -1 {
				jobIndent = indent
			}
			if indent == jobIndent {
				currentJob = ""
				jobPropIndent = -1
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
	}
	if !hasConcurrencyKey || !hasConcurrencyVal {
		violations = append(violations, fmt.Sprintf("%s: missing top-level concurrency", name))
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
	sort.Strings(workflows)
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
			yaml: `name: CI
on: [push]
permissions:
  contents: read
concurrency:
  group: ci-${{ github.ref }}
  cancel-in-progress: true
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
			yaml: `name: CI
on: [push]
permissions:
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
			yaml: `name: CI
on: [push]
permissions:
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
			yaml: `name: CI
on: [push]
permissions: { contents: read }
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
			yaml: `name: CI
on: [push]
permissions:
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
