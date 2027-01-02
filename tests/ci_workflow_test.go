package tests

import (
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

func parseWorkflowJobBlocks(src string) map[string]string {
	lines := strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n")
	jobs := map[string]string{}
	inJobs := false
	jobIndent := -1
	currentJob := ""
	var buf []string

	flush := func() {
		if currentJob != "" {
			jobs[currentJob] = strings.Join(buf, "\n")
		}
		buf = nil
	}

	for _, raw := range lines {
		trimmed := strings.TrimSpace(raw)
		if trimmed == "" {
			if currentJob != "" {
				buf = append(buf, raw)
			}
			continue
		}
		indent := len(raw) - len(strings.TrimLeft(raw, " "))
		if indent == 0 {
			flush()
			currentJob = ""
			inJobs = strings.HasPrefix(trimmed, "jobs:")
			jobIndent = -1
			continue
		}
		if !inJobs {
			continue
		}
		if jobIndent == -1 {
			jobIndent = indent
		}
		if indent == jobIndent {
			flush()
			key, _, ok := splitYAMLKeyValue(trimmed)
			if ok {
				currentJob = key
				buf = append(buf, raw)
			} else {
				currentJob = ""
			}
			continue
		}
		if currentJob != "" {
			buf = append(buf, raw)
		}
	}
	flush()
	return jobs
}

func TestCIWorkflowParallelJobsCachingAndPins(t *testing.T) {
	t.Parallel()
	path := filepath.Join(repoRoot(t), ".github", "workflows", "ci.yml")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	src := string(data)

	// Every uses: action must be pinned to a full 40-char commit SHA with a version comment.
	pinRe := regexp.MustCompile(`^uses:\s+[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}\s+#\s+v[0-9]+\.[0-9]+`)
	usesCount := 0
	for i, raw := range strings.Split(strings.ReplaceAll(src, "\r\n", "\n"), "\n") {
		trimmed := strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(raw), "-"))
		if !strings.HasPrefix(trimmed, "uses:") {
			continue
		}
		usesCount++
		if !pinRe.MatchString(trimmed) {
			t.Errorf("ci.yml:%d: unpinned or uncommented action %q", i+1, trimmed)
		}
	}
	if usesCount == 0 {
		t.Fatalf("expected at least one uses: action in ci.yml")
	}

	jobs := parseWorkflowJobBlocks(src)
	for _, want := range []string{"lint", "go-tests", "cmake-tests", "zero-gpu-gates"} {
		if _, ok := jobs[want]; !ok {
			t.Fatalf("ci.yml missing required job %q", want)
		}
	}

	// Worker jobs must run in parallel (no needs: dependency between them).
	for _, worker := range []string{"lint", "go-tests", "cmake-tests"} {
		if strings.Contains(jobs[worker], "\n    needs:") {
			t.Errorf("worker job %q must not declare needs: so it runs in parallel", worker)
		}
	}

	// lint job: gofmt + make lint-sh only, no apt-get/cmake/tests.
	lintJob := jobs["lint"]
	for _, want := range []string{"gofmt -l .", "make lint-sh", "cache: false"} {
		if !strings.Contains(lintJob, want) {
			t.Errorf("lint job missing %q", want)
		}
	}
	for _, forbid := range []string{"apt-get", "cmake", "go test"} {
		if strings.Contains(lintJob, forbid) {
			t.Errorf("lint job must not run %q", forbid)
		}
	}

	// go-tests job: disabled setup-go cache, explicit ~/.cache/go-build cache, race tests + vet.
	goJob := jobs["go-tests"]
	for _, want := range []string{
		"cache: false",
		"actions/cache@",
		"path: ~/.cache/go-build",
		"hashFiles('go.mod', '**/*.go')",
		"restore-keys:",
		"go test -race -count=1 ./...",
		"go vet ./...",
	} {
		if !strings.Contains(goJob, want) {
			t.Errorf("go-tests job missing %q", want)
		}
	}

	// cmake-tests job: preinstall check before apt-get, ccache via actions/cache, CPU-only CMake + CTest.
	cmakeJob := jobs["cmake-tests"]
	for _, want := range []string{
		"command -v cmake",
		"command -v ninja",
		"command -v ccache",
		"actions/cache@",
		"path: ~/.cache/ccache",
		"-DT4X2_ENABLE_CUDA=OFF",
		"-DCMAKE_CXX_COMPILER_LAUNCHER=ccache",
		"ctest --test-dir t4x2-kaggle-engine/build --output-on-failure",
	} {
		if !strings.Contains(cmakeJob, want) {
			t.Errorf("cmake-tests job missing %q", want)
		}
	}

	// zero-gpu-gates aggregator job: depends on all 3 workers, runs always, fails if any != success.
	aggJob := jobs["zero-gpu-gates"]
	for _, want := range []string{
		"needs: [lint, go-tests, cmake-tests]",
		"if: always()",
		"needs.lint.result",
		"needs.go-tests.result",
		"needs.cmake-tests.result",
	} {
		if !strings.Contains(aggJob, want) {
			t.Errorf("zero-gpu-gates job missing %q", want)
		}
	}
}
