package tests

import (
	"bytes"
	"fmt"
	"io/fs"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"sync"
	"testing"
)

var (
	sharedKgrunOnce sync.Once
	sharedKgrunPath string
	sharedKgrunDir  string
	sharedKgrunErr  error
)

func TestMain(m *testing.M) {
	stateDir, err := os.MkdirTemp("", "kgrun-test-state-")
	if err != nil {
		fmt.Fprintf(os.Stderr, "create kgrun test state dir: %v\n", err)
		os.Exit(1)
	}
	_ = os.Setenv("XDG_STATE_HOME", stateDir)
	_ = os.Setenv("KGRUN_RUNS_DIR", filepath.Join(stateDir, "runs"))

	code := m.Run()
	if sharedKgrunDir != "" {
		_ = os.RemoveAll(sharedKgrunDir)
	}
	_ = os.RemoveAll(stateDir)
	os.Exit(code)
}

// sharedKgrunBin compiles cmd/kgrun exactly once per go test run and returns
// the cached binary path. Tests must not mutate the shared binary.
func sharedKgrunBin(t *testing.T) string {
	t.Helper()
	sharedKgrunOnce.Do(func() {
		root, err := findRepoRoot()
		if err != nil {
			sharedKgrunErr = err
			return
		}
		dir, err := os.MkdirTemp("", "kgrun-test-bin-")
		if err != nil {
			sharedKgrunErr = fmt.Errorf("create kgrun build dir: %w", err)
			return
		}
		sharedKgrunDir = dir
		bin := filepath.Join(dir, "kgrun")
		cmd := exec.Command("go", "build", "-o", bin, "./cmd/kgrun")
		cmd.Dir = root
		if out, err := cmd.CombinedOutput(); err != nil {
			sharedKgrunErr = fmt.Errorf("build kgrun: %v\n%s", err, out)
			return
		}
		sharedKgrunPath = bin
	})
	if sharedKgrunErr != nil {
		t.Fatalf("%v", sharedKgrunErr)
	}
	return sharedKgrunPath
}

func findRepoRoot() (string, error) {
	dir, err := os.Getwd()
	if err != nil {
		return "", fmt.Errorf("getwd: %w", err)
	}
	for {
		if _, err := os.Stat(filepath.Join(dir, "go.mod")); err == nil {
			return dir, nil
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return "", fmt.Errorf("could not locate go.mod from %s", dir)
		}
		dir = parent
	}
}

type lintPattern struct {
	re      *regexp.Regexp
	ci      bool
	needles [][]byte
}

func (p lintPattern) mayMatch(data, lower []byte) bool {
	hay := data
	if p.ci {
		hay = lower
	}
	for _, n := range p.needles {
		if bytes.Contains(hay, n) {
			return true
		}
	}
	return false
}

func firstLintPatternMatch(data []byte, patterns []lintPattern) (string, string) {
	lower := bytes.ToLower(data)
	for _, p := range patterns {
		if !p.mayMatch(data, lower) {
			continue
		}
		if loc := p.re.Find(data); loc != nil {
			return string(loc), p.re.String()
		}
	}
	return "", ""
}

var (
	trackedFilesMu    sync.Mutex
	trackedFilesCache = map[string][]string{}
)

func trackedFiles(t *testing.T, root string) []string {
	t.Helper()
	trackedFilesMu.Lock()
	if cached, ok := trackedFilesCache[root]; ok {
		trackedFilesMu.Unlock()
		return cached
	}
	trackedFilesMu.Unlock()
	files := loadTrackedFiles(t, root)
	trackedFilesMu.Lock()
	trackedFilesCache[root] = files
	trackedFilesMu.Unlock()
	return files
}

func loadTrackedFiles(t *testing.T, root string) []string {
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
