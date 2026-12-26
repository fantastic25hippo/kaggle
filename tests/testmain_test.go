package tests

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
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
