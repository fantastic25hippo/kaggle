package tests

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

var (
	sharedKgrunOnce  sync.Once
	sharedKgrunPath  string
	sharedKgrunDir   string
	sharedKgrunErr   error
	testMainStateDir string
)

func TestMain(m *testing.M) {
	stateDir, err := os.MkdirTemp("", "kgrun-test-state-")
	if err != nil {
		fmt.Fprintf(os.Stderr, "create kgrun test state dir: %v\n", err)
		os.Exit(1)
	}
	runtimeDir := filepath.Join(stateDir, "runtime")
	if err := os.MkdirAll(runtimeDir, 0o700); err != nil {
		fmt.Fprintf(os.Stderr, "create kgrun test runtime dir: %v\n", err)
		_ = os.RemoveAll(stateDir)
		os.Exit(1)
	}
	testMainStateDir = stateDir
	_ = os.Setenv("XDG_STATE_HOME", stateDir)
	_ = os.Setenv("KGRUN_RUNS_DIR", filepath.Join(stateDir, "runs"))
	_ = os.Setenv("XDG_RUNTIME_DIR", runtimeDir)
	_ = os.Setenv("KGRUN_URL_FILE", filepath.Join(runtimeDir, "kgrun.url"))
	_ = os.Unsetenv("KAGGLE_JUPYTER_URL")

	code := m.Run()
	if sharedKgrunDir != "" {
		_ = os.RemoveAll(sharedKgrunDir)
	}
	_ = os.RemoveAll(stateDir)
	os.Exit(code)
}

func TestTestMainRuntimeIsolation(t *testing.T) {
	if testMainStateDir == "" {
		t.Fatal("TestMain did not initialize isolated state dir")
	}
	for _, key := range []string{"XDG_STATE_HOME", "KGRUN_RUNS_DIR", "XDG_RUNTIME_DIR", "KGRUN_URL_FILE"} {
		val := os.Getenv(key)
		if !strings.HasPrefix(val, testMainStateDir) {
			t.Errorf("%s=%q is not isolated under %q", key, val, testMainStateDir)
		}
	}
	if val, ok := os.LookupEnv("KAGGLE_JUPYTER_URL"); ok {
		t.Errorf("KAGGLE_JUPYTER_URL=%q should be unset by TestMain", val)
	}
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
