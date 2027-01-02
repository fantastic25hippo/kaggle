package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

var testMainStateDir string

func TestMain(m *testing.M) {
	stateDir, err := os.MkdirTemp("", "kgrun-cmd-test-state-")
	if err != nil {
		fmt.Fprintf(os.Stderr, "create kgrun cmd test state dir: %v\n", err)
		os.Exit(1)
	}
	runtimeDir := filepath.Join(stateDir, "runtime")
	if err := os.MkdirAll(runtimeDir, 0o700); err != nil {
		fmt.Fprintf(os.Stderr, "create kgrun cmd test runtime dir: %v\n", err)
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
