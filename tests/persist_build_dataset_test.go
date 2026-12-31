package tests

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func setupPersistTestEnv(t *testing.T, kaggleScript string) (buildDir, stageDir, mockBin string) {
	t.Helper()
	tmp := t.TempDir()
	buildDir = filepath.Join(tmp, "build")
	stageDir = filepath.Join(tmp, "stage")
	mockBin = filepath.Join(tmp, "bin")
	if err := os.MkdirAll(filepath.Join(buildDir, "bin"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(mockBin, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(buildDir, "bin", "llama-server"), []byte("#!/bin/sh\nexit 0\n"), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(mockBin, "kaggle"), []byte(kaggleScript), 0o755); err != nil {
		t.Fatal(err)
	}
	return buildDir, stageDir, mockBin
}

func runPersistScript(t *testing.T, buildDir, dataset, stageDir, mockBin string) (string, error) {
	t.Helper()
	script := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "scripts", "persist_build_dataset.sh")
	cmd := exec.Command("bash", script, buildDir, dataset, stageDir)
	env := append([]string{}, os.Environ()...)
	for i, kv := range env {
		if strings.HasPrefix(kv, "PATH=") {
			env[i] = "PATH=" + mockBin + ":" + strings.TrimPrefix(kv, "PATH=")
		}
	}
	env = append(env, "T4X2_VERIFY_TIMEOUT_SEC=1", "T4X2_VERIFY_POLL_SEC=0")
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestPersistBuildDatasetVerification(t *testing.T) {
	t.Parallel()
	const dataset = "owner1/test-cache-slug"

	t.Run("ready_and_files_visible_succeeds", func(t *testing.T) {
		t.Parallel()
		counter := filepath.Join(t.TempDir(), "count")
		mock := `#!/usr/bin/env bash
set -e
if [ "$1" = "datasets" ] && [ "$2" = "status" ]; then
  n=0
  if [ -f "` + counter + `" ]; then n="$(cat "` + counter + `")"; fi
  n=$((n+1))
  echo "$n" > "` + counter + `"
  if [ "$n" -eq 1 ]; then exit 1; fi
  if [ "$n" -eq 2 ]; then echo "pending"; exit 0; fi
  echo "ready"
  exit 0
fi
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  echo "Dataset created"
  exit 0
fi
if [ "$1" = "datasets" ] && [ "$2" = "files" ]; then
  echo "name size"
  echo "test-cache-slug.tar.zst 123"
  echo "test-cache-slug.tar.gz 123"
  exit 0
fi
exit 0
`
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err != nil {
			t.Fatalf("expected success, got err=%v\nout=%s", err, out)
		}
		if !strings.Contains(out, "persist_build_dataset: done dataset="+dataset) {
			t.Fatalf("missing done line:\n%s", out)
		}
	})

	t.Run("status_http_403_fails_closed", func(t *testing.T) {
		t.Parallel()
		counter := filepath.Join(t.TempDir(), "count")
		mock := `#!/usr/bin/env bash
if [ "$1" = "datasets" ] && [ "$2" = "status" ]; then
  n=0
  if [ -f "` + counter + `" ]; then n="$(cat "` + counter + `")"; fi
  n=$((n+1))
  echo "$n" > "` + counter + `"
  if [ "$n" -eq 1 ]; then exit 1; fi
  echo "403 Client Error: Forbidden for url: https://www.kaggle.com/api/v1/datasets/status" >&2
  exit 1
fi
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  echo "Dataset created"
  exit 0
fi
exit 0
`
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err == nil {
			t.Fatalf("expected non-zero exit on HTTP 403, got 0\nout=%s", out)
		}
		if strings.Contains(out, "persist_build_dataset: done") {
			t.Fatalf("must not print done on HTTP 403:\n%s", out)
		}
		if !strings.Contains(out, "HTTP 403") {
			t.Fatalf("expected HTTP 403 diagnostic:\n%s", out)
		}
	})

	t.Run("status_timeout_fails_closed", func(t *testing.T) {
		t.Parallel()
		counter := filepath.Join(t.TempDir(), "count")
		mock := `#!/usr/bin/env bash
if [ "$1" = "datasets" ] && [ "$2" = "status" ]; then
  n=0
  if [ -f "` + counter + `" ]; then n="$(cat "` + counter + `")"; fi
  n=$((n+1))
  echo "$n" > "` + counter + `"
  if [ "$n" -eq 1 ]; then exit 1; fi
  echo "pending"
  exit 0
fi
exit 0
`
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err == nil {
			t.Fatalf("expected timeout failure, got 0\nout=%s", out)
		}
		if strings.Contains(out, "persist_build_dataset: done") {
			t.Fatalf("must not print done on timeout:\n%s", out)
		}
		if !strings.Contains(out, "timed out") {
			t.Fatalf("expected timeout diagnostic:\n%s", out)
		}
	})

	t.Run("files_http_403_fails_closed", func(t *testing.T) {
		t.Parallel()
		counter := filepath.Join(t.TempDir(), "count")
		mock := `#!/usr/bin/env bash
if [ "$1" = "datasets" ] && [ "$2" = "status" ]; then
  n=0
  if [ -f "` + counter + `" ]; then n="$(cat "` + counter + `")"; fi
  n=$((n+1))
  echo "$n" > "` + counter + `"
  if [ "$n" -eq 1 ]; then exit 1; fi
  echo "ready"
  exit 0
fi
if [ "$1" = "datasets" ] && [ "$2" = "files" ]; then
  echo "403 - Forbidden" >&2
  exit 1
fi
exit 0
`
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err == nil {
			t.Fatalf("expected failure on files HTTP 403, got 0\nout=%s", out)
		}
		if strings.Contains(out, "persist_build_dataset: done") {
			t.Fatalf("must not print done on files HTTP 403:\n%s", out)
		}
		if !strings.Contains(out, "HTTP 403") {
			t.Fatalf("expected HTTP 403 diagnostic:\n%s", out)
		}
	})
}
