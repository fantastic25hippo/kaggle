package tests

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestPersistBuildDatasetScript(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	script := filepath.Join(root, "t4x2-kaggle-engine", "scripts", "persist_build_dataset.sh")
	harness := filepath.Join(root, "t4x2-kaggle-engine", "scripts", "test_persist_build_dataset.sh")

	if out, err := exec.Command("bash", "-n", script).CombinedOutput(); err != nil {
		t.Fatalf("bash -n %s failed: %v\n%s", script, err, out)
	}
	if out, err := exec.Command("bash", harness).CombinedOutput(); err != nil {
		t.Fatalf("shell harness %s failed: %v\n%s", harness, err, out)
	}
}

// setupPersistTestEnv installs a mock kaggle CLI. Mocks must follow the
// S4 fail-closed script protocol: first status is an explicit 404 (create
// path), polls reach "ready", files list the archive + SHA256SUMS.txt,
// and metadata writes isPrivate=true JSON into the -p directory.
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
	return runPersistScriptAttempts(t, buildDir, dataset, stageDir, mockBin, "5")
}

func runPersistScriptAttempts(t *testing.T, buildDir, dataset, stageDir, mockBin, attempts string) (string, error) {
	t.Helper()
	script := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "scripts", "persist_build_dataset.sh")
	cmd := exec.Command("bash", script, buildDir, dataset, stageDir)
	env := append([]string{}, os.Environ()...)
	for i, kv := range env {
		if strings.HasPrefix(kv, "PATH=") {
			env[i] = "PATH=" + mockBin + ":" + strings.TrimPrefix(kv, "PATH=")
		}
	}
	env = append(env, "T4X2_VERIFY_MAX_ATTEMPTS="+attempts, "T4X2_VERIFY_POLL_SECS=0")
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	return string(out), err
}

const persistMockCommon = `
if [ "$1" = "datasets" ] && [ "$2" = "metadata" ]; then
  mkdir -p "$5"
  printf '{"isPrivate": true}\n' > "$5/dataset-metadata.json"
  exit 0
fi
`

func TestPersistBuildDatasetVerification(t *testing.T) {
	t.Parallel()
	const dataset = "owner1/test-cache-slug"

	t.Run("ready_and_files_visible_succeeds", func(t *testing.T) {
		t.Parallel()
		counter := filepath.Join(t.TempDir(), "count")
		mock := `#!/usr/bin/env bash
if [ "$1" = "datasets" ] && [ "$2" = "status" ]; then
  n=0
  if [ -f "` + counter + `" ]; then n="$(cat "` + counter + `")"; fi
  n=$((n+1))
  echo "$n" > "` + counter + `"
  if [ "$n" -eq 1 ]; then echo "404 Client Error: Not Found" >&2; exit 1; fi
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
  echo "test-cache-slug.tar.gz 123"
  echo "SHA256SUMS.txt 64"
  exit 0
fi
` + persistMockCommon + "exit 0\n"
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
  if [ "$n" -eq 1 ]; then echo "404 Client Error: Not Found" >&2; exit 1; fi
  echo "403 Client Error: Forbidden for url: https://www.kaggle.com/api/v1/datasets/status" >&2
  exit 1
fi
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  echo "Dataset created"
  exit 0
fi
` + persistMockCommon + "exit 0\n"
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
  if [ "$n" -eq 1 ]; then echo "404 Client Error: Not Found" >&2; exit 1; fi
  echo "pending"
  exit 0
fi
exit 0
`
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScriptAttempts(t, buildDir, dataset, stageDir, mockBin, "2")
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
  if [ "$n" -eq 1 ]; then echo "404 Client Error: Not Found" >&2; exit 1; fi
  echo "ready"
  exit 0
fi
if [ "$1" = "datasets" ] && [ "$2" = "files" ]; then
  echo "403 - Forbidden" >&2
  exit 1
fi
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  echo "Dataset created"
  exit 0
fi
` + persistMockCommon + "exit 0\n"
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

	t.Run("status_http_403_triggers_cpu_mount_fallback_and_passes_on_sha_match", func(t *testing.T) {
		t.Parallel()
		counter := filepath.Join(t.TempDir(), "count")
		var stageDir string
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, "")
		archivePath := filepath.Join(stageDir, "test-cache-slug.tar.gz")
		mock := `#!/usr/bin/env bash
if [ "$1" = "datasets" ] && [ "$2" = "status" ]; then
  n=0
  if [ -f "` + counter + `" ]; then n="$(cat "` + counter + `")"; fi
  n=$((n+1))
  echo "$n" > "` + counter + `"
  if [ "$n" -eq 1 ]; then echo "404 Client Error: Not Found" >&2; exit 1; fi
  echo "403 Client Error: Forbidden for url: https://www.kaggle.com/api/v1/datasets/status" >&2
  exit 1
fi
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  echo "Dataset created"
  exit 0
fi
if [ "$1" = "kernels" ] && [ "$2" = "push" ]; then
  grep -Eq '"enable_gpu"[[:space:]]*:[[:space:]]*"false"' "$4/kernel-metadata.json" || exit 98
  echo "Kernel pushed"
  exit 0
fi
if [ "$1" = "kernels" ] && [ "$2" = "status" ]; then
  echo "owner1/t4x2-cpu-mount-verify has status \"complete\""
  exit 0
fi
if [ "$1" = "kernels" ] && [ "$2" = "output" ]; then
  mkdir -p "$5"
  sha="$(sha256sum "` + archivePath + `" | awk '{print $1}')"
  printf 'T4X2_CPU_MOUNT_OK path=/kaggle/input/datasets/owner1/test-cache-slug/test-cache-slug.tar.gz sha256=%s\n' "$sha" > "$5/cpu_mount_verify.txt"
  exit 0
fi
exit 0
`
		if err := os.WriteFile(filepath.Join(mockBin, "kaggle"), []byte(mock), 0o755); err != nil {
			t.Fatal(err)
		}
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err != nil {
			t.Fatalf("expected CPU mount fallback success, got err=%v\nout=%s", err, out)
		}
		if !strings.Contains(out, "verify_dataset_cpu_mount: OK") {
			t.Fatalf("expected CPU mount OK marker:\n%s", out)
		}
		if !strings.Contains(out, "persist_build_dataset: done dataset="+dataset) || !strings.Contains(out, "verify=cpu-mount") {
			t.Fatalf("expected done marker with verify=cpu-mount:\n%s", out)
		}
	})

	t.Run("status_http_403_cpu_mount_sha_mismatch_fails_closed", func(t *testing.T) {
		t.Parallel()
		counter := filepath.Join(t.TempDir(), "count")
		mock := `#!/usr/bin/env bash
if [ "$1" = "datasets" ] && [ "$2" = "status" ]; then
  n=0
  if [ -f "` + counter + `" ]; then n="$(cat "` + counter + `")"; fi
  n=$((n+1))
  echo "$n" > "` + counter + `"
  if [ "$n" -eq 1 ]; then echo "404 Client Error: Not Found" >&2; exit 1; fi
  echo "403 Client Error: Forbidden" >&2
  exit 1
fi
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  exit 0
fi
if [ "$1" = "kernels" ] && [ "$2" = "push" ]; then
  exit 0
fi
if [ "$1" = "kernels" ] && [ "$2" = "status" ]; then
  echo "complete"
  exit 0
fi
if [ "$1" = "kernels" ] && [ "$2" = "output" ]; then
  mkdir -p "$5"
  printf 'T4X2_CPU_MOUNT_OK path=/kaggle/input/datasets/owner1/test-cache-slug/test-cache-slug.tar.gz sha256=0000000000000000000000000000000000000000000000000000000000000000\n' > "$5/cpu_mount_verify.txt"
  exit 0
fi
exit 0
`
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err == nil {
			t.Fatalf("expected failure on CPU mount SHA-256 mismatch, got 0\nout=%s", out)
		}
		if strings.Contains(out, "persist_build_dataset: done") {
			t.Fatalf("must not print done on SHA-256 mismatch:\n%s", out)
		}
		if !strings.Contains(out, "SHA-256 mismatch") {
			t.Fatalf("expected SHA-256 mismatch diagnostic:\n%s", out)
		}
	})
}
