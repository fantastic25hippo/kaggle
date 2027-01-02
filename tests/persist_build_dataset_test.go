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
}

func runPersistScriptWithEnv(t *testing.T, args []string, mockBin string, extraEnv map[string]string, unsetKeys ...string) (string, error) {
	t.Helper()
	script := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "scripts", "persist_build_dataset.sh")
	cmdArgs := append([]string{script}, args...)
	cmd := exec.Command("bash", cmdArgs...)
	skip := make(map[string]bool, len(unsetKeys)+len(extraEnv))
	for _, k := range unsetKeys {
		skip[k] = true
	}
	for k := range extraEnv {
		skip[k] = true
	}
	var env []string
	for _, kv := range os.Environ() {
		key, _, _ := strings.Cut(kv, "=")
		if skip[key] {
			continue
		}
		if key == "PATH" {
			env = append(env, "PATH="+mockBin+":"+strings.TrimPrefix(kv, "PATH="))
			continue
		}
		env = append(env, kv)
	}
	for k, v := range extraEnv {
		env = append(env, k+"="+v)
	}
	env = append(env, "T4X2_VERIFY_MAX_ATTEMPTS=3", "T4X2_VERIFY_POLL_SECS=0")
	cmd.Env = env
	out, err := cmd.CombinedOutput()
	return string(out), err
}

func TestPersistBuildDatasetStagingDir(t *testing.T) {
	t.Parallel()
	const dataset = "owner1/test-cache-slug"

	t.Run("default_stage_uses_private_mktemp_and_cleans_up", func(t *testing.T) {
		t.Parallel()
		tmp := t.TempDir()
		customTmp := filepath.Join(tmp, "tmpdir")
		if err := os.MkdirAll(customTmp, 0o755); err != nil {
			t.Fatal(err)
		}
		counter := filepath.Join(tmp, "count")
		permsFile := filepath.Join(tmp, "stage_perms")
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
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  stat -c %a "$4" > "` + permsFile + `"
  echo "Dataset created"
  exit 0
fi
if [ "$1" = "datasets" ] && [ "$2" = "files" ]; then
  echo "test-cache-slug.tar.gz 123"
  echo "SHA256SUMS.txt 64"
  exit 0
fi
` + persistMockCommon + "exit 0\n"
		buildDir, _, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScriptWithEnv(
			t,
			[]string{buildDir, dataset},
			mockBin,
			map[string]string{"TMPDIR": customTmp},
			"T4X2_STAGE_DIR",
		)
		if err != nil {
			t.Fatalf("expected success with default stage dir, got err=%v\nout=%s", err, out)
		}
		if !strings.Contains(out, "persist_build_dataset: done dataset="+dataset) {
			t.Fatalf("missing done line:\n%s", out)
		}
		if _, err := os.Lstat("/tmp/t4x2-dataset-stage"); !os.IsNotExist(err) {
			t.Fatalf("/tmp/t4x2-dataset-stage must not be created (lstat err=%v)", err)
		}
		var stageUsed string
		for _, line := range strings.Split(out, "\n") {
			if idx := strings.Index(line, " stage="); idx >= 0 {
				stageUsed = strings.TrimSpace(line[idx+len(" stage="):])
				break
			}
		}
		if !strings.HasPrefix(stageUsed, filepath.Join(customTmp, "t4x2-dataset-stage.")) {
			t.Fatalf("expected stage dir under %s/t4x2-dataset-stage.*, got %q\nout=%s", customTmp, stageUsed, out)
		}
		if _, err := os.Lstat(stageUsed); !os.IsNotExist(err) {
			t.Fatalf("auto-created stage dir %q was not cleaned up (lstat err=%v)", stageUsed, err)
		}
		permsBytes, err := os.ReadFile(permsFile)
		if err != nil {
			t.Fatalf("read recorded stage perms: %v", err)
		}
		if got := strings.TrimSpace(string(permsBytes)); got != "700" {
			t.Fatalf("expected auto-created stage dir mode 700, got %q", got)
		}
	})

	t.Run("symlink_explicit_stage_dir_fails_closed", func(t *testing.T) {
		t.Parallel()
		mock := "#!/usr/bin/env bash\nexit 0\n"
		buildDir, _, mockBin := setupPersistTestEnv(t, mock)
		tmp := t.TempDir()
		targetDir := filepath.Join(tmp, "target")
		if err := os.MkdirAll(targetDir, 0o755); err != nil {
			t.Fatal(err)
		}
		canaryPath := filepath.Join(targetDir, "canary.txt")
		if err := os.WriteFile(canaryPath, []byte("UNTOUCHED_CANARY\n"), 0o600); err != nil {
			t.Fatal(err)
		}
		symlinkStage := filepath.Join(tmp, "stage-link")
		if err := os.Symlink(targetDir, symlinkStage); err != nil {
			t.Fatal(err)
		}

		for _, tc := range []struct {
			name     string
			args     []string
			extraEnv map[string]string
		}{
			{
				name: "positional_arg",
				args: []string{buildDir, dataset, symlinkStage},
			},
			{
				name: "positional_arg_trailing_slash",
				args: []string{buildDir, dataset, symlinkStage + "/"},
			},
			{
				name:     "env_var",
				args:     []string{buildDir, dataset},
				extraEnv: map[string]string{"T4X2_STAGE_DIR": symlinkStage},
			},
		} {
			out, err := runPersistScriptWithEnv(t, tc.args, mockBin, tc.extraEnv, "T4X2_STAGE_DIR")
			if err == nil {
				t.Fatalf("%s: expected non-zero exit for symlinked stage dir, got 0\nout=%s", tc.name, out)
			}
			if strings.Contains(out, "persist_build_dataset: done") {
				t.Fatalf("%s: must not print done on symlinked stage dir:\n%s", tc.name, out)
			}
			if !strings.Contains(out, "symlink") {
				t.Fatalf("%s: expected symlink diagnostic:\n%s", tc.name, out)
			}
			gotCanary, readErr := os.ReadFile(canaryPath)
			if readErr != nil || string(gotCanary) != "UNTOUCHED_CANARY\n" {
				t.Fatalf("%s: canary file modified or missing: err=%v content=%q", tc.name, readErr, string(gotCanary))
			}
		}
	})

	t.Run("explicit_stage_dir_preserved_with_0700", func(t *testing.T) {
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
if [ "$1" = "datasets" ] && [ "$2" = "create" ]; then
  exit 0
fi
if [ "$1" = "datasets" ] && [ "$2" = "files" ]; then
  echo "test-cache-slug.tar.gz 123"
  echo "SHA256SUMS.txt 64"
  exit 0
fi
` + persistMockCommon + "exit 0\n"
		buildDir, stageDir, mockBin := setupPersistTestEnv(t, mock)
		out, err := runPersistScript(t, buildDir, dataset, stageDir, mockBin)
		if err != nil {
			t.Fatalf("expected success with explicit stage dir, got err=%v\nout=%s", err, out)
		}
		info, err := os.Lstat(stageDir)
		if err != nil {
			t.Fatalf("explicit stage dir should be preserved after exit: %v", err)
		}
		if info.Mode().Perm() != 0o700 {
			t.Fatalf("expected explicit stage dir mode 0700, got %04o", info.Mode().Perm())
		}
	})
}
