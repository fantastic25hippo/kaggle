package tests

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func runGit(t *testing.T, dir string, args ...string) string {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("git %s failed: %v\n%s", strings.Join(args, " "), err, out)
	}
	return string(out)
}

func writeHookTestFile(t *testing.T, path, content string, mode os.FileMode) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", filepath.Dir(path), err)
	}
	if err := os.WriteFile(path, []byte(content), mode); err != nil {
		t.Fatalf("write %s: %v", path, err)
	}
}

func initHookTestRepo(t *testing.T, hookBytes []byte) string {
	t.Helper()
	dir := t.TempDir()
	runGit(t, dir, "init")
	runGit(t, dir, "config", "user.name", "Test User")
	runGit(t, dir, "config", "user.email", "test@example.com")
	writeHookTestFile(t, filepath.Join(dir, ".githooks", "pre-commit"), string(hookBytes), 0o755)
	writeHookTestFile(t, filepath.Join(dir, "existing.sh"), "#!/usr/bin/env bash\nset -euo pipefail\necho \"existing\"\n", 0o755)
	runGit(t, dir, "add", ".githooks/pre-commit", "existing.sh")
	runGit(t, dir, "commit", "-m", "initial")
	return dir
}

// buildPathWithoutShellcheck creates a temporary bin directory with symlinks to
// the minimal tools needed by .githooks/pre-commit, intentionally omitting shellcheck.
func buildPathWithoutShellcheck(t *testing.T) string {
	t.Helper()
	binDir := t.TempDir()
	for _, tool := range []string{"git", "sh", "bash"} {
		p, err := exec.LookPath(tool)
		if err != nil {
			t.Fatalf("LookPath(%s): %v", tool, err)
		}
		if err := os.Symlink(p, filepath.Join(binDir, tool)); err != nil {
			t.Fatalf("symlink %s: %v", tool, err)
		}
	}
	return binDir
}

func runHookCmd(hookPath, repoDir, overridePath string) ([]byte, error) {
	cmd := exec.Command(hookPath)
	cmd.Dir = repoDir
	if overridePath != "" {
		cmd.Env = append(os.Environ(), "PATH="+overridePath)
	}
	return cmd.CombinedOutput()
}

func TestPreCommitHookSyntaxAndShellcheck(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	hookPath := filepath.Join(root, ".githooks", "pre-commit")

	if out, err := exec.Command("sh", "-n", hookPath).CombinedOutput(); err != nil {
		t.Fatalf("sh -n .githooks/pre-commit failed: %v\n%s", err, out)
	}
	if _, err := exec.LookPath("shellcheck"); err == nil {
		if out, err := exec.Command("shellcheck", hookPath).CombinedOutput(); err != nil {
			t.Fatalf("shellcheck .githooks/pre-commit failed: %v\n%s", err, out)
		}
	}
}

func TestPreCommitHookStagedShellLinting(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	realHookPath := filepath.Join(root, ".githooks", "pre-commit")
	hookBytes, err := os.ReadFile(realHookPath)
	if err != nil {
		t.Fatalf("read %s: %v", realHookPath, err)
	}
	hasShellcheck := false
	if _, err := exec.LookPath("shellcheck"); err == nil {
		hasShellcheck = true
	}

	t.Run("rejects_broken_staged_sh_without_go", func(t *testing.T) {
		t.Parallel()
		if !hasShellcheck {
			t.Skip("shellcheck not installed")
		}
		dir := initHookTestRepo(t, hookBytes)
		writeHookTestFile(t, filepath.Join(dir, "broken.sh"), "#!/usr/bin/env bash\nif [\n", 0o755)
		runGit(t, dir, "add", "broken.sh")

		out, err := runHookCmd(realHookPath, dir, "")
		if err == nil {
			t.Fatalf("expected pre-commit to reject broken staged .sh file, got exit 0:\n%s", out)
		}
	})

	t.Run("rejects_shellcheck_violation_in_staged_sh", func(t *testing.T) {
		t.Parallel()
		if !hasShellcheck {
			t.Skip("shellcheck not installed")
		}
		dir := initHookTestRepo(t, hookBytes)
		writeHookTestFile(t, filepath.Join(dir, "warn.sh"), "#!/usr/bin/env bash\nunused_var=1\necho $1\n", 0o755)
		runGit(t, dir, "add", "warn.sh")

		out, err := runHookCmd(realHookPath, dir, "")
		if err == nil {
			t.Fatalf("expected pre-commit to reject shellcheck violation, got exit 0:\n%s", out)
		}
		if !strings.Contains(string(out), "SC2034") && !strings.Contains(string(out), "SC2086") {
			t.Fatalf("expected shellcheck diagnostic in output, got:\n%s", out)
		}
	})

	t.Run("rejects_broken_staged_pre_commit_hook_without_go", func(t *testing.T) {
		t.Parallel()
		if !hasShellcheck {
			t.Skip("shellcheck not installed")
		}
		dir := initHookTestRepo(t, hookBytes)
		writeHookTestFile(t, filepath.Join(dir, ".githooks", "pre-commit"), "#!/bin/sh\nif [\n", 0o755)
		runGit(t, dir, "add", ".githooks/pre-commit")

		out, err := runHookCmd(realHookPath, dir, "")
		if err == nil {
			t.Fatalf("expected pre-commit to reject broken staged .githooks/pre-commit, got exit 0:\n%s", out)
		}
	})

	t.Run("fails_when_shellcheck_is_absent", func(t *testing.T) {
		t.Parallel()
		dir := initHookTestRepo(t, hookBytes)
		writeHookTestFile(t, filepath.Join(dir, "valid.sh"), "#!/usr/bin/env bash\nset -euo pipefail\necho \"ok\"\n", 0o755)
		runGit(t, dir, "add", "valid.sh")

		noSCPath := buildPathWithoutShellcheck(t)
		out, err := runHookCmd(realHookPath, dir, noSCPath)
		if err == nil {
			t.Fatalf("expected pre-commit to fail when shellcheck is absent, got exit 0:\n%s", out)
		}
		if !strings.Contains(string(out), "shellcheck not found in PATH") {
			t.Fatalf("expected missing-shellcheck install hint, got:\n%s", out)
		}
	})

	t.Run("accepts_valid_staged_sh_and_hook", func(t *testing.T) {
		t.Parallel()
		if !hasShellcheck {
			t.Skip("shellcheck not installed")
		}
		dir := initHookTestRepo(t, hookBytes)
		writeHookTestFile(t, filepath.Join(dir, "valid.sh"), "#!/usr/bin/env bash\nset -euo pipefail\necho \"ok\"\n", 0o755)
		writeHookTestFile(t, filepath.Join(dir, ".githooks", "post-checkout"), "#!/bin/sh\nset -eu\nprintf '%s\\n' \"ok\"\n", 0o755)
		runGit(t, dir, "add", "valid.sh", ".githooks/post-checkout")

		out, err := runHookCmd(realHookPath, dir, "")
		if err != nil {
			t.Fatalf("expected pre-commit to accept valid staged shell files, got %v:\n%s", err, out)
		}
	})

	t.Run("accepts_deleted_staged_sh", func(t *testing.T) {
		t.Parallel()
		dir := initHookTestRepo(t, hookBytes)
		runGit(t, dir, "rm", "existing.sh")

		noSCPath := buildPathWithoutShellcheck(t)
		out, err := runHookCmd(realHookPath, dir, noSCPath)
		if err != nil {
			t.Fatalf("expected pre-commit to accept deleted staged .sh file, got %v:\n%s", err, out)
		}
	})
}

func TestMakeLintShCoversPreCommitHook(t *testing.T) {
	t.Parallel()
	if _, err := exec.LookPath("shellcheck"); err != nil {
		t.Skip("shellcheck not installed")
	}
	root := repoRoot(t)

	// Positive control: `make lint-sh` passes on the real repository.
	cmd := exec.Command("make", "lint-sh")
	cmd.Dir = root
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("make lint-sh failed on repo: %v\n%s", err, out)
	}

	// Negative control: `make lint-sh` must fail when tracked .githooks/pre-commit is broken.
	makefileBytes, err := os.ReadFile(filepath.Join(root, "Makefile"))
	if err != nil {
		t.Fatalf("read Makefile: %v", err)
	}
	dir := t.TempDir()
	runGit(t, dir, "init")
	runGit(t, dir, "config", "user.name", "Test User")
	runGit(t, dir, "config", "user.email", "test@example.com")
	writeHookTestFile(t, filepath.Join(dir, "Makefile"), string(makefileBytes), 0o644)
	writeHookTestFile(t, filepath.Join(dir, "ok.sh"), "#!/usr/bin/env bash\nset -euo pipefail\necho \"ok\"\n", 0o755)
	writeHookTestFile(t, filepath.Join(dir, ".githooks", "pre-commit"), "#!/bin/sh\nif [\n", 0o755)
	runGit(t, dir, "add", "Makefile", "ok.sh", ".githooks/pre-commit")
	runGit(t, dir, "commit", "-m", "add broken hook")

	badCmd := exec.Command("make", "lint-sh")
	badCmd.Dir = dir
	if out, err := badCmd.CombinedOutput(); err == nil {
		t.Fatalf("expected make lint-sh to fail on broken .githooks/pre-commit, got exit 0:\n%s", out)
	}
}
