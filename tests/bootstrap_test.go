package tests

import (
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestBootstrapSupervisorReplaced verifies that legacy kaggle/bootstrap.sh was
// deleted in PR 3 and replaced by the embedded <= 300-line supervisor script.
func TestBootstrapSupervisorReplaced(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	legacy := filepath.Join(root, "kaggle", "bootstrap.sh")
	if _, err := os.Stat(legacy); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("legacy kaggle/bootstrap.sh must be deleted in PR 3")
	}

	sup := filepath.Join(root, "internal", "supervisor", "supervisor.sh")
	raw, err := os.ReadFile(sup)
	if err != nil {
		t.Fatalf("read %s: %v", sup, err)
	}
	src := string(raw)
	lines := strings.Count(strings.TrimRight(src, "\n"), "\n") + 1
	if lines > 285 {
		t.Fatalf("supervisor.sh has %d lines (max 285)", lines)
	}
	if out, err := exec.Command("bash", "-n", sup).CombinedOutput(); err != nil {
		t.Fatalf("bash -n %s failed: %v\n%s", sup, err, out)
	}
	for _, want := range []string{"flock", "boot.json", "dmon -s puctm", "ENGINE_ERR"} {
		if !strings.Contains(src, want) {
			t.Fatalf("supervisor.sh missing required contract %q", want)
		}
	}
	for _, banned := range []string{"clocks.current.mem\n", "clocks_throttle_reasons.", "raw.githubusercontent.com"} {
		if strings.Contains(src, banned) {
			t.Fatalf("supervisor.sh contains forbidden string %q", banned)
		}
	}
}

// TestTrackedShellScriptsSyntax verifies that every tracked *.sh script in the
// repository passes `bash -n` syntax validation.
func TestTrackedShellScriptsSyntax(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	cmd := exec.Command("git", "ls-files", "--", "*.sh")
	cmd.Dir = root
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("git ls-files *.sh: %v", err)
	}
	var scripts []string
	for _, line := range strings.Split(strings.ReplaceAll(string(out), "\r\n", "\n"), "\n") {
		if p := strings.TrimSpace(line); p != "" {
			scripts = append(scripts, p)
		}
	}
	if len(scripts) == 0 {
		t.Fatalf("git ls-files returned zero tracked .sh files")
	}
	for _, rel := range scripts {
		abs := filepath.Join(root, filepath.FromSlash(rel))
		if syntaxOut, err := exec.Command("bash", "-n", abs).CombinedOutput(); err != nil {
			t.Errorf("bash -n %s failed: %v\n%s", rel, err, syntaxOut)
		}
	}
}
