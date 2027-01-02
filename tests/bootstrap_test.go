package tests

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

// TestBootstrapSupervisorReplaced verifies that legacy kaggle/bootstrap.sh and
// internal/supervisor/supervisor.sh are deleted and replaced by kgrun-vm.
func TestBootstrapSupervisorReplaced(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	for _, legacy := range []string{
		filepath.Join(root, "kaggle", "bootstrap.sh"),
		filepath.Join(root, "internal", "supervisor", "supervisor.sh"),
	} {
		if _, err := os.Stat(legacy); !os.IsNotExist(err) {
			t.Fatalf("legacy %s must be deleted", legacy)
		}
	}

	vmStart := filepath.Join(root, "cmd", "kgrun-vm", "supervise_start.go")
	raw, err := os.ReadFile(vmStart)
	if err != nil {
		t.Fatalf("read %s: %v", vmStart, err)
	}
	src := string(raw)
	for _, want := range []string{"boot.json", "dmon", "puctm", "engine.stderr.log"} {
		if !strings.Contains(src, want) {
			t.Fatalf("cmd/kgrun-vm/supervise_start.go missing required contract %q", want)
		}
	}
	for _, banned := range []string{"clocks.current.mem\n", "clocks_throttle_reasons.", "raw.githubusercontent.com"} {
		if strings.Contains(src, banned) {
			t.Fatalf("cmd/kgrun-vm/supervise_start.go contains forbidden string %q", banned)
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
