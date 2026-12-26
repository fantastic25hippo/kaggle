package tests

import (
	"os"
	"path/filepath"
	"testing"
)

// TestProfileScriptDeleted verifies legacy kaggle/profile.sh was deleted in PR 4
// and replaced by the Go stdlib internal/verify package.
func TestProfileScriptDeleted(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	legacy := filepath.Join(root, "kaggle", "profile.sh")
	if _, err := os.Stat(legacy); !os.IsNotExist(err) {
		t.Fatalf("legacy kaggle/profile.sh must be deleted in PR 4")
	}
	if _, err := os.Stat(filepath.Join(root, "internal", "verify", "runner.go")); err != nil {
		t.Fatalf("expected internal/verify/runner.go to exist: %v", err)
	}
}
