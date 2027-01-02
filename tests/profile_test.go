package tests

import (
	"errors"
	"os"
	"path/filepath"
	"testing"
)

// TestProfileScriptDeleted verifies legacy kaggle/profile.sh was deleted in PR 4
// and replaced by the Go stdlib internal/qualify package.
func TestProfileScriptDeleted(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	legacy := filepath.Join(root, "kaggle", "profile.sh")
	if _, err := os.Stat(legacy); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("legacy kaggle/profile.sh must be deleted in PR 4")
	}
	if _, err := os.Stat(filepath.Join(root, "internal", "qualify", "runner.go")); err != nil {
		t.Fatalf("expected internal/qualify/runner.go to exist: %v", err)
	}
}
