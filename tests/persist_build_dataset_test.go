package tests

import (
	"os/exec"
	"path/filepath"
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
