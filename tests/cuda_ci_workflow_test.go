package tests

import (
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
)

func TestCUDACompileCheckCIWorkflowAndScript(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)

	ciBytes, err := os.ReadFile(filepath.Join(root, ".github", "workflows", "ci.yml"))
	if err != nil {
		t.Fatalf("read ci.yml: %v", err)
	}
	ci := string(ciBytes)

	requiredCI := []string{
		"cuda-compile-check:",
		"runs-on: ubuntu-latest",
		"timeout-minutes:",
		"configs/engines/llamacpp-t4-7635c1fd.json",
		"actions/cache@v4",
		"cuda-nvcc-",
		"cuda-cudart-dev-",
		"t4x2-kaggle-engine/scripts/ci_cuda_compile_check.sh",
	}
	for _, needle := range requiredCI {
		if !strings.Contains(ci, needle) {
			t.Errorf(".github/workflows/ci.yml missing required cuda-compile-check token %q", needle)
		}
	}

	scriptPath := filepath.Join(root, "t4x2-kaggle-engine", "scripts", "ci_cuda_compile_check.sh")
	if out, err := exec.Command("bash", "-n", scriptPath).CombinedOutput(); err != nil {
		t.Fatalf("bash -n %s failed: %v\n%s", scriptPath, err, out)
	}

	scriptBytes, err := os.ReadFile(scriptPath)
	if err != nil {
		t.Fatalf("read %s: %v", scriptPath, err)
	}
	script := string(scriptBytes)

	requiredScript := []string{
		"ggml_t4x2_hooks.patch",
		"t4x2_traps_a1_c.patch",
		"t4x2_tp_moe_cache.patch",
		"-DGGML_CUDA=ON",
		"-DCMAKE_CUDA_ARCHITECTURES=75",
		"-DGGML_NATIVE=OFF",
		"CUDA_PATH",
		"CUDAToolkit_ROOT",
		"CPATH",
		"-DCMAKE_CUDA_COMPILER=",
	}
	for _, needle := range requiredScript {
		if !strings.Contains(script, needle) {
			t.Errorf("ci_cuda_compile_check.sh missing required token %q", needle)
		}
	}

	// Verify dependency patch order: hooks -> traps_a1_c -> tp_moe_cache.
	iHooks := strings.Index(script, "ggml_t4x2_hooks.patch")
	iTraps := strings.Index(script, "t4x2_traps_a1_c.patch")
	iTP := strings.Index(script, "t4x2_tp_moe_cache.patch")
	if !(iHooks >= 0 && iHooks < iTraps && iTraps < iTP) {
		t.Fatalf("patches must be applied in order hooks (%d) < traps_a1_c (%d) < tp_moe_cache (%d)", iHooks, iTraps, iTP)
	}
}
