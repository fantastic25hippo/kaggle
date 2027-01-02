package tests

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

// TestSM75CollectivesAndColdPassFusionPatch locks in the two prefill collective
// invariants in t4x2_tp_moe_cache.patch:
//  1. Compute-capability guard (fast_bf16_hardware_available / cc < 800) disables
//     ncclBfloat16 and internal BF16 round-trip collectives on sm_75, selecting
//     native FP32 (or opt-in FP16 via T4X2_NCCL_F16_AR=1).
//  2. build_experts_impl expands out = ggml_add(ctx, out, part) immediately via
//     ggml_build_forward_expand(g.gf, out) so META chain-fusing fuses all cold
//     passes into one layer AllReduce while preserving n_tokens == 1 decode and
//     T4X2_OBS_MOE counters.
func TestSM75CollectivesAndColdPassFusionPatch(t *testing.T) {
	t.Parallel()
	root := repoRoot(t)
	patchPath := filepath.Join(root, "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")
	raw, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read patch: %v", err)
	}
	patch := string(raw)

	// 1. Verify NCCL collective path guards against ncclBfloat16 on cc < 800.
	ncclIdx := strings.Index(patch, "diff --git a/ggml/src/ggml-cuda/ggml-cuda.cu b/ggml/src/ggml-cuda/ggml-cuda.cu")
	if ncclIdx < 0 {
		t.Fatalf("t4x2_tp_moe_cache.patch missing ggml-cuda.cu hunk for sm_75 collective guard")
	}
	ncclSection := patch[ncclIdx:]
	if nextDiff := strings.Index(ncclSection[1:], "\ndiff --git "); nextDiff > 0 {
		ncclSection = ncclSection[:nextDiff+1]
	}
	for _, want := range []string{
		"fast_bf16_hardware_available(cc)",
		"bf16_allreduce_supported",
		"(!bf16_allreduce_supported && !use_fp16_ar)",
		"ncclHalf",
		"T4X2_NCCL_F16_AR",
	} {
		if !strings.Contains(ncclSection, want) {
			t.Errorf("ggml-cuda.cu patch hunk missing %q", want)
		}
	}

	// 2. Verify internal AllReduce path also disables BF16 round-trip on cc < 800.
	arIdx := strings.Index(patch, "diff --git a/ggml/src/ggml-cuda/allreduce.cu b/ggml/src/ggml-cuda/allreduce.cu")
	if arIdx < 0 {
		t.Fatalf("t4x2_tp_moe_cache.patch missing allreduce.cu hunk for sm_75 BF16 guard")
	}
	arSection := patch[arIdx:]
	if nextDiff := strings.Index(arSection[1:], "\ndiff --git "); nextDiff > 0 {
		arSection = arSection[:nextDiff+1]
	}
	for _, want := range []string{
		`#include "common-arch.cuh"`,
		"fast_bf16_hardware_available(cc)",
		"bf16_hw_available ? ggml_cuda_ar_env_u64(\"GGML_CUDA_AR_BF16_THRESHOLD\", 1) : 0",
	} {
		if !strings.Contains(arSection, want) {
			t.Errorf("allreduce.cu patch hunk missing %q", want)
		}
	}

	// 3. Verify build_experts_impl expands out immediately after ggml_add while
	// preserving n_tokens == 1 decode behavior and T4X2_OBS_MOE observability.
	buildIdx := strings.Index(patch, "t4x2_tp_moe_cache::impl::build_experts_impl(")
	if buildIdx < 0 {
		t.Fatalf("t4x2_tp_moe_cache.patch missing t4x2_tp_moe_cache::impl::build_experts_impl")
	}
	buildSection := patch[buildIdx:]
	if endIdx := strings.Index(buildSection, "emit_obs("); endIdx > 0 {
		buildSection = buildSection[:endIdx]
	}
	if !strings.Contains(buildSection, "if (n_tokens == 1)") {
		t.Errorf("build_experts_impl missing n_tokens == 1 decode fast path")
	}
	addRe := regexp.MustCompile(`\+        out = ggml_add\(ctx, out, part\);\n(\+        //[^\n]*\n)*\+        ggml_build_forward_expand\(g\.gf, out\);`)
	if !addRe.MatchString(buildSection) {
		t.Errorf("build_experts_impl must expand out immediately via ggml_build_forward_expand(g.gf, out) after out = ggml_add(ctx, out, part)")
	}
	if !strings.Contains(patch, "T4X2_OBS_MOE") {
		t.Errorf("t4x2_tp_moe_cache.patch missing T4X2_OBS_MOE observability output")
	}

	// 4. Verify unified diff hunk line counts are well-formed.
	hunkRe := regexp.MustCompile(`^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@`)
	lines := strings.Split(patch, "\n")
	for i := 0; i < len(lines); i++ {
		m := hunkRe.FindStringSubmatch(lines[i])
		if m == nil {
			continue
		}
		oldWant, newWant := 1, 1
		if m[2] != "" {
			oldWant, _ = strconv.Atoi(m[2])
		}
		if m[4] != "" {
			newWant, _ = strconv.Atoi(m[4])
		}
		oldGot, newGot := 0, 0
		for j := i + 1; j < len(lines); j++ {
			l := lines[j]
			if strings.HasPrefix(l, "diff --git ") || strings.HasPrefix(l, "@@ ") {
				break
			}
			if strings.HasPrefix(l, `\ No newline`) {
				continue
			}
			if l == "" && j == len(lines)-1 {
				break
			}
			switch {
			case strings.HasPrefix(l, "+"):
				newGot++
			case strings.HasPrefix(l, "-"):
				oldGot++
			case strings.HasPrefix(l, " "):
				oldGot++
				newGot++
			default:
				t.Fatalf("unexpected diff line %d: %q", j+1, l)
			}
		}
		if oldGot != oldWant || newGot != newWant {
			t.Fatalf("malformed hunk at line %d (%s): got -%d/+%d want -%d/+%d", i+1, lines[i], oldGot, newGot, oldWant, newWant)
		}
	}
}
