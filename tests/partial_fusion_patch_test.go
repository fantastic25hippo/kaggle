package tests

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

var unifiedHunkRe = regexp.MustCompile(`^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@`)

func validatePatchHunkLineCounts(t *testing.T, patchPath string) {
	t.Helper()
	raw, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read patch %s: %v", patchPath, err)
	}
	lines := strings.Split(strings.TrimSuffix(string(raw), "\n"), "\n")
	for i := 0; i < len(lines); i++ {
		m := unifiedHunkRe.FindStringSubmatch(lines[i])
		if m == nil {
			continue
		}
		wantOld := 1
		if m[2] != "" {
			wantOld, _ = strconv.Atoi(m[2])
		}
		wantNew := 1
		if m[4] != "" {
			wantNew, _ = strconv.Atoi(m[4])
		}
		gotOld, gotNew := 0, 0
		j := i + 1
		for j < len(lines) && !strings.HasPrefix(lines[j], "diff --git ") && !strings.HasPrefix(lines[j], "@@ ") {
			l := lines[j]
			switch {
			case strings.HasPrefix(l, "+"):
				gotNew++
			case strings.HasPrefix(l, "-"):
				gotOld++
			case strings.HasPrefix(l, " "):
				gotOld++
				gotNew++
			case strings.HasPrefix(l, `\ No newline`):
			default:
				// Stop at trailing file metadata if any.
				goto done
			}
			j++
		}
	done:
		if gotOld != wantOld || gotNew != wantNew {
			t.Errorf("%s:%d: hunk header %q expects (-%d,+%d) lines, got (-%d,+%d)",
				patchPath, i+1, lines[i], wantOld, wantNew, gotOld, gotNew)
		}
		i = j - 1
	}
}

func TestPartialFusionAndStageColdPatch(t *testing.T) {
	t.Parallel()
	patchPath := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")

	// 1. Every hunk header must have exact unified-diff line counts for git apply.
	validatePatchHunkLineCounts(t, patchPath)

	raw, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read patch: %v", err)
	}
	text := string(raw)

	// 2. ggml_backend_meta_graph_compute must use O(N_nodes) consumer/partial lookup tables
	// and must not retain the quadratic inner forward scan.
	for _, want := range []string{
		"+            std::vector<int> single_consumer(n_nodes, -1);",
		"+            std::vector<int> partial_prefix(n_nodes + 1, 0);",
		"+            std::vector<int> partial_origin(n_nodes, -1);",
		"+                    const int sum_idx = single_consumer[cur_idx];",
		"+                    if (fused_partials == partial_prefix[next_cur + 1] - partial_prefix[i]) {",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("t4x2_tp_moe_cache.patch missing O(N_nodes) fusion line: %q", want)
		}
	}
	if strings.Contains(text, "+                    for (int id = cur_idx + 1; id < cgraph->n_nodes; id++) {") {
		t.Errorf("t4x2_tp_moe_cache.patch still contains quadratic O(N_nodes^2) get_i_delayed forward scan")
	}

	// 3. build_experts_impl must keep n_hot/n_stage range loop intact and expand out after ggml_add.
	for _, want := range []string{
		"+    for (int32_t e_lo = bl.n_hot; e_lo < n_expert; e_lo += n_stage) {",
		"+        out = ggml_add(ctx, out, part);",
		"+        ggml_build_forward_expand(g.gf, out);",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("t4x2_tp_moe_cache.patch missing build_experts_impl line: %q", want)
		}
	}

	// 4. t4x2_stage_cold_kernel must parallelize dst + host copy with block reduction and
	// post-__syncthreads() thread-0 doorbell write.
	for _, want := range []string{
		"+    __shared__ int s_reduce[256];",
		"+    for (int k = threadIdx.x; k < cnt; k += blockDim.x) {",
		"+    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {",
		"+        for (int i = threadIdx.x; i < 4 * cnt; i += blockDim.x) {",
		"+            host_payload[i] = dst[i];",
		"+        __syncthreads();",
		"+        if (threadIdx.x == 0) {",
		"+            t4x2_db[1] = 0u;",
		"+            __threadfence_system();",
		"+            t4x2_db[0] = t4x2_req_id;",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("t4x2_tp_moe_cache.patch missing parallel t4x2_stage_cold_kernel line: %q", want)
		}
	}
	// Ensure the old thread-0-only early return inside t4x2_stage_cold_kernel is gone.
	stageIdx := strings.Index(text, "static __global__ void t4x2_stage_cold_kernel(")
	stageEnd := strings.Index(text, "static bool ggml_cuda_internal_t4x2_stage_cold_supported(")
	if stageIdx < 0 || stageEnd <= stageIdx {
		t.Fatalf("could not locate t4x2_stage_cold_kernel body in patch")
	}
	stageBody := text[stageIdx:stageEnd]
	if strings.Contains(stageBody, "if (threadIdx.x != 0)") {
		t.Errorf("t4x2_stage_cold_kernel still contains serial threadIdx.x != 0 early exit")
	}
}
