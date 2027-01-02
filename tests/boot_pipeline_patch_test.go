package tests

import (
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

func TestBootUploadPipelinePatchRegression(t *testing.T) {
	t.Parallel()

	patchPath := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")
	raw, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read %s: %v", patchPath, err)
	}
	text := string(raw)

	// 1. Regression check: upload_mu must not serialize hot uploads in boot_load / t4x2_load_worker_global.
	if strings.Contains(text, "upload_mu") {
		t.Fatalf("%s still references upload_mu; boot uploads must not serialize on a single global mutex", patchPath)
	}

	// 2. Interleaved hot/cold partitioning must be present.
	for _, want := range []string{
		"interleave_split_jobs(",
		"std::vector<split_job> hot_jobs;",
		"std::vector<split_job> cold_jobs;",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("%s missing expected interleaved job partitioning symbol %q", patchPath, want)
		}
	}

	// 3. Bounded staging pool (<= 8 reusable buffers -> <= 128 MiB max).
	stageRe := regexp.MustCompile(`T4X2_BOOT_STAGE_SLOTS\s*=\s*(\d+)`)
	m := stageRe.FindStringSubmatch(text)
	if len(m) != 2 {
		t.Fatalf("%s missing T4X2_BOOT_STAGE_SLOTS constant", patchPath)
	}
	slots, err := strconv.Atoi(m[1])
	if err != nil || slots < 4 || slots > 8 {
		t.Fatalf("T4X2_BOOT_STAGE_SLOTS=%q, want integer in [4, 8]", m[1])
	}

	// 4. Dual per-GPU uploaders, per-device CUDA stream, and read-only META sub-tensor helper.
	for _, want := range []string{
		"t4x2_hot_upload_queue",
		"t4x2_hot_upload_worker",
		"shard_hot_chunk",
		"cudaStreamCreateWithFlags",
		"cudaMemcpyAsync",
		"cudaStreamSynchronize",
		"ggml_backend_meta_get_simple_tensor",
		"upload_queue.mark_producers_done()",
		"upload_queue.abort()",
	} {
		if !strings.Contains(text, want) {
			t.Fatalf("%s missing expected dual-GPU pipeline symbol %q", patchPath, want)
		}
	}
}
