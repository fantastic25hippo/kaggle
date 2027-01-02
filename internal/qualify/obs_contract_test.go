package qualify_test

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

const mockEmitObsJSONLine = `T4X2_OBS_MOE {"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,"pinned_mib":258.00,"cold_pool_mib":13092.07,"hot_bank_mib":10390.09,"hot_slots_per_layer":277,"n_moe_layers":40,"ledger_mib":[13500.00,13500.00],"meta_split1_syncs":0,"host_call_overhead_pct":0.150,"host_call_us_per_layer":1.924,"sync_counter":0,"graph_recapture_count":0,"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,"exposed_h2d_ms":42.500,"counters_wired":true,"hits":150078,"misses":50262,"h2d_miss_bytes":51110608896}`

func receiptFromObsLine(t *testing.T, line string) map[string]any {
	t.Helper()
	marker := strings.Index(line, "T4X2_OBS_MOE")
	if marker < 0 {
		t.Fatalf("missing T4X2_OBS_MOE marker in %q", line)
	}
	brace := strings.Index(line[marker:], "{")
	if brace < 0 {
		t.Fatalf("missing JSON object in %q", line)
	}
	raw := qualify.DecodeObjectAt(line, marker+brace)
	if raw == nil {
		t.Fatalf("DecodeObjectAt returned nil for %q", line)
	}
	norm := qualify.NormalizeMoeRecord(raw)

	r := passingReceipt("full", "phase3", true, 40)
	r["vram_peak_mib"] = []any{13525.0, 13525.0}
	r["ledger_mib"] = norm["ledger_mib"]
	r["gguf_fd_closed"] = norm["gguf_fd_closed"]
	r["gguf_post_boot_read_bytes"] = norm["gguf_post_boot_read_bytes"]
	r["pinned_mib"] = norm["pinned_mib"]
	r["meta_split1_syncs"] = norm["meta_split1_syncs"]
	r["host_call_overhead_pct"] = norm["host_call_overhead_pct"]
	r["host_call_us_per_layer"] = norm["host_call_us_per_layer"]
	r["counters_wired"] = norm["counters_wired"]
	r["moe_telemetry"] = norm
	return r
}

func mutateObsJSON(t *testing.T, fn func(m map[string]any)) string {
	t.Helper()
	brace := strings.Index(mockEmitObsJSONLine, "{")
	var m map[string]any
	if err := json.Unmarshal([]byte(mockEmitObsJSONLine[brace:]), &m); err != nil {
		t.Fatalf("unmarshal mock obs line: %v", err)
	}
	fn(m)
	b, err := json.Marshal(m)
	if err != nil {
		t.Fatalf("marshal mutated obs line: %v", err)
	}
	return "T4X2_OBS_MOE " + string(b)
}

func TestEmitObsContractPassesClauses478(t *testing.T) {
	t.Parallel()
	r := receiptFromObsLine(t, mockEmitObsJSONLine)
	if !evalReceipt(t, r, "phase3") {
		t.Fatalf("expected full receipt PASS from emit_obs JSON, got reasons=%v", r["failure_reasons"])
	}
	cr := r["clause_results"].(map[string]bool)
	for _, k := range []string{"clause2_zero_post_boot_io", "clause4_vram_ledger", "clause5_pinned_ceiling", "clause7_graph_sync", "clause8_counters"} {
		if !cr[k] {
			t.Fatalf("expected %s=true, got %+v", k, cr)
		}
	}
}

func TestEmitObsContractFailsClosedOnMissingOrInvalidKeys(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		mutate    func(m map[string]any)
		clauseKey string
		needle    string
	}{
		{"missing_ledger_mib", func(m map[string]any) { delete(m, "ledger_mib") }, "clause4_vram_ledger", "clause4"},
		{"ledger_delta_gt_256", func(m map[string]any) { m["ledger_mib"] = []any{13000.0, 13500.0} }, "clause4_vram_ledger", "clause4"},
		{"missing_meta_split1_syncs", func(m map[string]any) { delete(m, "meta_split1_syncs") }, "clause7_graph_sync", "clause7"},
		{"nonzero_meta_split1_syncs", func(m map[string]any) { m["meta_split1_syncs"] = 1 }, "clause7_graph_sync", "clause7"},
		{"missing_host_call_overhead_pct", func(m map[string]any) { delete(m, "host_call_overhead_pct") }, "clause7_graph_sync", "clause7"},
		{"high_host_call_overhead_pct", func(m map[string]any) { m["host_call_overhead_pct"] = 2.01 }, "clause7_graph_sync", "clause7"},
		{"missing_host_call_us_per_layer", func(m map[string]any) { delete(m, "host_call_us_per_layer") }, "clause7_graph_sync", "clause7"},
		{"high_host_call_us_per_layer", func(m map[string]any) { m["host_call_us_per_layer"] = 6.01 }, "clause7_graph_sync", "clause7"},
		{"missing_counters_wired", func(m map[string]any) { delete(m, "counters_wired") }, "clause8_counters", "clause8"},
		{"false_counters_wired", func(m map[string]any) { m["counters_wired"] = false }, "clause8_counters", "clause8"},
		{"missing_sync_counter", func(m map[string]any) { delete(m, "sync_counter") }, "clause8_counters", "clause8"},
		{"missing_graph_recapture_count", func(m map[string]any) { delete(m, "graph_recapture_count") }, "clause8_counters", "clause8"},
		{"missing_spilled_fallback", func(m map[string]any) { delete(m, "spilled_expert_cpu_fallback_count") }, "clause8_counters", "clause8"},
		{"nonzero_spilled_fallback", func(m map[string]any) { m["spilled_expert_cpu_fallback_count"] = 1 }, "clause8_counters", "clause8"},
		{"missing_hot_eviction", func(m map[string]any) { delete(m, "hot_eviction_on_miss_count") }, "clause8_counters", "clause8"},
		{"nonzero_hot_eviction", func(m map[string]any) { m["hot_eviction_on_miss_count"] = 1 }, "clause8_counters", "clause8"},
		{"missing_exposed_h2d_ms", func(m map[string]any) { delete(m, "exposed_h2d_ms") }, "clause8_counters", "clause8"},
	}
	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			line := mutateObsJSON(t, tc.mutate)
			r := receiptFromObsLine(t, line)
			assertClauseFail(t, r, tc.clauseKey, tc.needle, "phase3")
		})
	}
}

func TestEmitObsLegacyKVRejected(t *testing.T) {
	t.Parallel()
	legacy := "T4X2_OBS_MOE gguf_fd_closed=1 gguf_post_boot_read_bytes=0 pinned_mib=258.00"
	if idx := strings.Index(legacy, "{"); idx >= 0 {
		t.Fatalf("unexpected brace in legacy line")
	}
	if obj := qualify.DecodeObjectAt(legacy, len("T4X2_OBS_MOE ")); obj != nil {
		t.Fatalf("expected nil for legacy key-value line, got %+v", obj)
	}
}

func TestEmitObsPatchEmitsRequiredJSONKeysWithoutHotSyncs(t *testing.T) {
	t.Parallel()
	patchPath := filepath.Join(qualifyRepoRoot(t), "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")
	raw, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read patch: %v", err)
	}
	text := string(raw)

	emitIdx := strings.Index(text, "void t4x2_tp_moe_cache::emit_obs(")
	if emitIdx < 0 {
		t.Fatal("emit_obs not found in t4x2_tp_moe_cache.patch")
	}
	emitEnd := strings.Index(text[emitIdx:], "void t4x2_tp_moe_cache::impl::fx_dump(")
	if emitEnd < 0 {
		t.Fatal("fx_dump boundary not found after emit_obs")
	}
	emitBody := text[emitIdx : emitIdx+emitEnd]

	requiredKeys := []string{
		`\"ledger_mib\"`,
		`\"host_call_overhead_pct\"`,
		`\"host_call_us_per_layer\"`,
		`\"meta_split1_syncs\"`,
		`\"sync_counter\"`,
		`\"graph_recapture_count\"`,
		`\"spilled_expert_cpu_fallback_count\"`,
		`\"hot_eviction_on_miss_count\"`,
		`\"exposed_h2d_ms\"`,
		`\"gguf_fd_closed\"`,
		`\"gguf_post_boot_read_bytes\"`,
		`\"pinned_mib\"`,
		`\"counters_wired\"`,
	}
	for _, k := range requiredKeys {
		if !strings.Contains(emitBody, k) {
			t.Errorf("emit_obs missing JSON key %s", k)
		}
	}
	if !strings.Contains(emitBody, "T4X2_OBS_MOE {") {
		t.Error("emit_obs does not emit JSON object after T4X2_OBS_MOE ")
	}

	fillIdx := strings.Index(text, "static void ggml_cuda_internal_cache_fill(")
	if fillIdx < 0 {
		t.Fatal("ggml_cuda_internal_cache_fill not found in patch")
	}
	fillEnd := strings.Index(text[fillIdx:], "ggml_cuda_internal_t4x2_bind(")
	if fillEnd < 0 {
		t.Fatal("t4x2_bind boundary not found after cache_fill")
	}
	fillBody := text[fillIdx : fillIdx+fillEnd]
	if !strings.Contains(fillBody, "cudaEventRecord") {
		t.Error("cache_fill missing CUDA event recording on side0")
	}
	for _, forbidden := range []string{"cudaEventSynchronize", "cudaStreamSynchronize"} {
		if strings.Contains(fillBody, forbidden) {
			t.Errorf("cache_fill must not call %s inside META GPU Split 1", forbidden)
		}
	}
}
