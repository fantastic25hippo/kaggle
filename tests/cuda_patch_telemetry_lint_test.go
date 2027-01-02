package tests

import (
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

var (
	steadyClockExposedH2DRe = regexp.MustCompile(`exposed_h2d_ns[^\n]*steady_clock|steady_clock[^\n]*exposed_h2d_ns`)
	syncCounterIncRe        = regexp.MustCompile(`sync_counter\.(?:fetch_add|operator\+\+)|sync_counter\s*\+\+|\+\+\s*sync_counter`)
	graphRecaptureIncRe     = regexp.MustCompile(`graph_recapture_count\.(?:fetch_add|operator\+\+)|graph_recapture_count\s*\+\+|\+\+\s*graph_recapture_count`)
	cudaEventSyncCallRe     = regexp.MustCompile(`\bcudaEventSynchronize\s*\(`)
)

// lintTPMoECacheTelemetryPatches checks fail-closed Layer 1 invariants across
// t4x2_tp_moe_cache.patch and ggml_t4x2_hooks.patch:
//  1. sync_counter and graph_recapture_count have live increment sites and hooks.
//  2. steady_clock never writes to exposed_h2d_ns.
//  3. emit_obs includes ledger_mib, host_call_us_per_layer, host_call_overhead_pct, and counters_wired.
//  4. cudaEventSynchronize never appears in META Split 1 (internal-ops.cu or t4x2-tp-moe-cache.cpp).
func lintTPMoECacheTelemetryPatches(patchesDir string) []string {
	var findings []string
	tpPath := filepath.Join(patchesDir, "t4x2_tp_moe_cache.patch")
	hooksPath := filepath.Join(patchesDir, "ggml_t4x2_hooks.patch")

	tpRaw, err := os.ReadFile(tpPath)
	if err != nil {
		return []string{fmt.Sprintf("%s:0:unreadable: %v", tpPath, err)}
	}
	hooksRaw, err := os.ReadFile(hooksPath)
	if err != nil {
		return []string{fmt.Sprintf("%s:0:unreadable: %v", hooksPath, err)}
	}

	tpText := string(tpRaw)
	hooksText := string(hooksRaw)
	combinedAdded := extractAddedLines(tpText) + "\n" + extractAddedLines(hooksText)

	if !syncCounterIncRe.MatchString(combinedAdded) {
		findings = append(findings, fmt.Sprintf("%s:0:sync_counter has zero increment sites", tpPath))
	}
	if !graphRecaptureIncRe.MatchString(combinedAdded) {
		findings = append(findings, fmt.Sprintf("%s:0:graph_recapture_count has zero increment sites", tpPath))
	}
	if !strings.Contains(combinedAdded, "->record_sync()") {
		findings = append(findings, fmt.Sprintf("%s:0:missing t4x2_cache->record_sync() hook call", tpPath))
	}
	if !strings.Contains(combinedAdded, "->record_graph_recapture()") {
		findings = append(findings, fmt.Sprintf("%s:0:missing t4x2_cache->record_graph_recapture() hook call", tpPath))
	}

	tpAddedLines := strings.Split(extractAddedLines(tpText), "\n")
	for i := range tpAddedLines {
		window := tpAddedLines[i]
		if i+1 < len(tpAddedLines) {
			window += " " + tpAddedLines[i+1]
		}
		if steadyClockExposedH2DRe.MatchString(window) {
			findings = append(findings, fmt.Sprintf("%s:0:steady_clock writes to exposed_h2d_ns (must use CUDA events)", tpPath))
			break
		}
	}

	emitObsIdx := strings.Index(tpText, "void t4x2_tp_moe_cache::emit_obs")
	if emitObsIdx < 0 {
		findings = append(findings, fmt.Sprintf("%s:0:emit_obs definition not found", tpPath))
	} else {
		emitBody := tpText[emitObsIdx:]
		if nextFn := strings.Index(emitBody[1:], "\n+void "); nextFn > 0 {
			emitBody = emitBody[:nextFn+1]
		}
		for _, field := range []string{"ledger_mib", "host_call_us_per_layer", "host_call_overhead_pct", "counters_wired"} {
			if !strings.Contains(emitBody, field) {
				findings = append(findings, fmt.Sprintf("%s:0:emit_obs omits required field %q", tpPath, field))
			}
		}
	}

	if cudaEventSyncCallRe.MatchString(extractAddedLines(tpText)) {
		findings = append(findings, fmt.Sprintf("%s:0:forbidden cudaEventSynchronize inside META Split 1", tpPath))
	}

	return findings
}

func extractAddedLines(patch string) string {
	var b strings.Builder
	for _, line := range strings.Split(patch, "\n") {
		if strings.HasPrefix(line, "+") && !strings.HasPrefix(line, "+++ ") {
			b.WriteString(line[1:])
			b.WriteByte('\n')
		}
	}
	return b.String()
}

func TestTPMoECacheTelemetryPatchLint(t *testing.T) {
	t.Parallel()

	t.Run("real_patches", func(t *testing.T) {
		t.Parallel()
		patchesDir := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "patches")
		if findings := lintTPMoECacheTelemetryPatches(patchesDir); len(findings) > 0 {
			t.Fatalf("TP MoE telemetry patch lint failed (%d findings):\n%s", len(findings), strings.Join(findings, "\n"))
		}
	})

	goodTP := strings.Join([]string{
		"diff --git a/src/llama-context.cpp b/src/llama-context.cpp",
		"@@ -1,1 +1,4 @@",
		"+lctx0->t4x2_cache->record_graph_recapture();",
		"+lctx->t4x2_cache->record_sync();",
		"diff --git a/src/t4x2-tp-moe-cache.cpp b/src/t4x2-tp-moe-cache.cpp",
		"@@ -0,0 +1,10 @@",
		"+pimpl->sync_counter.fetch_add(1, std::memory_order_relaxed);",
		"+pimpl->graph_recapture_count.fetch_add(1, std::memory_order_relaxed);",
		"+void t4x2_tp_moe_cache::emit_obs(bool final) const {",
		`+    std::fprintf(stderr, "T4X2_OBS_MOE {\"ledger_mib\":[1,1],\"host_call_us_per_layer\":1.0,\"host_call_overhead_pct\":0.5,\"counters_wired\":true}\n");`,
		"+}",
		"",
	}, "\n")
	goodHooks := "diff --git a/src/llama-context.cpp b/src/llama-context.cpp\n@@ -1,1 +1,2 @@\n+lctx->moe_cache->t4x2_record_sync();\n"

	cases := []struct {
		name    string
		mutate  func(string) string
		wantSub string
	}{
		{
			name:    "zero_sync_counter_increment",
			mutate:  func(s string) string { return strings.ReplaceAll(s, "sync_counter.fetch_add", "sync_counter_unused") },
			wantSub: "sync_counter has zero increment sites",
		},
		{
			name:    "zero_graph_recapture_increment",
			mutate:  func(s string) string { return strings.ReplaceAll(s, "graph_recapture_count.fetch_add", "graph_unused") },
			wantSub: "graph_recapture_count has zero increment sites",
		},
		{
			name: "steady_clock_exposed_h2d_ns",
			mutate: func(s string) string {
				return s + "+exposed_h2d_ns.fetch_add(std::chrono::steady_clock::now() - t0);\n"
			},
			wantSub: "steady_clock writes to exposed_h2d_ns",
		},
		{
			name:    "emit_obs_omits_ledger_mib",
			mutate:  func(s string) string { return strings.ReplaceAll(s, "ledger_mib", "other_mib") },
			wantSub: `emit_obs omits required field "ledger_mib"`,
		},
		{
			name:    "emit_obs_omits_host_call_us_per_layer",
			mutate:  func(s string) string { return strings.ReplaceAll(s, "host_call_us_per_layer", "other_us") },
			wantSub: `emit_obs omits required field "host_call_us_per_layer"`,
		},
		{
			name:    "emit_obs_omits_host_call_overhead_pct",
			mutate:  func(s string) string { return strings.ReplaceAll(s, "host_call_overhead_pct", "other_pct") },
			wantSub: `emit_obs omits required field "host_call_overhead_pct"`,
		},
		{
			name:    "emit_obs_omits_counters_wired",
			mutate:  func(s string) string { return strings.ReplaceAll(s, "counters_wired", "other_wired") },
			wantSub: `emit_obs omits required field "counters_wired"`,
		},
		{
			name:    "cudaEventSynchronize_in_meta_split1",
			mutate:  func(s string) string { return s + "+cudaEventSynchronize(ev);\n" },
			wantSub: "forbidden cudaEventSynchronize inside META Split 1",
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			dir := t.TempDir()
			writePatchFixture(t, dir, "t4x2_tp_moe_cache.patch", tc.mutate(goodTP))
			writePatchFixture(t, dir, "ggml_t4x2_hooks.patch", goodHooks)
			findings := lintTPMoECacheTelemetryPatches(dir)
			joined := strings.Join(findings, "\n")
			if len(findings) == 0 || !strings.Contains(joined, tc.wantSub) {
				t.Fatalf("expected finding containing %q, got: %v", tc.wantSub, findings)
			}
		})
	}
}
