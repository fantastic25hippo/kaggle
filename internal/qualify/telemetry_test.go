package qualify_test

import (
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

// qualifyRepoRoot walks up from this test file to the repo root
// (the dir containing configs/hardware/t4x2.json).
func qualifyRepoRoot(t *testing.T) string {
	t.Helper()
	_, file, _, ok := runtime.Caller(0)
	if !ok {
		t.Fatal("runtime.Caller failed")
	}
	dir := filepath.Dir(file)
	for {
		if _, err := os.Stat(filepath.Join(dir, "configs", "hardware", "t4x2.json")); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			t.Fatalf("repo root not found from %s", file)
		}
		dir = parent
	}
}

func approxEq(t *testing.T, name string, got any, want float64) {
	t.Helper()
	f, ok := got.(float64)
	if !ok {
		if iv, ok2 := got.(int64); ok2 {
			f = float64(iv)
			ok = true
		}
	}
	if !ok || f < want-1e-9 || f > want+1e-9 {
		t.Fatalf("%s=%v want %v", name, got, want)
	}
}

func TestNormalizeMoeHitPctUsesBytesAndEstimate(t *testing.T) {
	raw := map[string]any{
		"global_hit_count": 75, "global_hit_bytes": 7500,
		"global_hit_pct_bytes": 99.0, "per_gpu_hit_pct": []any{50.0, 100.0},
		"h2d_miss_bytes": 2500, "exposed_h2d_ms": 1.0,
	}
	out := qualify.NormalizeMoeRecord(raw)
	approxEq(t, "global_hit_pct_bytes", out["global_hit_pct_bytes"], 75.0)
	if out["global_hit_pct_bytes_method"] != "computed_hit_over_total_bytes" {
		t.Fatalf("method=%v", out["global_hit_pct_bytes_method"])
	}
	approxEq(t, "global_hit_pct_count", out["global_hit_pct_count"], 75.0)
	if out["global_hit_pct_count_method"] != "estimated_from_avg_hit_bytes" {
		t.Fatalf("method=%v", out["global_hit_pct_count_method"])
	}
	if out["per_gpu_hit_pct"].([]any)[0] != 50.0 || out["per_gpu_hit_pct"].([]any)[1] != 100.0 {
		t.Fatalf("per_gpu=%v", out["per_gpu_hit_pct"])
	}
	if out["local_per_gpu_hit_pct"].([]any)[0] != 50.0 {
		t.Fatalf("local_per_gpu=%v", out["local_per_gpu_hit_pct"])
	}
	if out["global_hit_count"] != int64(75) || out["h2d_miss_bytes"] != int64(2500) {
		t.Fatalf("counts=%v miss=%v", out["global_hit_count"], out["h2d_miss_bytes"])
	}
	approxEq(t, "exposed_pcie_h2d_ms", out["exposed_pcie_h2d_ms"], 1.0)

	explicit := map[string]any{}
	for k, v := range raw {
		explicit[k] = v
	}
	explicit["global_miss_count"] = 25
	out2 := qualify.NormalizeMoeRecord(explicit)
	approxEq(t, "explicit pct", out2["global_hit_pct_count"], 75.0)
	if out2["global_hit_pct_count_method"] != "hit_count_over_hit_plus_miss_count" {
		t.Fatalf("method=%v", out2["global_hit_pct_count_method"])
	}
	if out2["miss_count_est"] != int64(25) {
		t.Fatalf("miss_count_est=%v", out2["miss_count_est"])
	}

	zero := qualify.NormalizeMoeRecord(map[string]any{
		"global_hit_count": 0, "global_hit_bytes": 0, "h2d_miss_bytes": 0,
	})
	approxEq(t, "zero pct count", zero["global_hit_pct_count"], 0.0)
	approxEq(t, "zero pct bytes", zero["global_hit_pct_bytes"], 0.0)
}

func TestVerbatimC5ObsMoeLineFixture(t *testing.T) {
	line := `T4X2_OBS_MOE {"tg_hits":100,"tg_misses":20,"tg_miss_bytes":12800,` +
		`"pp_hits":60,"pp_misses":20,"pp_miss_bytes":12800,` +
		`"global_hits":160,"global_misses":40,` +
		`"global_hit_pct_count":80.00,"global_hit_pct_bytes":75.00,` +
		`"per_gpu_hit_pct":[82.50,77.50],"h2d_miss_bytes":25600,` +
		`"cpu_experts":4,"exposed_h2d_ms":1.250}`
	raw := qualify.DecodeObjectAt(line, strings.Index(line, "{"))
	if raw == nil {
		t.Fatal("DecodeObjectAt returned nil")
	}
	norm := qualify.NormalizeMoeRecord(raw)
	if norm["global_hits"] != int64(160) || norm["global_hit_count"] != int64(160) ||
		norm["global_misses"] != int64(40) || norm["miss_count_est"] != int64(40) {
		t.Fatalf("norm hits=%v/%v misses=%v/%v", norm["global_hits"], norm["global_hit_count"], norm["global_misses"], norm["miss_count_est"])
	}
	approxEq(t, "pct_count", norm["global_hit_pct_count"], 80.0)
	if norm["global_hit_pct_count_method"] != "reported" {
		t.Fatalf("count method=%v", norm["global_hit_pct_count_method"])
	}
	approxEq(t, "pct_bytes", norm["global_hit_pct_bytes"], 75.0)
	if norm["global_hit_pct_bytes_method"] != "reported" {
		t.Fatalf("bytes method=%v", norm["global_hit_pct_bytes_method"])
	}
	if norm["global_hit_bytes"] != int64(76800) {
		t.Fatalf("global_hit_bytes=%v want 76800 (derived from 75%% + 25600)", norm["global_hit_bytes"])
	}
	if norm["tg_hits"] != int64(100) || norm["tg_misses"] != int64(20) ||
		norm["tg_miss_bytes"] != int64(12800) || norm["pp_hits"] != int64(60) ||
		norm["pp_misses"] != int64(20) || norm["pp_miss_bytes"] != int64(12800) ||
		norm["cpu_experts"] != int64(4) || norm["h2d_miss_bytes"] != int64(25600) {
		t.Fatalf("norm=%v", norm)
	}
	approxEq(t, "exposed_h2d_ms", norm["exposed_h2d_ms"], 1.25)
	approxEq(t, "exposed_pcie_h2d_ms", norm["exposed_pcie_h2d_ms"], 1.25)
}

func TestNormalizeMoeTPCacheFields(t *testing.T) {
	raw := map[string]any{
		"hits": 10, "misses": 2, "h2d_miss_bytes": 2048,
		"pinned_mib": 256, "cold_pool_mib": 6407, "hot_bank_mib": 11061,
		"gguf_fd_closed": true, "gguf_post_boot_read_bytes": 0,
		"sync_counter": 3, "graph_recapture_count": 0,
		"spilled_expert_cpu_fallback_count": 0, "hot_eviction_on_miss_count": 0,
		"exposed_h2d_ms": 2.5,
	}
	out := qualify.NormalizeMoeRecord(raw)
	approxEq(t, "pinned_mib", out["pinned_mib"], 256.0)
	approxEq(t, "cold_pool_mib", out["cold_pool_mib"], 6407.0)
	approxEq(t, "hot_bank_mib", out["hot_bank_mib"], 11061.0)
	if out["tg_hits"] != int64(10) || out["tg_misses"] != int64(2) || out["h2d_miss_bytes"] != int64(2048) {
		t.Fatalf("counts tg_hits=%v tg_misses=%v miss_bytes=%v", out["tg_hits"], out["tg_misses"], out["h2d_miss_bytes"])
	}
	if out["gguf_fd_closed"] != true {
		t.Fatalf("gguf_fd_closed=%v", out["gguf_fd_closed"])
	}
	if out["gguf_post_boot_read_bytes"] != int64(0) {
		t.Fatalf("post_boot=%v", out["gguf_post_boot_read_bytes"])
	}
}

func TestNormalizeMoeFullAndCap20EmitObsJSON(t *testing.T) {
	cases := []struct {
		name      string
		line      string
		syncCount int64
		recapture int64
		exposedMs float64
		ledger    [2]float64
		hcUs      float64
		hcPct     float64
	}{
		{
			name: "full_cell",
			line: `T4X2_OBS_MOE {"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,` +
				`"pinned_mib":256.00,"cold_pool_mib":6407.00,"hot_bank_mib":11061.00,` +
				`"guard_mib":13887,"ledger_mib":[13887.00,13887.00],` +
				`"hot_slots_per_layer":276,"n_moe_layers":40,` +
				`"sync_counter":12,"meta_split1_syncs":0,"graph_recapture_count":2,` +
				`"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,` +
				`"exposed_h2d_ms":4.750,"host_call_us_per_layer":1.924,"host_call_overhead_pct":1.250,` +
				`"hits":150078,"misses":50262,"h2d_miss_bytes":51110608896,` +
				`"tg_hits":150078,"tg_misses":50262,"tg_miss_bytes":51110608896,` +
				`"counters_wired":true}`,
			syncCount: 12, recapture: 2, exposedMs: 4.750,
			ledger: [2]float64{13887.0, 13887.0}, hcUs: 1.924, hcPct: 1.250,
		},
		{
			name: "cap20_cell_zero_miss",
			line: `T4X2_OBS_MOE {"gguf_fd_closed":true,"gguf_post_boot_read_bytes":0,` +
				`"pinned_mib":256.00,"cold_pool_mib":14981.00,"hot_bank_mib":6774.00,` +
				`"guard_mib":9600,"ledger_mib":[9600.00,9600.00],` +
				`"hot_slots_per_layer":146,"n_moe_layers":40,` +
				`"sync_counter":5,"meta_split1_syncs":0,"graph_recapture_count":0,` +
				`"spilled_expert_cpu_fallback_count":0,"hot_eviction_on_miss_count":0,` +
				`"exposed_h2d_ms":0.000,"host_call_us_per_layer":0.000,"host_call_overhead_pct":0.000,` +
				`"hits":4096,"misses":0,"h2d_miss_bytes":0,` +
				`"tg_hits":4096,"tg_misses":0,"tg_miss_bytes":0,` +
				`"counters_wired":true}`,
			syncCount: 5, recapture: 0, exposedMs: 0.0,
			ledger: [2]float64{9600.0, 9600.0}, hcUs: 0.0, hcPct: 0.0,
		},
	}

	for _, tc := range cases {
		tc := tc
		t.Run(tc.name, func(t *testing.T) {
			raw := qualify.DecodeObjectAt(tc.line, strings.Index(tc.line, "{"))
			if raw == nil {
				t.Fatal("DecodeObjectAt returned nil")
			}
			out := qualify.NormalizeMoeRecord(raw)
			if out["sync_counter"] != tc.syncCount {
				t.Fatalf("sync_counter=%v want %d", out["sync_counter"], tc.syncCount)
			}
			if out["graph_recapture_count"] != tc.recapture {
				t.Fatalf("graph_recapture_count=%v want %d", out["graph_recapture_count"], tc.recapture)
			}
			if out["meta_split1_syncs"] != int64(0) {
				t.Fatalf("meta_split1_syncs=%v want 0", out["meta_split1_syncs"])
			}
			approxEq(t, "exposed_h2d_ms", out["exposed_h2d_ms"], tc.exposedMs)
			if out["exposed_h2d_ms_present"] != true {
				t.Fatalf("exposed_h2d_ms_present=%v want true", out["exposed_h2d_ms_present"])
			}
			approxEq(t, "host_call_us_per_layer", out["host_call_us_per_layer"], tc.hcUs)
			approxEq(t, "host_call_overhead_pct", out["host_call_overhead_pct"], tc.hcPct)
			if out["counters_wired"] != true {
				t.Fatalf("counters_wired=%v want true", out["counters_wired"])
			}
			ledger, ok := out["ledger_mib"].([]any)
			if !ok || len(ledger) != 2 {
				t.Fatalf("ledger_mib=%v want 2-element slice", out["ledger_mib"])
			}
			approxEq(t, "ledger_mib[0]", ledger[0], tc.ledger[0])
			approxEq(t, "ledger_mib[1]", ledger[1], tc.ledger[1])
		})
	}
}
