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
	parsed := qualify.ParseBackendOutput("prefix log line\n" + line + "\n")
	if len(parsed.Moe) != 1 {
		t.Fatalf("moe lines=%d", len(parsed.Moe))
	}
	raw := parsed.Moe[0]
	wantRaw := map[string]any{
		"tg_hits": float64(100), "tg_misses": float64(20), "tg_miss_bytes": float64(12800),
		"pp_hits": float64(60), "pp_misses": float64(20), "pp_miss_bytes": float64(12800),
		"global_hits": float64(160), "global_misses": float64(40),
		"global_hit_pct_count": 80.0, "global_hit_pct_bytes": 75.0,
		"h2d_miss_bytes": float64(25600), "cpu_experts": float64(4), "exposed_h2d_ms": 1.25,
	}
	for k, want := range wantRaw {
		if raw[k] != want {
			t.Fatalf("raw[%s]=%v want %v (all=%v)", k, raw[k], want, raw)
		}
	}
	if raw["per_gpu_hit_pct"].([]any)[0] != 82.5 || raw["per_gpu_hit_pct"].([]any)[1] != 77.5 {
		t.Fatalf("per_gpu=%v", raw["per_gpu_hit_pct"])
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

func TestParseBackendOutputTimingsAndTokens(t *testing.T) {
	text := strings.Join([]string{
		"llama_prompt prompt eval time = 100.00 ms / 256 tokens (2.56 tokens per second)",
		"llama_eval eval time = 500.00 ms / 256 runs (512.00 tokens per second)",
		`T4X2_TOKEN id=42 logprob=-0.25`,
		`T4X2_PARITY_JSON {"generated_token_ids":[1,2],"chosen_logprobs":[-0.1,-0.2],"pp_tok_s":300.0}`,
		"T4X2_OBS_MOE_PP {\"phase\":\"pp\",\"global_hits\":3}",
		"T4X2_OBS_MOE_TG {\"global_hits\":9}",
		"T4X2_LAYER_TAP {\"layer\":1,\"values\":[1.0]}",
	}, "\n")
	parsed := qualify.ParseBackendOutput(text)
	if parsed.PromptMS == nil || *parsed.PromptMS != 100.0 || parsed.PromptTokenCount == nil || *parsed.PromptTokenCount != 256 {
		t.Fatalf("prompt timing=%v/%v", parsed.PromptMS, parsed.PromptTokenCount)
	}
	if parsed.PredictedMS == nil || *parsed.PredictedMS != 500.0 || parsed.GeneratedTokenCount == nil || *parsed.GeneratedTokenCount != 256 {
		t.Fatalf("tg timing must not be the prompt line: %v/%v", parsed.PredictedMS, parsed.GeneratedTokenCount)
	}
	if parsed.PPTokS != nil && *parsed.PPTokS == 300.0 {
		// T4X2_PARITY_JSON applied after timing lines wins (python order).
	} else {
		t.Fatalf("pp_tok_s=%v", parsed.PPTokS)
	}
	// T4X2_PARITY_JSON replaces (not appends) generated_token_ids.
	if len(parsed.GeneratedTokenIDs) != 2 || parsed.GeneratedTokenIDs[0] != 1 || parsed.GeneratedTokenIDs[1] != 2 {
		t.Fatalf("token ids=%v", parsed.GeneratedTokenIDs)
	}
	if len(parsed.Moe) != 2 || parsed.Moe[0]["phase"] != "pp" || parsed.Moe[1]["phase"] != "tg" {
		t.Fatalf("moe=%v", parsed.Moe)
	}
	if len(parsed.DumpLayers) != 1 || parsed.DumpLayers[0]["layer"] != float64(1) {
		t.Fatalf("dumps=%v", parsed.DumpLayers)
	}
}

func TestGpuTeardownBarAndTarget(t *testing.T) {
	gpu := qualify.GPUState{Available: true, PeakMiB: map[int]float64{0: 1000, 1: 900}, Samples: 7}
	res := qualify.GPUTeardownCheck(gpu, map[int]float64{0: 0, 1: 0}, false)
	if res["pass"] != true || res["within_hard_bar"] != true || res["at_target_0_0"] != true {
		t.Fatalf("zero post=%v", res)
	}
	if res["post_teardown_mib"].(map[string]any)["0"] != 0.0 ||
		res["peak_mib"].(map[string]any)["0"] != 1000.0 {
		t.Fatalf("maps=%v", res)
	}
	resBar := qualify.GPUTeardownCheck(gpu, map[int]float64{0: 256, 1: 128}, false)
	if resBar["pass"] != true || resBar["within_hard_bar"] != true || resBar["at_target_0_0"] != false {
		t.Fatalf("bar post=%v", resBar)
	}
	resOver := qualify.GPUTeardownCheck(gpu, map[int]float64{0: 256.5, 1: 0}, false)
	if resOver["pass"] != false || resOver["within_hard_bar"] != false {
		t.Fatalf("over post=%v", resOver)
	}
	gpuOff := qualify.GPUState{Available: false, PeakMiB: map[int]float64{}, Samples: 0}
	if qualify.GPUTeardownCheck(gpuOff, nil, true)["pass"] != true {
		t.Fatal("allow-no-gpu with no smi must pass")
	}
	if qualify.GPUTeardownCheck(gpuOff, nil, false)["pass"] != false {
		t.Fatal("no smi without allow must fail")
	}
}

func TestCgroupOOMKillZeroGate(t *testing.T) {
	if !qualify.CgroupOOMOK(map[string]any{"available": true, "oom_kill": 0}, false) {
		t.Fatal("oom 0 available must pass")
	}
	if qualify.CgroupOOMOK(map[string]any{"available": true, "oom_kill": 1}, true) {
		t.Fatal("oom 1 must fail")
	}
	if !qualify.CgroupOOMOK(map[string]any{"available": false, "oom_kill": nil}, true) {
		t.Fatal("unavailable + allow must pass")
	}
	if qualify.CgroupOOMOK(map[string]any{"available": false, "oom_kill": nil}, false) {
		t.Fatal("unavailable without allow must fail")
	}
}

func TestParseProcIORchar(t *testing.T) {
	got := qualify.ParseProcIORchar("rchar: 12345\nwchar: 999\nsyscr: 7\n")
	if got == nil || *got != 12345 {
		t.Fatalf("rchar=%v", got)
	}
	if qualify.ParseProcIORchar("wchar: 1\n") != nil {
		t.Fatal("missing rchar must be nil")
	}
	if qualify.ParseProcIORchar("rchar: nope\n") != nil {
		t.Fatal("non-numeric rchar must be nil")
	}
}

func TestOpenGGUFFDsFromTargets(t *testing.T) {
	got := qualify.OpenGGUFFDsFromTargets([]string{"/tmp/model.gguf", "socket:[123]", "/dev/null", "/kaggle/input/m.gguf"})
	if len(got) != 2 || got[0] != "/tmp/model.gguf" || got[1] != "/kaggle/input/m.gguf" {
		t.Fatalf("got=%v", got)
	}
	if len(qualify.OpenGGUFFDsFromTargets(nil)) != 0 {
		t.Fatal("empty targets must give empty")
	}
	// python asserts bool membership for self pid (any bool acceptable).
	_ = qualify.GGUFfdIsClosed(int64(os.Getpid()))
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
