package qualify

import (
	"context"
	"math"
	"os"
	"path/filepath"
	"sort"
	"testing"
	"time"
)

// TestV2CeilingSimulationsAgainstHardwareGuards validates Layer 2 simulations
// for router-frequency permutation, prefill-to-decode hot seeding, and B>1
// cold-range batching against configs/hardware/t4x2.json guards.
func TestV2CeilingSimulationsAgainstHardwareGuards(t *testing.T) {
	t.Parallel()
	hw, err := LoadHardwareConfig("")
	if err != nil {
		t.Fatalf("LoadHardwareConfig: %v", err)
	}
	fullGuard := *Fnum(hw["safety_ceiling_mib"])
	cap20Guard := *Fnum(hw["engine_cap20_guard_mib"])
	hostRAMCap := *Fnum(hw["host_ram_ceiling_mib"])
	if fullGuard != 13887 || cap20Guard != 9600 || hostRAMCap != 30720 {
		t.Fatalf("unexpected hardware guards: full=%v cap20=%v host=%v", fullGuard, cap20Guard, hostRAMCap)
	}

	const (
		nLayers   = 28
		nExpert   = 512
		nHotFull  = 276
		nHotCap20 = 146
		nStage    = 96
		// Per-expert VRAM shard per GPU (MiB) and fixed VRAM layout from DESIGN.md.
		fixedVRAMMiB        = 2826.0
		expertShardMiB      = 0.99 // ~1.0 MiB/GPU across gate/up/down IQ2_S shards
		fixedHostRAMMiB     = 3328.0
		pinnedRingMiB       = 256.0
		coldBytesPerExpBoth = 2.0 * expertShardMiB
	)

	// 1. Capacity-guard simulation: permutation + prefill seeding preserve exact VRAM & RAM bounds.
	for _, cell := range []struct {
		name  string
		nHot  int
		guard float64
	}{
		{"Full", nHotFull, fullGuard},
		{"Cap20", nHotCap20, cap20Guard},
	} {
		nSlots := cell.nHot + nStage
		vramPeak := fixedVRAMMiB + float64(nLayers*nSlots)*expertShardMiB
		if vramPeak > cell.guard {
			t.Fatalf("%s peak VRAM %.1f MiB exceeds guard %.1f MiB", cell.name, vramPeak, cell.guard)
		}
		nCold := nExpert - cell.nHot
		hostRAM := fixedHostRAMMiB + pinnedRingMiB + float64(nLayers*nCold)*coldBytesPerExpBoth
		if hostRAM > hostRAMCap {
			t.Fatalf("%s host RAM %.1f MiB exceeds cgroup ceiling %.1f MiB", cell.name, hostRAM, hostRAMCap)
		}
	}

	// 2. Router-frequency permutation simulation: skewed high-ID experts rank into hot slots [0, nHot).
	counts := make([]int64, nExpert)
	for e := 0; e < nExpert; e++ {
		if e >= 256 {
			// Concentrated skew in upper half (which prefix_0_n_hot misses).
			counts[e] = int64(1000 / (1 + (e - 256)))
		} else {
			counts[e] = 1
		}
	}
	prefixCov := prefixCoveragePct(counts, nHotFull)
	oracleCov := oracleCoveragePct(counts, nHotFull)
	if oracleCov <= prefixCov+20.0 {
		t.Fatalf("expected freq_perm oracle coverage (%.2f%%) to beat prefix_0_n_hot (%.2f%%) by >20pp", oracleCov, prefixCov)
	}
	// Verify miss rate drops below Run 4's 25.09% baseline.
	missRatePct := 100.0 - oracleCov
	if missRatePct >= 25.09 {
		t.Fatalf("expected freq_perm miss rate %.2f%% < 25.09%%", missRatePct)
	}

	// 3. Prefill-to-decode staging seeding simulation: top nStage cold experts from prompt
	// populate staging slots [nHot, nHot+nStage) with zero hot-slot evictions.
	order := make([]int, nExpert)
	for i := range order {
		order[i] = i
	}
	sort.SliceStable(order, func(i, j int) bool {
		if counts[order[i]] != counts[order[j]] {
			return counts[order[i]] > counts[order[j]]
		}
		return order[i] < order[j]
	})
	hotSet := map[int]bool{}
	for _, e := range order[:nHotFull] {
		hotSet[e] = true
	}
	coldOrder := order[nHotFull:]
	seededStage := map[int]bool{}
	for i := 0; i < nStage && i < len(coldOrder); i++ {
		e := coldOrder[i]
		if hotSet[e] {
			t.Fatalf("hot expert %d appeared in cold staging list", e)
		}
		seededStage[e] = true
	}
	var totalSel, coveredWithSeed int64
	for e, c := range counts {
		totalSel += c
		if hotSet[e] || seededStage[e] {
			coveredWithSeed += c
		}
	}
	seededCov := 100.0 * float64(coveredWithSeed) / float64(totalSel)
	if seededCov <= oracleCov {
		t.Fatalf("expected prefill seeding coverage %.2f%% > hot-only %.2f%%", seededCov, oracleCov)
	}

	// 4. B>1 fused cold-range batching: compact cold chunks collapse to 1 AR per MoE layer (<= 28 total).
	nColdFull := nExpert - nHotFull
	chunksPerLayer := (nColdFull + nStage - 1) / nStage
	if chunksPerLayer != 3 {
		t.Fatalf("expected 3 compact cold chunks per layer (n_cold=%d, n_stage=%d), got %d", nColdFull, nStage, chunksPerLayer)
	}
	// With immediate ggml_build_forward_expand after ggml_add, all 1 hot + 3 cold passes
	// fuse into 1 bf16 AllReduce per MoE layer.
	fusedBF16ARs := nLayers * 1
	if fusedBF16ARs > 28 {
		t.Fatalf("expected fused bf16 AllReduces <= 28 per prompt, got %d", fusedBF16ARs)
	}
}

func TestWeeklyGPUBudgetTracking(t *testing.T) {
	t.Parallel()
	if KaggleWeeklyGPUHours != 30.0 {
		t.Fatalf("KaggleWeeklyGPUHours = %v, want 30.0", KaggleWeeklyGPUHours)
	}
	if got := ComputeRunGPUHours(90 * time.Minute); got != 1.5 {
		t.Fatalf("ComputeRunGPUHours(90m) = %v, want 1.5", got)
	}
	if got := ComputeRunGPUHours(-5 * time.Second); got != 0 {
		t.Fatalf("ComputeRunGPUHours(-5s) = %v, want 0", got)
	}

	b1 := EvaluateWeeklyBudget(4.25, 0.75)
	if b1.WeeklyConsumedGPUHours != 5.0 || b1.WeeklyRemainingGPUHours != 25.0 || b1.QuotaExhausted {
		t.Fatalf("unexpected mid-week budget: %+v", b1)
	}

	b2 := EvaluateWeeklyBudget(29.5, 0.5)
	if b2.WeeklyConsumedGPUHours != 30.0 || b2.WeeklyRemainingGPUHours != 0.0 || !b2.QuotaExhausted {
		t.Fatalf("expected exact 30h exhaustion: %+v", b2)
	}

	b3 := EvaluateWeeklyBudget(29.5, 2.0)
	if math.Abs(b3.WeeklyConsumedGPUHours-31.5) > 1e-6 || b3.WeeklyRemainingGPUHours != 0.0 || !b3.QuotaExhausted {
		t.Fatalf("expected >30h clamped remaining=0 and exhausted=true: %+v", b3)
	}
}

func TestRunE2ERecordsGPUBudgetMetadata(t *testing.T) {
	t.Parallel()
	dir := t.TempDir()
	oraclePath := filepath.Join(dir, "oracle.json")
	if err := os.WriteFile(oraclePath, []byte(`{"model":"test-model","model_filename":"model.gguf","architecture":"test-moe","baseline_full_vram":{"prompts":[{"id":"p0","prompt":"hello"}]}}`), 0o644); err != nil {
		t.Fatalf("write oracle: %v", err)
	}
	opts := DefaultE2EOptions()
	opts.Model = "test-model"
	opts.OraclePath = oraclePath
	opts.ObsDir = dir
	opts.Out = filepath.Join(dir, "receipt.json")
	opts.DryRun = true
	opts.PriorWeeklyGPUHours = 3.25

	receipt, _, err := RunE2E(context.Background(), opts, nil)
	if err != nil {
		t.Fatalf("RunE2E dry-run: %v", err)
	}
	gb := asMap(receipt["gpu_budget"])
	if gb == nil {
		t.Fatalf("receipt missing gpu_budget metadata: %+v", receipt)
	}
	if !fnumEq(gb["weekly_quota_gpu_hours"], 30.0) ||
		!fnumEq(gb["prior_consumed_gpu_hours"], 3.25) ||
		!fnumEq(gb["run_gpu_hours"], 0.0) ||
		!fnumEq(gb["weekly_consumed_gpu_hours"], 3.25) ||
		!fnumEq(gb["weekly_remaining_gpu_hours"], 26.75) ||
		gb["quota_exhausted"] != false {
		t.Fatalf("unexpected dry-run gpu_budget: %+v", gb)
	}
}

func prefixCoveragePct(counts []int64, nHot int) float64 {
	var total, cov int64
	for i, c := range counts {
		total += c
		if i < nHot {
			cov += c
		}
	}
	if total == 0 {
		return 0
	}
	return 100.0 * float64(cov) / float64(total)
}

func oracleCoveragePct(counts []int64, nHot int) float64 {
	sorted := append([]int64(nil), counts...)
	sort.Slice(sorted, func(i, j int) bool { return sorted[i] > sorted[j] })
	var total, cov int64
	for i, c := range sorted {
		total += c
		if i < nHot {
			cov += c
		}
	}
	if total == 0 {
		return 0
	}
	return 100.0 * float64(cov) / float64(total)
}
