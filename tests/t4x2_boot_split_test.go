package tests

import (
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"testing"
)

type bootSplitInput struct {
	guardMiB          uint64
	usedGPUMiB        float64
	computeReserveMiB uint64
	perSlotBytes      uint64
	nExpertMax        int
	nUsedMax          int
	roleCapRowsEst    int
	stageCapOverride  int
}

type bootSplitResult struct {
	nSlots      int
	nHot        int
	nStage      int
	nCold       int
	coldPoolMiB float64
}

func computeBootSplit(in bootSplitInput) bootSplitResult {
	const mib = 1024.0 * 1024.0
	guardBytes := float64(in.guardMiB) * mib
	usedBytes := in.usedGPUMiB * mib
	reserveBytes := float64(in.computeReserveMiB) * mib
	avail := 0.0
	if guardBytes > usedBytes+reserveBytes {
		avail = guardBytes - usedBytes - reserveBytes
	}
	nSlots := 0
	if in.perSlotBytes > 0 && in.nExpertMax > 0 {
		byVRAM := int(avail / float64(in.perSlotBytes))
		if byVRAM > 1<<20 {
			byVRAM = 1 << 20
		}
		if byVRAM < in.nExpertMax {
			nSlots = byVRAM
		} else {
			nSlots = in.nExpertMax
		}
	}
	if nSlots < in.nUsedMax+2 {
		nSlots = in.nUsedMax + 2
	}
	var nStage, nHot int
	if nSlots >= in.nExpertMax {
		nSlots = in.nExpertMax
		nStage = 0
		nHot = in.nExpertMax
	} else {
		stageCap := in.nUsedMax + 6
		if stageCap < 16 {
			stageCap = 16
		}
		if in.stageCapOverride > 0 {
			stageCap = in.stageCapOverride
			if stageCap < in.nUsedMax {
				stageCap = in.nUsedMax
			}
		}
		nStage = stageCap
		if in.roleCapRowsEst < nStage {
			nStage = in.roleCapRowsEst
		}
		if nSlots-1 < nStage {
			nStage = nSlots - 1
		}
		if nStage < 0 {
			nStage = 0
		}
		nHot = nSlots - nStage
	}
	nCold := in.nExpertMax - nHot
	if nCold < 0 {
		nCold = 0
	}
	coldPoolMiB := float64(nCold) * float64(2*in.perSlotBytes) / mib
	return bootSplitResult{
		nSlots:      nSlots,
		nHot:        nHot,
		nStage:      nStage,
		nCold:       nCold,
		coldPoolMiB: coldPoolMiB,
	}
}

func TestT4x2BootSplitPatchAndMath(t *testing.T) {
	t.Parallel()

	patchPath := filepath.Join(repoRoot(t), "t4x2-kaggle-engine", "patches", "t4x2_tp_moe_cache.patch")
	raw, err := os.ReadFile(patchPath)
	if err != nil {
		t.Fatalf("read patch: %v", err)
	}
	text := string(raw)

	t.Run("patch_directives_and_telemetry", func(t *testing.T) {
		t.Parallel()
		for _, want := range []string{
			"res += 512u * model.hparams.n_layer_all;",
			`getenv("T4X2_COMPUTE_RESERVE_MIB")`,
			"size_t compute_reserve_mib = 1150;",
			"int n_stage_cap = std::max<int>(n_used_max + 6, 16);",
			`getenv("T4X2_N_STAGE_CAP")`,
			"T4X2_BOOT_SPLIT n_slots=%d n_hot=%d n_stage=%d n_cold=%d cold_pool_mib=%.2f",
			"T4X2_OBS_MOE gguf_fd_closed=%d",
		} {
			if !strings.Contains(text, want) {
				t.Errorf("patch missing expected directive %q", want)
			}
		}
		for _, forbidden := range []string{
			"res += 256u * model.hparams.n_layer_all;",
			"1450ull * 1024 * 1024",
			"n_slots_total / 3",
		} {
			if strings.Contains(text, forbidden) {
				t.Errorf("patch still contains legacy directive %q", forbidden)
			}
		}
	})

	t.Run("hunk_line_counts_match", func(t *testing.T) {
		t.Parallel()
		re := regexp.MustCompile(`^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@`)
		lines := strings.Split(strings.TrimRight(text, "\n"), "\n")
		inHunk := false
		var wantOld, wantNew, gotOld, gotNew, hunkLine int
		checkHunk := func() {
			if !inHunk {
				return
			}
			if gotOld != wantOld || gotNew != wantNew {
				t.Errorf("patch hunk at line %d: header expects -%d/+%d lines, got -%d/+%d", hunkLine, wantOld, wantNew, gotOld, gotNew)
			}
			inHunk = false
		}
		parseCount := func(s string) int {
			if s == "" {
				return 1
			}
			v, _ := strconv.Atoi(s)
			return v
		}
		for i, line := range lines {
			switch {
			case strings.HasPrefix(line, "diff --git "):
				checkHunk()
			case strings.HasPrefix(line, "@@ "):
				checkHunk()
				m := re.FindStringSubmatch(line)
				if m == nil {
					t.Fatalf("malformed hunk header at line %d: %s", i+1, line)
				}
				wantOld = parseCount(m[2])
				wantNew = parseCount(m[4])
				gotOld, gotNew = 0, 0
				hunkLine = i + 1
				inHunk = true
			case inHunk:
				if strings.HasPrefix(line, "+") {
					gotNew++
				} else if strings.HasPrefix(line, "-") {
					gotOld++
				} else if strings.HasPrefix(line, " ") {
					gotOld++
					gotNew++
				}
			}
		}
		checkHunk()
	})

	t.Run("split_math_full_cap20_and_clamps", func(t *testing.T) {
		t.Parallel()
		// Measured per-slot bank footprint from run4_phase3_receipt.json:
		// 10390.09 MiB / 373 slots = 27.85547 MiB/slot.
		perSlotBytes := uint64(math.Round(10390.09 / 373.0 * 1024.0 * 1024.0))

		full := computeBootSplit(bootSplitInput{
			guardMiB: 13887, usedGPUMiB: 2044.88, computeReserveMiB: 1150,
			perSlotBytes: perSlotBytes, nExpertMax: 512, nUsedMax: 10, roleCapRowsEst: 128,
		})
		if full.nStage != 16 || full.nHot != 367 || full.nCold != 145 || full.coldPoolMiB > 8636.0 {
			t.Fatalf("Full split mismatch: %+v (want nStage=16 nHot=367 nCold=145 coldPoolMiB<=8636)", full)
		}

		cap20 := computeBootSplit(bootSplitInput{
			guardMiB: 9600, usedGPUMiB: 2044.88, computeReserveMiB: 1150,
			perSlotBytes: perSlotBytes, nExpertMax: 512, nUsedMax: 10, roleCapRowsEst: 128,
		})
		if cap20.nStage != 16 || cap20.nHot != 213 || cap20.nCold != 299 || cap20.coldPoolMiB > 17215.0 {
			t.Fatalf("Cap20 split mismatch: %+v (want nStage=16 nHot=213 nCold=299 coldPoolMiB<=17215)", cap20)
		}
		if passes := (cap20.nCold + cap20.nStage - 1) / cap20.nStage; passes != 19 {
			t.Fatalf("Cap20 cold prefill passes = %d, want 19", passes)
		}

		largeTopK := computeBootSplit(bootSplitInput{
			guardMiB: 13887, usedGPUMiB: 2044.88, computeReserveMiB: 1150,
			perSlotBytes: perSlotBytes, nExpertMax: 512, nUsedMax: 16, roleCapRowsEst: 128,
		})
		if largeTopK.nStage != 22 {
			t.Fatalf("large top-k nStage = %d, want 22 (n_used_max + 6)", largeTopK.nStage)
		}

		ringClamped := computeBootSplit(bootSplitInput{
			guardMiB: 13887, usedGPUMiB: 2044.88, computeReserveMiB: 1150,
			perSlotBytes: perSlotBytes, nExpertMax: 512, nUsedMax: 10, roleCapRowsEst: 12,
		})
		if ringClamped.nStage != 12 {
			t.Fatalf("ring-clamped nStage = %d, want 12", ringClamped.nStage)
		}

		override := computeBootSplit(bootSplitInput{
			guardMiB: 13887, usedGPUMiB: 2044.88, computeReserveMiB: 1450,
			perSlotBytes: perSlotBytes, nExpertMax: 512, nUsedMax: 10, roleCapRowsEst: 128, stageCapOverride: 48,
		})
		if override.nSlots != 373 || override.nStage != 48 || override.nHot != 325 {
			t.Fatalf("env override split mismatch: %+v (want nSlots=373 nStage=48 nHot=325)", override)
		}
	})
}
