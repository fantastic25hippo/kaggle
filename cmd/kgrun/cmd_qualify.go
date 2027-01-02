package main

import (
	"context"
	"flag"
	"fmt"
	"os"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

// runQualifyProfile is the laptop E2E orchestrator entry (Go port of
// verify_e2e.py main): --profile phase2|phase3 selects the 9-clause
// qualification profile, --dry-run validates config/oracle and emits
// the receipt skeleton without spawning anything. Live runs delegate
// backend execution to the staged on-VM `kgrun-vm qualify-vm`.
// verify_e2e.py is deleted only after the live A/B parity gate passes.
func runQualifyProfile(args []string) int {
	fs := flag.NewFlagSet("qualify", flag.ContinueOnError)
	profile := fs.String("profile", "", "qualification profile (phase2|phase3)")
	dryRun := fs.Bool("dry-run", false, "validate config/oracle and emit receipt without spawning")
	model := fs.String("model", "", "model id, arch, or oracle model name (default: configs/defaults.json)")
	mode := fs.String("mode", "full", "parity reference tier (full|cap)")
	out := fs.String("out", "", "JSON receipt output path (default: <obs-dir>/receipt.json)")
	obsDir := fs.String("obs-dir", "", "telemetry/receipt directory (default: temp dir)")
	oracle := fs.String("oracle", "", "explicit oracle JSON path")
	oracleDir := fs.String("oracle-dir", "", "directory containing oracles/*.json")
	hwCfg := fs.String("hardware-config", "", "path to configs/hardware/t4x2.json")
	ringMiB := fs.Int("ring-mib", 1280, "pinned staging ring MiB (<=3072)")
	repeats := fs.Int("repeats", 3, "interleaved A/B/A repeat count (must be >=3)")
	capVRAM := fs.Int("cap-vram-mib", 0, "candidate cap VRAM MiB (0 with --mode cap selects 20000)")
	vmBin := fs.String("vm-bin", "", "staged kgrun-vm path for qualify-vm (default: $KGRUN_VM_BIN or PATH)")
	configsDir := fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)")
	engine := fs.String("t4x2-engine", "", "optional t4x2-engine binary for plan-only launch args")
	backend := fs.String("backend", "", "path to patched t4x2-llama-server (B/candidate)")
	dumpLayer := fs.String("dump-layer", "", "candidate layer dump file/dir")
	dumpLayerRef := fs.String("dump-layer-ref", "", "reference layer dump file/dir for parity diff")
	// Shared verify flags accepted (and ignored) when --profile
	// delegates here from runVerify, so one invocation parses cleanly.
	_ = fs.String("suite", "", "")
	_ = fs.String("engine", "", "")
	_ = fs.String("hardware", "", "")
	_ = fs.String("nsys", "auto", "")
	_ = fs.String("proxy-url", "http://127.0.0.1:18080", "")
	_ = fs.Bool("json", true, "")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun qualify --profile phase2|phase3 [--dry-run] [--model id] [--mode full|cap] [--out path] [--obs-dir dir] [--vm-bin path]")
	}
	if *profile != "phase2" && *profile != "phase3" {
		return die(2, "invalid --profile (expected phase2|phase3)")
	}
	resolvedConfigsDir := config.ResolveConfigsDir(*configsDir)
	resolvedModel := *model
	if resolvedModel == "" {
		var err error
		resolvedModel, err = qualify.ResolveDefaultModel(resolvedConfigsDir)
		if err != nil {
			return die(2, fmt.Sprintf("missing --model (and could not resolve default_model from %s/defaults.json: %v)", resolvedConfigsDir, err))
		}
	}
	opts := qualify.DefaultE2EOptions()
	opts.PhaseProfile = *profile
	opts.DryRun = *dryRun
	opts.Model = resolvedModel
	opts.Mode = *mode
	opts.Out = *out
	opts.ObsDir = *obsDir
	opts.OraclePath = *oracle
	opts.OracleDir = *oracleDir
	opts.HardwareConfig = *hwCfg
	opts.RingMiB = *ringMiB
	opts.Repeats = *repeats
	opts.CapVRAMMiB = *capVRAM
	opts.VMBinPath = *vmBin
	opts.ConfigsDir = resolvedConfigsDir
	opts.T4X2Engine = *engine
	opts.Backend = *backend
	opts.DumpLayer = *dumpLayer
	opts.DumpLayerRef = *dumpLayerRef
	ctx := context.Background()
	receipt, code, err := qualify.RunE2E(ctx, opts, nil)
	if receipt != nil {
		fmt.Fprintf(os.Stderr, "verify_e2e: ok=%v phase_profile=%s receipt=%s\n",
			receipt["ok"], receipt["phase_profile"], receipt["receipt_path"])
		if werr := writeJSON(receipt); werr != nil {
			return die(1, werr)
		}
	}
	if err != nil {
		return die(code, err)
	}
	return code
}
