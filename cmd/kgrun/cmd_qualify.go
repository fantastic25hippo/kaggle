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
const (
	qualifyUsage        = "usage: kgrun qualify <profile|suite> [flags] (use 'kgrun qualify profile' for 9-clause profiles or 'kgrun qualify suite' for verification suites)"
	qualifyProfileUsage = "usage: kgrun qualify profile --profile phase2|phase3 [--dry-run] [--model id] [--mode full|cap] [--receipt-out path] [--obs-dir dir] [--local-vm-bin path]"
)

type qualifyProfileFlags struct {
	profile, model, mode, out, obsDir, oracle, oracleDir, hwCfg *string
	ringMiB, repeats, capVRAM                                   *int
	vmBin, configsDir, engine, backend, dumpLayer, dumpLayerRef *string
	dryRun, asJSON                                              *bool
}

func buildQualifyProfileFlagSet() (*flag.FlagSet, qualifyProfileFlags) {
	fs := flag.NewFlagSet("qualify profile", flag.ContinueOnError)
	var outPath string
	fs.StringVar(&outPath, "receipt-out", "", "JSON receipt output file path (default: <obs-dir>/receipt.json)")
	fs.StringVar(&outPath, "out", "", "alias for --receipt-out (JSON receipt file path; rejects existing directories)")
	var localVMBin string
	fs.StringVar(&localVMBin, "local-vm-bin", "", "local kgrun-vm binary path for qualify-vm (default: $KGRUN_VM_BIN or PATH)")
	fs.StringVar(&localVMBin, "vm-bin", "", "alias for --local-vm-bin")
	f := qualifyProfileFlags{
		profile:      fs.String("profile", "", "qualification profile (phase2|phase3)"),
		dryRun:       fs.Bool("dry-run", false, "validate config/oracle and emit receipt without spawning"),
		model:        fs.String("model", "", "model id, arch, or oracle model name (default: configs/defaults.json)"),
		mode:         fs.String("mode", "full", "parity reference tier (full|cap)"),
		out:          &outPath,
		obsDir:       fs.String("obs-dir", "", "telemetry/receipt directory (default: temp dir)"),
		oracle:       fs.String("oracle", "", "explicit oracle JSON path"),
		oracleDir:    fs.String("oracle-dir", "", "directory containing oracles/*.json"),
		hwCfg:        fs.String("hardware-config", "", "path to hardware config JSON"),
		ringMiB:      fs.Int("ring-mib", 1280, "pinned staging ring MiB (<=3072)"),
		repeats:      fs.Int("repeats", 3, "interleaved A/B/A repeat count (must be >=3)"),
		capVRAM:      fs.Int("cap-vram-mib", 0, "candidate cap VRAM MiB (0 with --mode cap selects 20000)"),
		vmBin:        &localVMBin,
		configsDir:   fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		engine:       fs.String("t4x2-engine", "", "optional t4x2-engine binary for plan-only launch args"),
		backend:      fs.String("backend", "", "path to patched candidate engine binary"),
		dumpLayer:    fs.String("dump-layer", "", "candidate layer dump file/dir"),
		dumpLayerRef: fs.String("dump-layer-ref", "", "reference layer dump file/dir for parity diff"),
		asJSON:       fs.Bool("json", true, jsonOnlyFlagUsage),
	}
	return fs, f
}

func runQualify(fullArgs, args []string) int {
	if len(args) < 1 {
		return die(2, qualifyUsage)
	}
	if isHelpArg(args[0]) {
		printQualifyUsage(stdoutWriter())
		return 0
	}
	switch args[0] {
	case "profile":
		return runQualifyProfile(args[1:])
	case "suite":
		return runQualifySuite(fullArgs, args[1:])
	default:
		return die(2, fmt.Sprintf("unknown qualify subcommand %q; %s", args[0], qualifyUsage))
	}
}

func runQualifyProfile(args []string) int {
	fs, f := buildQualifyProfileFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun qualify profile [flags]", "Run 9-clause E2E qualification profile (phase2|phase3)")
	if helped {
		return 0
	}
	if err != nil {
		return die(2, fmt.Sprintf("%v\n%s", err, qualifyProfileUsage))
	}
	if fs.NArg() > 0 {
		return die(2, qualifyProfileUsage)
	}
	return runQualifyWithFlags(f)
}

func runQualifyWithFlags(f qualifyProfileFlags) int {
	if code := requireJSONOnly(*f.asJSON); code != 0 {
		return code
	}
	profile, dryRun, model, mode := f.profile, f.dryRun, f.model, f.mode
	out, obsDir, oracle, oracleDir, hwCfg := f.out, f.obsDir, f.oracle, f.oracleDir, f.hwCfg
	ringMiB, repeats, capVRAM, vmBin, configsDir := f.ringMiB, f.repeats, f.capVRAM, f.vmBin, f.configsDir
	engine, backend, dumpLayer, dumpLayerRef := f.engine, f.backend, f.dumpLayer, f.dumpLayerRef
	if *profile != "phase2" && *profile != "phase3" {
		return die(2, "invalid --profile (expected phase2|phase3)")
	}
	if *out != "" {
		if info, err := os.Stat(*out); err == nil && info.IsDir() {
			return die(2, fmt.Sprintf("invalid --receipt-out/--out %q: path is an existing directory; pass a JSON file path (or use 'kgrun qualify suite --out-dir' for artifact directories)", *out))
		}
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
