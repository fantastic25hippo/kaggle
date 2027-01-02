package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

// runQualifyProfile is the laptop E2E orchestrator entry (Go port of
// verify_e2e.py main): --profile phase2|phase3 selects the 9-clause
// qualification profile, --dry-run validates config/oracle and emits
// the receipt skeleton without spawning anything. Live runs delegate
// backend execution to the staged on-VM `kgrun-vm qualify-vm`.
const qualifyUsage = "usage: kgrun qualify [--profile phase2|phase3] [--dry-run] [--model id] [--mode full|cap] [--out path] [--obs-dir dir] [--vm-bin path]"

type qualifyFlags struct {
	profile, model, mode, out, obsDir, oracle, oracleDir, hwCfg *string
	ringMiB, repeats, capVRAM                                   *int
	vmBin, configsDir, engine, backend, dumpLayer, dumpLayerRef *string
	dryRun, asJSON                                              *bool
}

func buildQualifyFlagSet() (*flag.FlagSet, qualifyFlags) {
	fs := flag.NewFlagSet("qualify", flag.ContinueOnError)
	f := qualifyFlags{
		profile:      fs.String("profile", "", "qualification profile (phase2|phase3); omit to run verification suite"),
		dryRun:       fs.Bool("dry-run", false, "validate config/oracle and emit receipt without spawning"),
		model:        fs.String("model", "", "model id, arch, or oracle model name (default: configs/defaults.json)"),
		mode:         fs.String("mode", "full", "parity reference tier (full|cap)"),
		out:          fs.String("out", "", "JSON receipt output path or artifact directory"),
		obsDir:       fs.String("obs-dir", "", "telemetry/receipt directory (default: temp dir)"),
		oracle:       fs.String("oracle", "", "explicit oracle JSON path"),
		oracleDir:    fs.String("oracle-dir", "", "directory containing oracles/*.json"),
		hwCfg:        fs.String("hardware-config", "", "path to hardware config JSON"),
		ringMiB:      fs.Int("ring-mib", 1280, "pinned staging ring MiB (<=3072)"),
		repeats:      fs.Int("repeats", 3, "interleaved A/B/A repeat count (must be >=3)"),
		capVRAM:      fs.Int("cap-vram-mib", 0, "candidate cap VRAM MiB (0 with --mode cap selects 20000)"),
		vmBin:        fs.String("vm-bin", "", "staged kgrun-vm path for qualify-vm (default: $KGRUN_VM_BIN or PATH)"),
		configsDir:   fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		engine:       fs.String("t4x2-engine", "", "optional t4x2-engine binary for plan-only launch args"),
		backend:      fs.String("backend", "", "path to patched candidate engine binary"),
		dumpLayer:    fs.String("dump-layer", "", "candidate layer dump file/dir"),
		dumpLayerRef: fs.String("dump-layer-ref", "", "reference layer dump file/dir for parity diff"),
	}
	// Shared verify flags accepted for compatibility with verify delegation.
	_ = fs.String("suite", "", "verification suite id (used when --profile is omitted)")
	_ = fs.String("engine", "", "engine config id (used when --profile is omitted)")
	_ = fs.String("hardware", "", "hardware config id (used when --profile is omitted)")
	_ = fs.String("nsys", "auto", "nsys profiling mode: auto|on|off (used when --profile is omitted)")
	_ = fs.String("proxy-url", "http://127.0.0.1:18080", "loopback proxy base URL (used when --profile is omitted)")
	f.asJSON = fs.Bool("json", true, jsonOnlyFlagUsage)
	return fs, f
}

func runQualify(fullArgs, args []string) int {
	fs, f := buildQualifyFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun qualify [flags]", "Run qualification profiles or verification suites")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, qualifyUsage)
	}
	if *f.profile == "" {
		return runVerify(fullArgs, args)
	}
	return runQualifyWithFlags(f)
}

func runQualifyProfile(args []string) int {
	fs, f := buildQualifyFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun qualify [flags]", "Run qualification profiles or verification suites")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, qualifyUsage)
	}
	return runQualifyWithFlags(f)
}

func runQualifyWithFlags(f qualifyFlags) int {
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
	var secret *secreturl.SecretURL
	if !*dryRun {
		var err error
		secret, err = secreturl.Resolve(secreturl.ResolveOptions{})
		if err != nil {
			return die(1, err)
		}
		var stop context.CancelFunc
		ctx, stop = signal.NotifyContext(ctx, syscall.SIGINT, syscall.SIGTERM)
		defer stop()
		hc := secret.HTTPClient(nil, 2*time.Minute)
		jc := jws.New(secret, hc)
		kid, err := jc.EnsureKernel(ctx)
		if err != nil {
			return die(1, secret.ScrubError(err))
		}
		opts.JWS = jc
		opts.KernelID = kid
	}
	receipt, code, err := qualify.RunE2E(ctx, opts, nil)
	scrub := func(e error) error {
		if secret != nil {
			return secret.ScrubError(e)
		}
		return e
	}
	if receipt != nil {
		fmt.Fprintf(os.Stderr, "verify_e2e: ok=%v phase_profile=%s receipt=%s\n",
			receipt["ok"], receipt["phase_profile"], receipt["receipt_path"])
		if werr := writeJSON(receipt); werr != nil {
			return die(1, scrub(werr))
		}
	}
	if err != nil {
		return die(code, scrub(err))
	}
	return code
}
