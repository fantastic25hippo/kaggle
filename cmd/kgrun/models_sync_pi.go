package main

import (
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

const syncPiUsage = "usage: kgrun models sync-pi [--configs-dir configs] [--models-file path|--pi-dir dir] [--model id] [--ctx n] [--max-tokens n] [--kv-type f16] [--include-archived] [--dry-run] [--print-only]"

func runModelsSyncPi(args []string) int {
	fs := flag.NewFlagSet("models sync-pi", flag.ContinueOnError)
	configsDir := fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)")
	modelsFile := fs.String("models-file", "", "target Pi models.json (also $PI_MODELS_FILE; disables T3 profile auto-registration)")
	var piDir string
	fs.StringVar(&piDir, "pi-dir", "", "Pi agent directory containing models.json (explicit target)")
	fs.StringVar(&piDir, "agent-dir", "", "alias for --pi-dir")
	modelID := fs.String("model", "", "model ID for --ctx/--max-tokens overrides (default first exported model)")
	var ctx int
	fs.IntVar(&ctx, "ctx", 0, "override contextWindow for target model (integer >= 512)")
	fs.IntVar(&ctx, "context-length", 0, "alias for --ctx")
	maxTokens := fs.Int("max-tokens", 0, "override maxTokens for target model (integer >= 1 and <= contextWindow)")
	kvType := fs.String("kv-type", "", "optional KV cache type validation (must be f16)")
	includeArchived := fs.Bool("include-archived", false, "include archived models")
	dryRun := fs.Bool("dry-run", false, "validate and report planned targets without writing")
	printOnly := fs.Bool("print-only", false, "print the exported provider JSON without writing files")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return 0
		}
		return die(2, syncPiUsage)
	}
	if fs.NArg() > 0 {
		return die(2, syncPiUsage)
	}
	visited := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })
	if visited["models-file"] && *modelsFile == "" {
		return die(2, "kgrun models sync-pi: --models-file requires a path")
	}
	if (visited["pi-dir"] || visited["agent-dir"]) && piDir == "" {
		return die(2, "kgrun models sync-pi: --pi-dir requires a path")
	}
	if *modelsFile != "" && piDir != "" {
		return die(2, syncPiUsage)
	}
	targetFile := *modelsFile
	if piDir != "" {
		targetFile = filepath.Join(piDir, "models.json")
	}
	opts := config.SyncPiOptions{
		ConfigsDir:      *configsDir,
		ModelsFile:      targetFile,
		ModelID:         *modelID,
		ContextWindow:   ctx,
		MaxTokens:       *maxTokens,
		KVType:          *kvType,
		IncludeArchived: *includeArchived,
		DryRun:          *dryRun,
		PrintOnly:       *printOnly,
	}
	res, err := config.SyncPi(opts)
	if err != nil {
		return die(1, err)
	}
	if *printOnly {
		if len(res.ProviderJSON) > 0 {
			fmt.Fprintln(os.Stdout, string(res.ProviderJSON))
		}
		return 0
	}
	for _, w := range res.Warnings {
		stderrLog.Warn("kgrun models sync-pi: warning: " + w)
	}
	for _, t := range res.Targets {
		switch t.Status {
		case "created":
			fmt.Fprintf(os.Stdout, "kgrun models sync-pi: created %s with opt-in %s provider\n", t.Path, res.ProviderID)
		case "updated":
			fmt.Fprintf(os.Stdout, "kgrun models sync-pi: updated opt-in %s provider in %s (backup created)\n", res.ProviderID, t.Path)
		case "up-to-date":
			fmt.Fprintf(os.Stdout, "kgrun models sync-pi: %s provider already up to date in %s\n", res.ProviderID, t.Path)
		case "dry-run":
			fmt.Fprintf(os.Stdout, "kgrun models sync-pi: would update %s\n", t.Path)
		}
	}
	return 0
}
