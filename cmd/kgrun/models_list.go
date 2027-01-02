package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"slices"
	"strings"
	"text/tabwriter"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

const modelsListUsage = "usage: kgrun models list [--configs-dir configs] [--include-archived] [--engine id] [--json]"

type modelListRow struct {
	ID                string   `json:"id"`
	DisplayName       string   `json:"display_name"`
	Status            string   `json:"status"`
	CompatibleEngines []string `json:"compatible_engines"`
	RecommendedNCtx   int      `json:"recommended_n_ctx"`
	MaxVRAMPerGPUMiB  int      `json:"max_vram_per_gpu_mib"`
	Default           bool     `json:"default"`
}

type modelsListFlags struct {
	configsDir, engineFilter *string
	includeArchived, asJSON  *bool
}

func buildModelsListFlagSet() (*flag.FlagSet, modelsListFlags) {
	fs := flag.NewFlagSet("models list", flag.ContinueOnError)
	return fs, modelsListFlags{
		configsDir:      fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or configs)"),
		includeArchived: fs.Bool("include-archived", false, "include archived models from configs/models/archive/"),
		engineFilter:    fs.String("engine", "", "filter models compatible with this engine ID"),
		asJSON:          fs.Bool("json", false, "output JSON array"),
	}
}

func runModelsList(args []string) int {
	return runModelsListTo(cliStdout, args)
}

func runModelsListTo(w io.Writer, args []string) int {
	fs, f := buildModelsListFlagSet()
	helped, err := parseKgrunFlagsTo(w, fs, args, "kgrun models list [flags]", "List configured models (alias: ls)")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, modelsListUsage)
	}
	configsDir, includeArchived, engineFilter, asJSON := f.configsDir, f.includeArchived, f.engineFilter, f.asJSON
	cfgDir := strings.TrimSpace(*configsDir)
	if cfgDir == "" {
		cfgDir = strings.TrimSpace(os.Getenv("KGRUN_CONFIGS_DIR"))
	}
	if cfgDir == "" {
		cfgDir = "configs"
	}
	bundle, err := config.Load(cfgDir, config.LoadOptions{IncludeArchived: *includeArchived})
	if err != nil {
		return die(1, err)
	}
	defaultModel := ""
	if bundle.Defaults.DefaultModel != nil {
		defaultModel = *bundle.Defaults.DefaultModel
	}
	engine := strings.TrimSpace(*engineFilter)
	rows := make([]modelListRow, 0, len(bundle.Models))
	for _, m := range bundle.Models {
		if engine != "" && !slices.Contains(m.CompatibleEngines, engine) {
			continue
		}
		engines := make([]string, len(m.CompatibleEngines))
		copy(engines, m.CompatibleEngines)
		rows = append(rows, modelListRow{
			ID:                m.ID,
			DisplayName:       m.DisplayName,
			Status:            m.Status,
			CompatibleEngines: engines,
			RecommendedNCtx:   m.MemoryBudget.RecommendedNCtx,
			MaxVRAMPerGPUMiB:  m.MemoryBudget.MaxVRAMPerGPUMiB,
			Default:           defaultModel != "" && m.ID == defaultModel,
		})
	}
	slices.SortFunc(rows, func(a, b modelListRow) int {
		return strings.Compare(a.ID, b.ID)
	})
	if *asJSON {
		enc := json.NewEncoder(w)
		enc.SetEscapeHTML(false)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rows); err != nil {
			return die(1, err)
		}
		return 0
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	_, _ = fmt.Fprintln(tw, "ID\tDISPLAY_NAME\tSTATUS\tENGINES\tREC_CTX\tMAX_VRAM_MIB\tDEFAULT")
	for _, r := range rows {
		defMark := "-"
		if r.Default {
			defMark = "*"
		}
		_, _ = fmt.Fprintf(tw, "%s\t%s\t%s\t%s\t%d\t%d\t%s\n",
			r.ID, r.DisplayName, r.Status, strings.Join(r.CompatibleEngines, ","), r.RecommendedNCtx, r.MaxVRAMPerGPUMiB, defMark)
	}
	if err := tw.Flush(); err != nil {
		return die(1, err)
	}
	return 0
}
