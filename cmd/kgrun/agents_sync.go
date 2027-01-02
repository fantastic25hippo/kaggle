package main

import (
	"flag"
	"fmt"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

const agentsSyncUsage = "usage: kgrun agents sync [--file path] [--dry-run] [--print-only]"

type agentsSyncFlags struct {
	file              *string
	dryRun, printOnly *bool
}

func buildAgentsSyncFlagSet() (*flag.FlagSet, agentsSyncFlags) {
	fs := flag.NewFlagSet("agents sync", flag.ContinueOnError)
	return fs, agentsSyncFlags{
		file:      fs.String("file", "", "target AGENTS.md path (default ${XDG_CONFIG_HOME:-~/.config}/opencode/AGENTS.md)"),
		dryRun:    fs.Bool("dry-run", false, "validate and report planned target without writing"),
		printOnly: fs.Bool("print-only", false, "print the sentinel-fenced AGENTS.md rule block without writing files"),
	}
}

func runAgents(args []string) int {
	if len(args) < 1 {
		printAgentsUsage(cliStderr)
		return 2
	}
	if isHelpArg(args[0]) {
		printAgentsUsage(cliStdout)
		return 0
	}
	switch args[0] {
	case "sync":
		return runAgentsSync(args[1:])
	default:
		return die(2, "usage: kgrun agents <sync> [...]")
	}
}

func runAgentsSync(args []string) int {
	fs, f := buildAgentsSyncFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun agents sync [flags]", "Merge opt-in Kaggle GPU rule block into AGENTS.md")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, agentsSyncUsage)
	}
	visited := map[string]bool{}
	fs.Visit(func(fl *flag.Flag) { visited[fl.Name] = true })
	if visited["file"] && strings.TrimSpace(*f.file) == "" {
		return die(2, "kgrun agents sync: --file requires a path")
	}
	res, err := config.SyncAgents(config.SyncAgentsOptions{
		File:      *f.file,
		DryRun:    *f.dryRun,
		PrintOnly: *f.printOnly,
	})
	if err != nil {
		return die(1, err)
	}
	if *f.printOnly {
		fmt.Fprintln(cliStdout, res.RuleBlock)
		return 0
	}
	switch res.Status {
	case "created":
		fmt.Fprintf(cliStdout, "kgrun agents sync: created %s with opt-in Kaggle rule block\n", res.Path)
	case "updated":
		fmt.Fprintf(cliStdout, "kgrun agents sync: updated opt-in Kaggle rule block in %s (backup created)\n", res.Path)
	case "up-to-date":
		fmt.Fprintf(cliStdout, "kgrun agents sync: opt-in Kaggle rule block already up to date in %s\n", res.Path)
	case "dry-run":
		fmt.Fprintf(cliStdout, "kgrun agents sync: would update %s\n", res.Path)
	}
	return 0
}
