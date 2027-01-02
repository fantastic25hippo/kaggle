package main

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/proxy"
)

var (
	cliStdout io.Writer = os.Stdout
	cliStderr io.Writer = os.Stderr
	version             = "dev"
)

const jsonOnlyFlagUsage = "output JSON (JSON-only; --json=false is unsupported)"

type cliCommand struct {
	name        string
	summary     string
	usage       string
	newFlagSet  func() *flag.FlagSet
	subcommands []cliCommand
	run         func(fullArgs, args []string) int
}

func kgrunCommands() []cliCommand {
	return []cliCommand{
		{
			name:       "serve",
			summary:    "Run local loopback proxy to Kaggle Jupyter backend",
			usage:      "kgrun serve [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildServeFlagSet(); return fs },
			run:        runServe,
		},
		{
			name:       "probe",
			summary:    "Probe Kaggle session health and remote environment",
			usage:      "kgrun probe [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildProbeFlagSet(); return fs },
			run:        runProbe,
		},
		{
			name:       "up",
			summary:    "Bootstrap remote engine and start local proxy",
			usage:      "kgrun up [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildUpFlagSet(); return fs },
			run:        func(_, args []string) int { return runUp(args) },
		},
		{
			name:       "save-url",
			summary:    "Save Kaggle proxy URL from stdin or clipboard to runtime file",
			usage:      "kgrun save-url",
			newFlagSet: buildSaveURLFlagSet,
			run:        func(_, args []string) int { return runSaveURL(args) },
		},
		{
			name:       "exec",
			summary:    "Execute a shell command on the remote Kaggle kernel",
			usage:      "kgrun exec [flags] [-- <cmd...>]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildExecFlagSet(); return fs },
			run:        runExec,
		},
		{
			name:       "logs",
			summary:    "Fetch or follow remote engine or local proxy logs",
			usage:      "kgrun logs [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildLogsFlagSet(); return fs },
			run:        runLogs,
		},
		{
			name:       "stop",
			summary:    "Stop remote engine, local proxy, and Jupyter server",
			usage:      "kgrun stop [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildStopFlagSet(); return fs },
			run:        runStop,
		},
		{
			name:       "status",
			summary:    "Report local proxy and remote kernel status",
			usage:      "kgrun status [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildStatusFlagSet(); return fs },
			run:        runStatus,
		},
		{
			name:    "models",
			summary: "Inspect and export model configurations",
			usage:   "kgrun models <list|ls|export-pi|sync-pi> [flags]",
			subcommands: []cliCommand{
				{
					name:       "list",
					summary:    "List configured models (alias: ls)",
					usage:      "kgrun models list [flags]",
					newFlagSet: func() *flag.FlagSet { fs, _ := buildModelsListFlagSet(); return fs },
					run:        func(_, args []string) int { return runModelsList(args) },
				},
				{
					name:       "export-pi",
					summary:    "Export Pi provider JSON to stdout",
					usage:      "kgrun models export-pi [flags]",
					newFlagSet: func() *flag.FlagSet { fs, _ := buildModelsExportPiFlagSet(); return fs },
					run:        func(_, args []string) int { return runModelsExportPi(args) },
				},
				{
					name:       "sync-pi",
					summary:    "Synchronize Pi provider configuration files",
					usage:      "kgrun models sync-pi [flags]",
					newFlagSet: func() *flag.FlagSet { fs, _ := buildModelsSyncPiFlagSet(); return fs },
					run:        func(_, args []string) int { return runModelsSyncPi(args) },
				},
			},
			run: func(_, args []string) int { return runModels(args) },
		},
		{
			name:       "build",
			summary:    "Build or restore remote engine binaries",
			usage:      "kgrun build [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildBuildFlagSet(); return fs },
			run:        func(_, args []string) int { return runBuild(args) },
		},
		{
			name:       "forensics",
			summary:    "Analyze T4X2_OBS_FORENSICS JSONL dumps",
			usage:      "kgrun forensics [flags] [path]",
			newFlagSet: buildForensicsFlagSet,
			run:        func(_, args []string) int { return runForensics(args) },
		},
		{
			name:       "qualify",
			summary:    "Run qualification profiles or verification suites",
			usage:      "kgrun qualify [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildQualifyFlagSet(); return fs },
			run:        runQualify,
		},
		{
			name:       "verify",
			summary:    "Run verification suite and collect qualification artifacts",
			usage:      "kgrun verify [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildVerifyFlagSet(); return fs },
			run:        runVerify,
		},
		{
			name:    "agents",
			summary: "Manage opt-in agent rules (AGENTS.md)",
			usage:   "kgrun agents <sync> [flags]",
			subcommands: []cliCommand{
				{
					name:       "sync",
					summary:    "Merge opt-in Kaggle GPU rule block into AGENTS.md",
					usage:      "kgrun agents sync [flags]",
					newFlagSet: func() *flag.FlagSet { fs, _ := buildAgentsSyncFlagSet(); return fs },
					run:        func(_, args []string) int { return runAgentsSync(args) },
				},
			},
			run: func(_, args []string) int { return runAgents(args) },
		},
		{
			name:       "help",
			summary:    "Show top-level or command-specific help",
			usage:      "kgrun help [command]",
			newFlagSet: buildHelpFlagSet,
			run:        runHelp,
		},
		{
			name:       "version",
			summary:    "Print kgrun version",
			usage:      "kgrun version",
			newFlagSet: buildVersionFlagSet,
			run:        runVersion,
		},
	}
}

func lookupKgrunCommand(name string) (cliCommand, bool) {
	for _, cmd := range kgrunCommands() {
		if cmd.name == name {
			return cmd, true
		}
	}
	return cliCommand{}, false
}

func topLevelUsageLine() string {
	cmds := kgrunCommands()
	names := make([]string, 0, len(cmds))
	for _, c := range cmds {
		names = append(names, c.name)
	}
	return "usage: kgrun <" + strings.Join(names, "|") + "> [flags]"
}

func isHelpArg(arg string) bool {
	return arg == "-h" || arg == "--help"
}

func printTopLevelUsage(w io.Writer) {
	fmt.Fprintf(w, "Usage: %s\n\nCommands:\n", strings.TrimPrefix(topLevelUsageLine(), "usage: "))
	for _, c := range kgrunCommands() {
		fmt.Fprintf(w, "  %-11s %s\n", c.name, c.summary)
	}
	fmt.Fprintln(w, "\nRun 'kgrun <command> --help' for command-specific flags.")
}

func printModelsUsage(w io.Writer) {
	fmt.Fprintln(w, "Usage: kgrun models <list|ls|export-pi|sync-pi> [flags]")
	fmt.Fprintln(w, "\nInspect and export model configurations.")
	fmt.Fprintln(w, "\nSubcommands:")
	if cmd, ok := lookupKgrunCommand("models"); ok {
		for _, sub := range cmd.subcommands {
			fmt.Fprintf(w, "  %-11s %s\n", sub.name, sub.summary)
		}
	}
	fmt.Fprintln(w, "\nRun 'kgrun models <subcommand> --help' for subcommand-specific flags.")
}

func printAgentsUsage(w io.Writer) {
	fmt.Fprintln(w, "Usage: kgrun agents <sync> [flags]")
	fmt.Fprintln(w, "\nManage opt-in agent rules (AGENTS.md).")
	fmt.Fprintln(w, "\nSubcommands:")
	if cmd, ok := lookupKgrunCommand("agents"); ok {
		for _, sub := range cmd.subcommands {
			fmt.Fprintf(w, "  %-11s %s\n", sub.name, sub.summary)
		}
	}
	fmt.Fprintln(w, "\nRun 'kgrun agents <subcommand> --help' for subcommand-specific flags.")
}

func buildHelpFlagSet() *flag.FlagSet {
	return flag.NewFlagSet("help", flag.ContinueOnError)
}

func buildVersionFlagSet() *flag.FlagSet {
	return flag.NewFlagSet("version", flag.ContinueOnError)
}

func runHelp(fullArgs, args []string) int {
	fs := buildHelpFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun help [command]", "Show top-level or command-specific help")
	if helped {
		return 0
	}
	if err != nil {
		return die(2, "usage: kgrun help [command]")
	}
	pos := fs.Args()
	if len(pos) == 0 {
		printTopLevelUsage(cliStdout)
		return 0
	}
	cmd, ok := lookupKgrunCommand(pos[0])
	if !ok {
		return die(2, fmt.Sprintf("unknown command %q; %s", pos[0], topLevelUsageLine()))
	}
	if len(pos) == 1 {
		return cmd.run(fullArgs, []string{"--help"})
	}
	if len(pos) == 2 && len(cmd.subcommands) > 0 {
		for _, sub := range cmd.subcommands {
			if sub.name == pos[1] || (cmd.name == "models" && sub.name == "list" && pos[1] == "ls") {
				return cmd.run(fullArgs, []string{pos[1], "--help"})
			}
		}
	}
	return die(2, "usage: kgrun help [command]")
}

func runVersion(_, args []string) int {
	fs := buildVersionFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun version", "Print kgrun version")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun version")
	}
	fmt.Fprintf(cliStdout, "kgrun %s\n", version)
	return 0
}

func printCommandUsage(w io.Writer, usage, summary string, fs *flag.FlagSet) {
	fmt.Fprintf(w, "Usage: %s\n", usage)
	if summary != "" {
		fmt.Fprintf(w, "\n%s\n", summary)
	}
	hasFlags := false
	if fs != nil {
		fs.VisitAll(func(*flag.Flag) { hasFlags = true })
	}
	if hasFlags {
		fmt.Fprintln(w, "\nFlags:")
		fs.SetOutput(w)
		fs.PrintDefaults()
	}
}

func parseKgrunFlags(fs *flag.FlagSet, args []string, usage, summary string) (bool, error) {
	return parseKgrunFlagsTo(cliStdout, fs, args, usage, summary)
}

func parseKgrunFlagsTo(w io.Writer, fs *flag.FlagSet, args []string, usage, summary string) (bool, error) {
	fs.SetOutput(io.Discard)
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			printCommandUsage(w, usage, summary, fs)
			return true, nil
		}
		return false, err
	}
	return false, nil
}

func requireJSONOnly(asJSON bool) int {
	if !asJSON {
		return die(2, "--json=false is not supported: this command only outputs JSON")
	}
	return 0
}

type serveFlags struct {
	listen, servedModel, pidfile *string
	kaInt, cInt, idleTimeout     *time.Duration
	readStdin                    *bool
	aliases                      *modelAliasFlag
}

func buildServeFlagSet() (*flag.FlagSet, serveFlags) {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	var aliases modelAliasFlag
	f := serveFlags{
		listen:      fs.String("listen", "127.0.0.1:18080", "loopback listen address"),
		kaInt:       fs.Duration("keepalive-interval", keepalive.DefaultInterval, "keep-alive interval"),
		cInt:        fs.Duration("keepalive-comment-interval", proxy.DefaultKeepAliveCommentInterval, "SSE comment interval"),
		idleTimeout: fs.Duration("idle-timeout", 0, "stop remote engine and exit after this duration of inference inactivity (0 disables)"),
		pidfile:     fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile path"),
		readStdin:   fs.Bool("read-stdin", false, "read Kaggle URL from stdin"),
		servedModel: fs.String("served-model", "", "active served model ID for request rewriting"),
		aliases:     &aliases,
	}
	fs.Var(&aliases, "model-alias", "repeatable model alias mapping (alias=target)")
	return fs, f
}

func buildSaveURLFlagSet() *flag.FlagSet {
	return flag.NewFlagSet("save-url", flag.ContinueOnError)
}

type upFlags struct {
	listen, configsDir, logPath, pidPath        *string
	fromClip, skipBoot, readStdin               *bool
	bootTO                                      *time.Duration
	model, engine, hardware, suite, kvType      *string
	ctxSize                                     *int
	force, reconf, collectGPU, saveStderr, json *bool
	installPi                                   *bool
	piDir                                       *string
	idleTimeout                                 *time.Duration
}

func buildUpFlagSet() (*flag.FlagSet, upFlags) {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	var ctxSize int
	fs.IntVar(&ctxSize, "ctx", 0, "context size override")
	fs.IntVar(&ctxSize, "context-length", 0, "alias for --ctx")
	var piDir string
	fs.StringVar(&piDir, "pi-dir", "", "Pi agent directory containing models.json (explicit target for --install-pi)")
	fs.StringVar(&piDir, "agent-dir", "", "alias for --pi-dir")
	return fs, upFlags{
		listen:      fs.String("listen", "127.0.0.1:18080", "loopback listen address"),
		configsDir:  fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		logPath:     fs.String("log", defaultRuntimeFile("kgrun.log", "/tmp/kgrun.log"), "local proxy log path"),
		pidPath:     fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile path"),
		fromClip:    fs.Bool("from-clipboard", false, "read Kaggle URL from clipboard"),
		skipBoot:    fs.Bool("skip-bootstrap", false, "skip remote probe/bootstrap"),
		readStdin:   fs.Bool("read-stdin", false, "read Kaggle URL from stdin"),
		bootTO:      fs.Duration("bootstrap-timeout", 3*time.Minute, "remote bootstrap timeout"),
		model:       fs.String("model", "", "model cartridge id"),
		engine:      fs.String("engine", "", "engine config id"),
		hardware:    fs.String("hardware", "", "hardware config id"),
		suite:       fs.String("suite", "", "suite config id"),
		kvType:      fs.String("kv-type", "", "KV cache dtype override"),
		ctxSize:     &ctxSize,
		installPi:   fs.Bool("install-pi", false, "sync Pi and T3 models.json during bring-up"),
		piDir:       &piDir,
		force:       fs.Bool("force", false, "force restart even if plan_sha256 matches"),
		reconf:      fs.Bool("reconfigure", false, "legacy alias for --force"),
		collectGPU:  fs.Bool("collect-gpu", false, "collect remote GPU/host telemetry during up"),
		saveStderr:  fs.Bool("save-stderr", false, "fetch engine stderr snippet even on clean READY"),
		json:        fs.Bool("json", true, jsonOnlyFlagUsage),
		idleTimeout: fs.Duration("idle-timeout", 0, "stop remote engine and exit after this duration of inference inactivity (0 disables)"),
	}
}

type modelsExportPiFlags struct {
	configsDir      *string
	includeArchived *bool
}

func buildModelsExportPiFlagSet() (*flag.FlagSet, modelsExportPiFlags) {
	fs := flag.NewFlagSet("models export-pi", flag.ContinueOnError)
	return fs, modelsExportPiFlags{
		configsDir:      fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		includeArchived: fs.Bool("include-archived", false, "include archived models"),
	}
}

func buildForensicsFlagSet() *flag.FlagSet {
	fs := flag.NewFlagSet("forensics", flag.ContinueOnError)
	_ = fs.Int("cap20-n-hot", 0, "optional Cap20 hot-slot budget for oracle/pp-ranked coverage")
	_ = fs.Float64("min-gain-pct", 10.0, "falsification gate threshold in percentage points")
	_ = fs.Bool("json", false, "emit machine-readable JSON instead of the human summary")
	_ = fs.String("remote", "", "captured remote forensics log path (alias for path)")
	return fs
}
