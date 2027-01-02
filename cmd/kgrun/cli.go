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
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

var cliStdout io.Writer

func stdoutWriter() io.Writer {
	if cliStdout != nil {
		return cliStdout
	}
	return os.Stdout
}

const jsonFlagUsage = "output JSON (set --json=false for readable text)"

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
			usage:      "kgrun save-url [flags]",
			newFlagSet: func() *flag.FlagSet { fs, _ := buildSaveURLFlagSet(); return fs },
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
			newFlagSet: func() *flag.FlagSet { fs, _ := buildForensicsFlagSet(); return fs },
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
	return parseKgrunFlagsTo(stdoutWriter(), fs, args, usage, summary)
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

type urlInputFlags struct {
	readStdin     *bool
	fromClipboard *bool
}

func registerURLInputFlags(fs *flag.FlagSet) urlInputFlags {
	return urlInputFlags{
		readStdin:     fs.Bool("read-stdin", false, "read Kaggle URL from stdin"),
		fromClipboard: fs.Bool("from-clipboard", false, "read Kaggle URL from clipboard"),
	}
}

func resolveSecretURL(fullArgs []string, u urlInputFlags) (*secreturl.SecretURL, string, error) {
	var clipTool string
	var clipFn func() (*secreturl.SecretURL, error)
	if u.fromClipboard != nil && *u.fromClipboard {
		clipFn = func() (*secreturl.SecretURL, error) {
			raw, t, ok, ce := clipIO("")
			if !ok || ce != nil {
				return nil, nil
			}
			parsed, pe := secreturl.Parse(raw)
			if pe != nil {
				return nil, nil
			}
			clipTool = t
			return parsed, nil
		}
	}
	readStdin := u.readStdin != nil && *u.readStdin
	sec, err := secreturl.Resolve(secreturl.ResolveOptions{
		Args:      fullArgs,
		Clipboard: clipFn,
		ReadStdin: readStdin,
		Stdin:     os.Stdin,
	})
	return sec, clipTool, err
}

func clearClipboardIfUsed(clipTool string) {
	if clipTool != "" {
		_, _, _, _ = clipIO(clipTool)
	}
}

// reorderFlagArgs moves flag tokens ahead of positional arguments so stdlib
// flag.FlagSet can parse invocations such as "kgrun forensics path --json".
func reorderFlagArgs(fs *flag.FlagSet, args []string) []string {
	flags := make([]string, 0, len(args))
	positionals := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		arg := args[i]
		if arg == "--" {
			positionals = append(positionals, args[i:]...)
			break
		}
		if !strings.HasPrefix(arg, "-") || arg == "-" {
			positionals = append(positionals, arg)
			continue
		}
		flags = append(flags, arg)
		if strings.Contains(arg, "=") {
			continue
		}
		name := strings.TrimPrefix(arg, "-")
		name = strings.TrimPrefix(name, "-")
		if fl := fs.Lookup(name); fl != nil {
			type boolFlagger interface{ IsBoolFlag() bool }
			if bf, ok := fl.Value.(boolFlagger); !ok || !bf.IsBoolFlag() {
				if i+1 < len(args) {
					i++
					flags = append(flags, args[i])
				}
			}
		}
	}
	return append(flags, positionals...)
}

type serveFlags struct {
	listen, servedModel, pidfile *string
	kaInt, cInt, idleTimeout     *time.Duration
	urlInput                     urlInputFlags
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
		urlInput:    registerURLInputFlags(fs),
		servedModel: fs.String("served-model", "", "active served model ID for request rewriting"),
		aliases:     &aliases,
	}
	fs.Var(&aliases, "model-alias", "repeatable model alias mapping (alias=target)")
	return fs, f
}

type saveURLFlags struct {
	asJSON *bool
}

func buildSaveURLFlagSet() (*flag.FlagSet, saveURLFlags) {
	fs := flag.NewFlagSet("save-url", flag.ContinueOnError)
	return fs, saveURLFlags{
		asJSON: fs.Bool("json", true, jsonFlagUsage),
	}
}

type upFlags struct {
	listen, configsDir, logPath, pidPath        *string
	urlInput                                    urlInputFlags
	skipBoot                                    *bool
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
		urlInput:    registerURLInputFlags(fs),
		skipBoot:    fs.Bool("skip-bootstrap", false, "skip remote probe/bootstrap"),
		bootTO:      fs.Duration("bootstrap-timeout", 3*time.Minute, "remote bootstrap timeout"),
		model:       fs.String("model", "", "model config ID"),
		engine:      fs.String("engine", "", "engine config id"),
		hardware:    fs.String("hardware", "", "hardware config id"),
		suite:       fs.String("suite", "", "suite config id"),
		kvType:      fs.String("kv-type", "", "KV cache dtype override"),
		ctxSize:     &ctxSize,
		installPi:   fs.Bool("install-pi", false, "sync Pi and T3 models.json during bring-up"),
		piDir:       &piDir,
		force:       fs.Bool("force", false, "force restart even if the current configuration already matches"),
		reconf:      fs.Bool("reconfigure", false, "legacy alias for --force"),
		collectGPU:  fs.Bool("collect-gpu", false, "collect remote GPU/host telemetry during up"),
		saveStderr:  fs.Bool("save-stderr", false, "fetch engine stderr snippet even on clean READY"),
		json:        fs.Bool("json", true, jsonFlagUsage),
		idleTimeout: fs.Duration("idle-timeout", 0, "stop remote engine and exit after this duration of inference inactivity (0 disables)"),
	}
}

type modelsExportPiFlags struct {
	configsDir      *string
	includeArchived *bool
	asJSON          *bool
}

func buildModelsExportPiFlagSet() (*flag.FlagSet, modelsExportPiFlags) {
	fs := flag.NewFlagSet("models export-pi", flag.ContinueOnError)
	return fs, modelsExportPiFlags{
		configsDir:      fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		includeArchived: fs.Bool("include-archived", false, "include archived models"),
		asJSON:          fs.Bool("json", true, jsonFlagUsage),
	}
}

type forensicsFlags struct {
	cap20NHot  *int
	minGainPct *float64
	asJSON     *bool
	remote     *string
}

func buildForensicsFlagSet() (*flag.FlagSet, forensicsFlags) {
	fs := flag.NewFlagSet("forensics", flag.ContinueOnError)
	return fs, forensicsFlags{
		cap20NHot:  fs.Int("cap20-n-hot", 0, "optional Cap20 hot-slot budget for oracle/pp-ranked coverage"),
		minGainPct: fs.Float64("min-gain-pct", 10.0, "falsification gate threshold in percentage points"),
		asJSON:     fs.Bool("json", false, "emit machine-readable JSON instead of the human summary"),
		remote:     fs.String("remote", "", "captured remote forensics log path (alias for path)"),
	}
}
