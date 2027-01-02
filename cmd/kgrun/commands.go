package main

import (
	"bytes"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const tightPollInterval = 10 * time.Millisecond

func isKgrunName(name string) bool { return name == "kgrun" || strings.HasPrefix(name, "kgrun-") }

func isKgrunPID(pid int) bool {
	if pid <= 0 {
		return false
	}
	cl, _ := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
	cm, _ := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
	return (len(cl) > 0 && isKgrunName(filepath.Base(string(bytes.SplitN(cl, []byte{0}, 2)[0])))) ||
		isKgrunName(strings.TrimSpace(string(cm)))
}

func stopLocalProxy(pidPath string) (bool, error) {
	b, err := os.ReadFile(pidPath)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 0 || pid == os.Getpid() || !isKgrunPID(pid) {
		_ = os.Remove(pidPath)
		return false, nil
	}
	p, _ := os.FindProcess(pid)
	_ = p.Signal(syscall.SIGTERM)
	for dl := time.Now().Add(2 * time.Second); time.Now().Before(dl) && p.Signal(syscall.Signal(0)) == nil; time.Sleep(tightPollInterval) {
	}
	if p.Signal(syscall.Signal(0)) == nil && isKgrunPID(pid) {
		_ = p.Signal(syscall.SIGKILL)
	}
	_ = os.Remove(pidPath)
	return true, nil
}

type probeFlags struct {
	asJSON, readStdin *bool
	timeout           *time.Duration
}

func buildProbeFlagSet() (*flag.FlagSet, probeFlags) {
	fs := flag.NewFlagSet("probe", flag.ContinueOnError)
	return fs, probeFlags{
		asJSON:    fs.Bool("json", true, jsonOnlyFlagUsage),
		timeout:   fs.Duration("timeout", probe.DefaultTimeout, "probe timeout"),
		readStdin: fs.Bool("read-stdin", false, "read Kaggle URL from stdin"),
	}
}

func runProbe(fullArgs, args []string) int {
	const (
		usage   = "kgrun probe [flags]"
		summary = "Probe Kaggle session health and remote environment"
	)
	fs, f := buildProbeFlagSet()
	helped, err := parseKgrunFlags(fs, args, usage, summary)
	if helped {
		return 0
	}
	if err != nil {
		return failCommandUsage(fs, usage, summary, err)
	}
	if fs.NArg() > 0 {
		return failCommandUsage(fs, usage, summary, errors.New("unexpected positional arguments"))
	}
	if *f.timeout <= 0 {
		return failCommandUsage(fs, usage, summary, errors.New("invalid --timeout: must be > 0"))
	}
	if code := requireJSONOnly(*f.asJSON); code != 0 {
		return code
	}
	timeout, readStdin := f.timeout, f.readStdin
	secret, err := secreturl.Resolve(secreturl.ResolveOptions{
		Args:      fullArgs,
		ReadStdin: *readStdin,
		Stdin:     os.Stdin,
	})
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hc := secret.HTTPClient(nil, *timeout)
	jc := jws.New(secret, hc)
	rep := probe.RunWithBoot(ctx, secret, hc, jc)
	if err := writeJSON(rep); err != nil || !rep.OK {
		return 1
	}
	return 0
}

type execFlags struct {
	timeout, remoteTimeout    *time.Duration
	asJSON, fromStdin, detach *bool
}

func buildExecFlagSet() (*flag.FlagSet, execFlags) {
	fs := flag.NewFlagSet("exec", flag.ContinueOnError)
	return fs, execFlags{
		timeout:       fs.Duration("timeout", 60*time.Second, "command timeout"),
		asJSON:        fs.Bool("json", false, "output JSON ExecResult"),
		fromStdin:     fs.Bool("stdin", false, "read shell script from stdin"),
		detach:        fs.Bool("detach", false, "run detached remotely (setsid) and drain output by byte offset"),
		remoteTimeout: fs.Duration("remote-timeout", 15*time.Minute, "mandatory remote timeout for --detach (must be > 0)"),
	}
}

func runExec(fullArgs, args []string) int {
	const (
		usage   = "kgrun exec [flags] [-- <cmd...>]"
		summary = "Execute a shell command on the remote Kaggle kernel"
	)
	fs, f := buildExecFlagSet()
	helped, err := parseKgrunFlags(fs, args, usage, summary)
	if helped {
		return 0
	}
	if err != nil {
		return failCommandUsage(fs, usage, summary, err)
	}
	if *f.timeout <= 0 {
		return failCommandUsage(fs, usage, summary, errors.New("invalid --timeout: must be > 0"))
	}
	if *f.detach && *f.remoteTimeout <= 0 {
		return failCommandUsage(fs, usage, summary, errors.New("invalid --remote-timeout: must be > 0 when --detach is set"))
	}
	timeout, asJSON, fromStdin, detach, remoteTimeout := f.timeout, f.asJSON, f.fromStdin, f.detach, f.remoteTimeout
	var script string
	if *fromStdin {
		raw, err := io.ReadAll(io.LimitReader(os.Stdin, 4<<20))
		if err != nil {
			return die(1, err)
		}
		script = string(raw)
	} else {
		cmdArgs := fs.Args()
		if len(cmdArgs) == 0 {
			return failCommandUsage(fs, usage, summary, errors.New("missing command (pass -- <cmd...> or --stdin)"))
		}
		script = strings.Join(cmdArgs, " ")
	}
	if strings.TrimSpace(script) == "" {
		return die(2, "empty command")
	}
	secret, err := secreturl.Resolve(secreturl.ResolveOptions{})
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hc := secret.HTTPClient(nil, *timeout+5*time.Second)
	jc := jws.New(secret, hc)
	kid, err := jc.EnsureKernel(ctx)
	if err != nil {
		return die(1, scrubCLIError(secret, err))
	}
	if *detach {
		return runExecDetached(ctx, jc, secret, kid, script, *remoteTimeout, *asJSON)
	}
	res, err := jc.ExecShell(ctx, kid, script, *timeout)
	if err != nil {
		return die(1, scrubCLIError(secret, err))
	}
	if *asJSON {
		if err := writeJSON(res); err != nil {
			return die(1, err)
		}
	} else {
		if res.Stdout != "" {
			_, _ = io.WriteString(os.Stdout, res.Stdout)
		}
		if res.Stderr != "" {
			_, _ = io.WriteString(os.Stderr, res.Stderr)
		}
	}
	if res.TimedOut && res.ExitCode == 0 {
		return 124
	}
	return res.ExitCode
}

func runModels(args []string) int {
	if len(args) < 1 {
		renderCLIError(cliStderr, "missing models subcommand")
		fmt.Fprintln(cliStderr)
		printModelsUsage(cliStderr)
		return 2
	}
	if isHelpArg(args[0]) {
		printModelsUsage(cliStdout)
		return 0
	}
	switch args[0] {
	case "list", "ls":
		return runModelsList(args[1:])
	case "sync-pi":
		return runModelsSyncPi(args[1:])
	case "export-pi":
		return runModelsExportPi(args[1:])
	default:
		renderCLIError(cliStderr, fmt.Sprintf("unknown models subcommand %q", args[0]))
		fmt.Fprintln(cliStderr)
		printModelsUsage(cliStderr)
		return 2
	}
}

func runModelsExportPi(args []string) int {
	const (
		usage   = "kgrun models export-pi [flags]"
		summary = "Export Pi provider JSON to stdout"
	)
	fs, f := buildModelsExportPiFlagSet()
	helped, err := parseKgrunFlags(fs, args, usage, summary)
	if helped {
		return 0
	}
	if err != nil {
		return failCommandUsage(fs, usage, summary, err)
	}
	if fs.NArg() > 0 {
		return failCommandUsage(fs, usage, summary, errors.New("unexpected positional arguments"))
	}
	bundle, err := config.Load(config.ResolveConfigsDir(*f.configsDir), config.LoadOptions{IncludeArchived: *f.includeArchived})
	if err != nil {
		return die(1, err)
	}
	exported, err := config.ExportPiProvider(bundle, config.PiExportOptions{IncludeArchived: *f.includeArchived})
	if err != nil {
		return die(1, err)
	}
	if err := writeJSON(exported); err != nil {
		return die(1, err)
	}
	return 0
}
