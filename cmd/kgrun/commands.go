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

var (
	localProxyTermGrace = 6 * time.Second
	signalProcess       = func(pid int, sig syscall.Signal) error { return syscall.Kill(pid, sig) }
)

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

func isProcessAlive(pid int) bool {
	if pid <= 0 {
		return false
	}
	if err := signalProcess(pid, syscall.Signal(0)); err != nil {
		return false
	}
	stat, err := os.ReadFile(fmt.Sprintf("/proc/%d/stat", pid))
	if err != nil {
		return false
	}
	idx := bytes.LastIndex(stat, []byte(") "))
	if idx < 0 || idx+2 >= len(stat) {
		return false
	}
	switch stat[idx+2] {
	case 'Z', 'X', 'x':
		return false
	}
	return true
}

func stopLocalProxy(pidPath string) (bool, error) {
	b, err := os.ReadFile(pidPath)
	if err != nil {
		if os.IsNotExist(err) {
			removeIdleState(pidPath)
			return false, nil
		}
		return false, err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 0 || pid == os.Getpid() || !isKgrunPID(pid) {
		_ = os.Remove(pidPath)
		removeIdleState(pidPath)
		return false, nil
	}
	if err := signalProcess(pid, syscall.SIGTERM); err != nil {
		if errors.Is(err, os.ErrProcessDone) || errors.Is(err, syscall.ESRCH) {
			_ = os.Remove(pidPath)
			removeIdleState(pidPath)
			return false, nil
		}
		return false, fmt.Errorf("signal SIGTERM pid %d: %w", pid, err)
	}
	for dl := time.Now().Add(localProxyTermGrace); time.Now().Before(dl) && isProcessAlive(pid); time.Sleep(tightPollInterval) {
	}
	if isProcessAlive(pid) && isKgrunPID(pid) {
		if err := signalProcess(pid, syscall.SIGKILL); err != nil {
			if !errors.Is(err, os.ErrProcessDone) && !errors.Is(err, syscall.ESRCH) {
				return false, fmt.Errorf("signal SIGKILL pid %d: %w", pid, err)
			}
		} else {
			for dl := time.Now().Add(500 * time.Millisecond); time.Now().Before(dl) && isProcessAlive(pid); time.Sleep(tightPollInterval) {
			}
		}
	}
	_ = os.Remove(pidPath)
	removeIdleState(pidPath)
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
	fs, f := buildProbeFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun probe [flags]", "Probe Kaggle session health and remote environment")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 || *f.timeout <= 0 {
		return die(2, "usage: kgrun probe [--json] [--timeout 15s] [--read-stdin]")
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
	fs, f := buildExecFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun exec [flags] [-- <cmd...>]", "Execute a shell command on the remote Kaggle kernel")
	if helped {
		return 0
	}
	if err != nil || *f.timeout <= 0 || (*f.detach && *f.remoteTimeout <= 0) {
		return die(2, "usage: kgrun exec [--timeout 60s] [--json] [--stdin] [--detach --remote-timeout 15m] [-- <cmd...>]")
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
			return die(2, "usage: kgrun exec [--timeout 60s] [--json] [--stdin] [--detach --remote-timeout 15m] [-- <cmd...>]")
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
		return die(1, secret.ScrubError(err))
	}
	if *detach {
		return runExecDetached(ctx, jc, secret, kid, script, *remoteTimeout, *asJSON)
	}
	res, err := jc.ExecShell(ctx, kid, script, *timeout)
	if err != nil {
		return die(1, secret.ScrubError(err))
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
		return die(2, "usage: kgrun models <list|ls|export-pi|sync-pi> [...]")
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
		return die(2, "usage: kgrun models <list|ls|export-pi|sync-pi> [...]")
	}
}

func runModelsExportPi(args []string) int {
	fs, f := buildModelsExportPiFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun models export-pi [flags]", "Export Pi provider JSON to stdout")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun models export-pi [--configs-dir configs] [--include-archived]")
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
