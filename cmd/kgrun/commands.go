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

func nonTTYStdin() io.Reader {
	if fi, err := os.Stdin.Stat(); err == nil && fi.Mode()&os.ModeCharDevice == 0 {
		return os.Stdin
	}
	return nil
}

func loadSecretFallback(args []string, readStdin bool) (*secreturl.SecretURL, error) {
	var r io.Reader
	if readStdin {
		r = nonTTYStdin()
	}
	sec, err := secreturl.Load(args, r)
	if err == nil {
		return sec, nil
	}
	if errors.Is(err, secreturl.ErrMissingEnvVar) {
		if urlPath := secreturl.RuntimeURLPath(); urlPath != "" {
			return secreturl.LoadFile(urlPath)
		}
	}
	return nil, err
}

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

func runProbe(fullArgs, args []string) int {
	fs := flag.NewFlagSet("probe", flag.ContinueOnError)
	_ = fs.Bool("json", true, "output JSON")
	timeout := fs.Duration("timeout", probe.DefaultTimeout, "probe timeout")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 || *timeout <= 0 {
		return die(2, "usage: kgrun probe [--json] [--timeout 15s]")
	}
	secret, err := loadSecretFallback(fullArgs, true)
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

func runExec(fullArgs, args []string) int {
	fs := flag.NewFlagSet("exec", flag.ContinueOnError)
	timeout := fs.Duration("timeout", 60*time.Second, "command timeout")
	asJSON := fs.Bool("json", false, "output JSON ExecResult")
	fromStdin := fs.Bool("stdin", false, "read shell script from stdin")
	detach := fs.Bool("detach", false, "run detached remotely (setsid) and drain output by byte offset")
	remoteTimeout := fs.Duration("remote-timeout", 15*time.Minute, "mandatory remote timeout for --detach (must be > 0)")
	if err := fs.Parse(args); err != nil || *timeout <= 0 || (*detach && *remoteTimeout <= 0) {
		return die(2, "usage: kgrun exec [--timeout 60s] [--json] [--stdin] [--detach --remote-timeout 15m] [-- <cmd...>]")
	}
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
	secret, err := loadSecretFallback(nil, !*fromStdin)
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
		return die(2, "usage: kgrun models <export-pi|sync-pi> [...]")
	}
	if args[0] == "sync-pi" {
		return runModelsSyncPi(args[1:])
	}
	if args[0] != "export-pi" {
		return die(2, "usage: kgrun models <export-pi|sync-pi> [...]")
	}
	fs := flag.NewFlagSet("models export-pi", flag.ContinueOnError)
	configsDir := fs.String("configs-dir", "configs", "path to configs directory")
	includeArchived := fs.Bool("include-archived", false, "include archived models")
	if err := fs.Parse(args[1:]); err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun models export-pi [--configs-dir configs] [--include-archived]")
	}
	bundle, err := config.Load(*configsDir, config.LoadOptions{IncludeArchived: *includeArchived})
	if err != nil {
		return die(1, err)
	}
	exported, err := config.ExportPiProvider(bundle, config.PiExportOptions{IncludeArchived: *includeArchived})
	if err != nil {
		return die(1, err)
	}
	if err := writeJSON(exported); err != nil {
		return die(1, err)
	}
	return 0
}
