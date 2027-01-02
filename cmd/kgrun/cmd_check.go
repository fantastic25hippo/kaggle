package main

import (
	"context"
	"flag"
	"os"
	"os/signal"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/preflight"
	"github.com/fantastic25hippo/kaggle/internal/probe"
)

type checkFlags struct {
	asJSON, remote, readStdin *bool
	configsDir, piDir         *string
	timeout                   *time.Duration
}

func buildCheckFlagSet() (*flag.FlagSet, checkFlags) {
	fs := flag.NewFlagSet("check", flag.ContinueOnError)
	var piDir string
	fs.StringVar(&piDir, "pi-dir", "", "Pi agent directory containing models.json (explicit target)")
	fs.StringVar(&piDir, "agent-dir", "", "alias for --pi-dir")
	return fs, checkFlags{
		asJSON:     fs.Bool("json", false, "output structured JSON report"),
		remote:     fs.Bool("remote", false, "also probe remote Kaggle session health and boot state"),
		configsDir: fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		piDir:      &piDir,
		timeout:    fs.Duration("timeout", probe.DefaultTimeout, "remote probe timeout (used with --remote)"),
		readStdin:  fs.Bool("read-stdin", false, "read Kaggle URL from stdin (used with --remote)"),
	}
}

func runCheck(fullArgs, args []string) int {
	fs, f := buildCheckFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun check [flags]", "Validate local prerequisites and optional remote session health")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 || *f.timeout <= 0 {
		return die(2, "usage: kgrun check [--json] [--remote] [--configs-dir path] [--pi-dir dir] [--timeout 15s] [--read-stdin]")
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()

	rep := preflight.Run(ctx, preflight.Options{
		ConfigsDir: *f.configsDir,
		PiDir:      *f.piDir,
		Remote:     *f.remote,
		Timeout:    *f.timeout,
		Args:       fullArgs,
		ReadStdin:  *f.readStdin,
		Stdin:      os.Stdin,
	})
	if *f.asJSON {
		if err := writeJSONTo(cliStdout, rep); err != nil {
			return die(1, err)
		}
	} else {
		if err := preflight.FormatText(cliStdout, rep); err != nil {
			return die(1, err)
		}
	}
	if !rep.OK {
		return 1
	}
	return 0
}
