package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/procguard"
)

const superviseUsage = `usage: kgrun-vm supervise <start|stop|status> [args]

subcommands:
  start [--remote-dir dir] [--plan path] [--force] [--input-root dir]
      supervise engine startup, prewarm, dmon, in-process /health polling, and atomic boot.json
  stop [--remote-dir dir] [--vram-baseline-mib 256] [--vram-timeout 15s] [--allow-empty-vram]
      verify and terminate engine + dmon via procguard, remove dmon.pid, poll VRAM, emit JSON
  status [--remote-dir dir]
      read boot.json and gpu.json and emit structured JSON
`

func runSupervise(args []string, stdout, stderr io.Writer) int {
	if len(args) < 1 {
		fmt.Fprint(stderr, superviseUsage)
		return 2
	}
	switch args[0] {
	case "-h", "--help", "help":
		fmt.Fprint(stdout, superviseUsage)
		return 0
	case "start":
		return runSuperviseStart(args[1:], stdout, stderr)
	case "stop":
		return runSuperviseStop(args[1:], stdout, stderr)
	case "status":
		return runSuperviseStatus(args[1:], stdout, stderr)
	default:
		fmt.Fprintf(stderr, "kgrun-vm supervise: unknown subcommand %q\n", args[0])
		fmt.Fprint(stderr, superviseUsage)
		return 2
	}
}

func runSuperviseStatus(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("supervise status", flag.ContinueOnError)
	fs.SetOutput(stderr)
	defDir := cmp.Or(os.Getenv("KGRUN_REMOTE_DIR"), defaultRemoteDir)
	remoteDir := fs.String("remote-dir", defDir, "remote kgrun working directory")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "kgrun-vm supervise status: unexpected positional arguments")
		return 2
	}
	stateDir := filepath.Join(*remoteDir, "state")
	var res superviseStatusResult
	if raw, err := os.ReadFile(filepath.Join(stateDir, "boot.json")); err == nil {
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) > 0 && json.Valid(trimmed) {
			res.Boot = json.RawMessage(trimmed)
		}
	}
	if raw, err := os.ReadFile(filepath.Join(stateDir, "gpu.json")); err == nil {
		trimmed := bytes.TrimSpace(raw)
		if len(trimmed) > 0 && json.Valid(trimmed) {
			res.GPU = json.RawMessage(trimmed)
		}
	}
	data, _ := json.Marshal(res)
	_, _ = stdout.Write(append(data, '\n'))
	return 0
}

type superviseStopOptions struct {
	remoteDir      string
	procRoot       string
	baselineMiB    int
	vramTimeout    time.Duration
	allowEmptyVRAM bool
	termGrace      time.Duration
	vramPollEvery  time.Duration
}

func runSuperviseStop(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("supervise stop", flag.ContinueOnError)
	fs.SetOutput(stderr)
	defDir := cmp.Or(os.Getenv("KGRUN_REMOTE_DIR"), defaultRemoteDir)
	remoteDir := fs.String("remote-dir", defDir, "remote kgrun working directory")
	procDir := fs.String("proc-root", procguard.DefaultProcRoot, "procfs root")
	baselineMiB := fs.Int("vram-baseline-mib", 256, "per-GPU VRAM baseline MiB")
	vramTimeout := fs.Duration("vram-timeout", 15*time.Second, "timeout waiting for VRAM baseline")
	allowEmpty := fs.Bool("allow-empty-vram", false, "allow empty nvidia-smi output")
	termGrace := fs.Duration("term-grace", procguard.DefaultTermGrace, "SIGTERM grace window")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "kgrun-vm supervise stop: unexpected positional arguments")
		return 2
	}
	res := executeSuperviseStop(superviseStopOptions{
		remoteDir:      *remoteDir,
		procRoot:       *procDir,
		baselineMiB:    *baselineMiB,
		vramTimeout:    *vramTimeout,
		allowEmptyVRAM: *allowEmpty,
		termGrace:      *termGrace,
		vramPollEvery:  50 * time.Millisecond,
	})
	data, _ := json.Marshal(res)
	_, _ = stdout.Write(append(data, '\n'))
	return 0
}

func vramWithinBaseline(vals []int, baselineMiB int, allowEmpty bool) bool {
	if len(vals) == 0 {
		return allowEmpty
	}
	for _, v := range vals {
		if v > baselineMiB {
			return false
		}
	}
	return true
}

func executeSuperviseStop(opts superviseStopOptions) superviseStopResult {
	stateDir := filepath.Join(opts.remoteDir, "state")
	var bs bootState
	if raw, err := os.ReadFile(filepath.Join(stateDir, "boot.json")); err == nil {
		_ = json.Unmarshal(raw, &bs)
	}

	var res superviseStopResult
	if bs.PID <= 0 && bs.DmonPID <= 0 {
		res.PIDAbsent = true
	} else {
		engRes := procguard.Terminate(opts.procRoot, procguard.Spec{
			PID:            bs.PID,
			PGID:           bs.PGID,
			Starttime:      bs.PIDStarttime,
			CmdlineMatch:   bs.CmdlineMatch,
			RequireCmdline: true,
			ProcessGroup:   true,
		}, opts.termGrace, nil)
		dmonRes := procguard.Terminate(opts.procRoot, procguard.Spec{
			PID:            bs.DmonPID,
			Starttime:      bs.DmonStarttime,
			CmdlineMatch:   bs.DmonCmdlineMatch,
			RequireCmdline: true,
			ProcessGroup:   false,
		}, opts.termGrace, nil)
		_ = os.Remove(filepath.Join(stateDir, "dmon.pid"))

		res.KilledEngine = engRes == procguard.ResultTermed || engRes == procguard.ResultKilled
		res.KilledDmon = dmonRes == procguard.ResultTermed || dmonRes == procguard.ResultKilled
		res.RefusedMismatch = engRes == procguard.ResultMismatch || dmonRes == procguard.ResultMismatch
		res.PIDAbsent = engRes == procguard.ResultGone && dmonRes == procguard.ResultGone
	}

	if res.PIDAbsent {
		res.VRAMUsedMiB = queryVRAMMiB()
		res.VRAMOK = vramWithinBaseline(res.VRAMUsedMiB, opts.baselineMiB, opts.allowEmptyVRAM)
		return res
	}

	pollEvery := opts.vramPollEvery
	if pollEvery <= 0 {
		pollEvery = 50 * time.Millisecond
	}
	deadline := time.Now().Add(opts.vramTimeout)
	for {
		res.VRAMUsedMiB = queryVRAMMiB()
		res.VRAMOK = vramWithinBaseline(res.VRAMUsedMiB, opts.baselineMiB, opts.allowEmptyVRAM)
		if res.VRAMOK || !time.Now().Before(deadline) {
			break
		}
		rem := time.Until(deadline)
		if rem > pollEvery {
			rem = pollEvery
		}
		time.Sleep(rem)
	}
	return res
}
