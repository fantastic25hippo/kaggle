package main

import (
	"flag"
	"fmt"
	"io"
	"strconv"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/procguard"
)

const procGuardUsage = `usage: kgrun-vm proc-guard <starttime|kill> [args]

subcommands:
  starttime <pid> [--proc-root dir]
      print /proc/<pid>/stat starttime (field 22)
  kill --pid N [--pgid N] --starttime S [--cmdline C] [--require-cmdline] [--pidfile P] [--group] [--term-grace 500ms] [--proc-root dir]
      fail-closed guarded SIGTERM->SIGKILL; prints KGRUN_KILL:<GONE|TERMED|KILLED|UNVERIFIED>
`

func runProcGuard(args []string, stdout, stderr io.Writer) int {
	if len(args) < 1 {
		fmt.Fprint(stderr, procGuardUsage)
		return 2
	}
	switch args[0] {
	case "-h", "--help", "help":
		fmt.Fprint(stdout, procGuardUsage)
		return 0
	case "starttime":
		return runProcGuardStarttime(args[1:], stdout, stderr)
	case "kill":
		return runProcGuardKill(args[1:], stdout, stderr)
	default:
		fmt.Fprintf(stderr, "kgrun-vm proc-guard: unknown subcommand %q\n", args[0])
		fmt.Fprint(stderr, procGuardUsage)
		return 2
	}
}

func runProcGuardStarttime(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("proc-guard starttime", flag.ContinueOnError)
	fs.SetOutput(stderr)
	procDir := fs.String("proc-root", procguard.DefaultProcRoot, "procfs root")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 1 {
		fmt.Fprintln(stderr, "usage: kgrun-vm proc-guard starttime [--proc-root dir] <pid>")
		return 2
	}
	pid, err := strconv.Atoi(fs.Arg(0))
	if err != nil || pid <= 0 {
		fmt.Fprintf(stderr, "kgrun-vm proc-guard starttime: invalid pid %q\n", fs.Arg(0))
		return 2
	}
	if st, err := procguard.ReadStat(*procDir, pid); err == nil && st.Starttime != "" {
		fmt.Fprintln(stdout, st.Starttime)
	}
	return 0
}

func runProcGuardKill(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("proc-guard kill", flag.ContinueOnError)
	fs.SetOutput(stderr)
	pid := fs.Int("pid", 0, "target pid")
	pgid := fs.Int("pgid", 0, "target process group id")
	starttime := fs.String("starttime", "", "expected /proc/<pid>/stat starttime")
	cmdline := fs.String("cmdline", "", "expected substring in /proc/<pid>/cmdline")
	requireCmd := fs.Bool("require-cmdline", false, "require non-empty cmdline match")
	pidfile := fs.String("pidfile", "", "expected pidfile containing pid")
	group := fs.Bool("group", false, "terminate process group (-pgid)")
	termGrace := fs.Duration("term-grace", procguard.DefaultTermGrace, "SIGTERM grace period before SIGKILL")
	procDir := fs.String("proc-root", procguard.DefaultProcRoot, "procfs root")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "kgrun-vm proc-guard kill: unexpected positional arguments")
		return 2
	}
	if *termGrace <= 0 {
		*termGrace = 500 * time.Millisecond
	}
	spec := procguard.Spec{
		PID:            *pid,
		PGID:           *pgid,
		Starttime:      *starttime,
		CmdlineMatch:   *cmdline,
		RequireCmdline: *requireCmd,
		ProcessGroup:   *group,
		PIDFile:        *pidfile,
	}
	res := procguard.Terminate(*procDir, spec, *termGrace, nil)
	fmt.Fprintf(stdout, "KGRUN_KILL:%s\n", res)
	return 0
}
