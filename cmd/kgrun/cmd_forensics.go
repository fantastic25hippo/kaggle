package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"io/fs"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/stdinread"
)

var forensicsStdinTimeout = 1 * time.Second

const forensicsUsage = "usage: kgrun forensics [--cap20-n-hot N] [--min-gain-pct F] [--json] [--remote LOG] [path]\n" +
	"\nAnalyze T4X2_OBS_FORENSICS JSONL dumps.\n" +
	"\npositional arguments:\n" +
	"  path                  forensics JSONL path (default: stdin via '-')\n" +
	"\noptions:\n" +
	"  -h, --help            show this help message and exit\n" +
	"  --cap20-n-hot N       optional Cap20 hot-slot budget for oracle/pp-ranked coverage\n" +
	"  --min-gain-pct F      falsification gate threshold in percentage points (default 10.0)\n" +
	"  --json                emit machine-readable JSON instead of the human summary\n" +
	"  --remote LOG          captured remote forensics log path (alias for path)\n"

type forensicsOptions struct {
	path       string
	pathSet    bool
	remote     string
	cap20NHot  *int
	minGainPct float64
	jsonOut    bool
}

func parseForensicsArgs(args []string) (forensicsOptions, bool, error) {
	opts := forensicsOptions{path: "-", minGainPct: 10.0}
	i := 0
	for ; i < len(args); i++ {
		a := args[i]
		if a == "--" {
			i++
			break
		}
		if !strings.HasPrefix(a, "-") || a == "-" {
			if opts.pathSet {
				return opts, false, fmt.Errorf("unrecognized arguments: %s", a)
			}
			opts.path, opts.pathSet = a, true
			continue
		}
		name, val, hasEq := a, "", false
		if idx := strings.IndexByte(a, '='); idx >= 0 {
			name, val, hasEq = a[:idx], a[idx+1:], true
		}
		nextVal := func() (string, error) {
			if hasEq {
				return val, nil
			}
			if i+1 >= len(args) {
				return "", fmt.Errorf("argument %s: expected one argument", name)
			}
			i++
			return args[i], nil
		}
		switch name {
		case "-h", "--help":
			return opts, true, nil
		case "--json":
			if hasEq {
				return opts, false, fmt.Errorf("argument --json: ignored explicit argument %q", val)
			}
			opts.jsonOut = true
		case "--cap20-n-hot":
			s, err := nextVal()
			if err != nil {
				return opts, false, err
			}
			n, err := strconv.Atoi(s)
			if err != nil {
				return opts, false, fmt.Errorf("argument --cap20-n-hot: invalid int value: %q", s)
			}
			opts.cap20NHot = &n
		case "--min-gain-pct":
			s, err := nextVal()
			if err != nil {
				return opts, false, err
			}
			f, err := strconv.ParseFloat(s, 64)
			if err != nil {
				return opts, false, fmt.Errorf("argument --min-gain-pct: invalid float value: %q", s)
			}
			opts.minGainPct = f
		case "--remote":
			s, err := nextVal()
			if err != nil {
				return opts, false, err
			}
			opts.remote = s
		default:
			return opts, false, fmt.Errorf("unrecognized arguments: %s", a)
		}
	}
	for ; i < len(args); i++ {
		if opts.pathSet {
			return opts, false, fmt.Errorf("unrecognized arguments: %s", args[i])
		}
		opts.path, opts.pathSet = args[i], true
	}
	return opts, false, nil
}

func forensicsOpenError(path string, err error) error {
	if errors.Is(err, fs.ErrNotExist) {
		return fmt.Errorf("[Errno 2] No such file or directory: '%s'", path)
	}
	if errors.Is(err, fs.ErrPermission) {
		return fmt.Errorf("[Errno 13] Permission denied: '%s'", path)
	}
	return err
}

// runForensics is the kgrun forensics subcommand (wired in main.go by the
// integrator). It mirrors analyze_forensics.py's CLI contract.
func runForensics(args []string) int {
	return runForensicsIO(args, os.Stdin, cliStdout, os.Stderr)
}

func runForensicsIO(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fail := func(err error) int {
		fmt.Fprintf(stderr, "analyze_forensics: ERROR: %v\n", err)
		return 2
	}
	opts, help, err := parseForensicsArgs(args)
	if err != nil {
		return fail(err)
	}
	if help {
		fmt.Fprint(stdout, forensicsUsage)
		return 0
	}
	path := opts.path
	if opts.remote != "" {
		if opts.pathSet && path != "-" {
			return fail(fmt.Errorf("--remote cannot be combined with path argument %q", path))
		}
		path = opts.remote
	}
	var input io.Reader
	if path == "-" {
		if stdinread.IsTTY(stdin) {
			return fail(errors.New("refusing to read forensics log from interactive TTY; pass a file path or pipe JSONL to stdin"))
		}
		ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
		defer stop()
		dr := stdinread.NewReader(ctx, stdin, forensicsStdinTimeout)
		defer dr.Close()
		input = dr
	} else {
		f, err := os.Open(path)
		if err != nil {
			return fail(forensicsOpenError(path, err))
		}
		defer f.Close()
		input = f
	}
	rec, err := qualify.LoadRecord(input)
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			return fail(errors.New("timed out waiting for forensics JSONL on stdin"))
		}
		if errors.Is(err, context.Canceled) {
			return fail(errors.New("interrupted while reading forensics JSONL from stdin"))
		}
		var zero secreturl.SecretURL
		return fail(zero.ScrubError(err))
	}
	result, err := qualify.Analyze(rec, opts.cap20NHot, opts.minGainPct)
	if err != nil {
		return fail(err)
	}
	if opts.jsonOut {
		b, err := qualify.MarshalResultJSON(result)
		if err != nil {
			return fail(err)
		}
		_, _ = stdout.Write(b)
		return 0
	}
	fmt.Fprint(stdout, qualify.FormatResult(result))
	return 0
}
