package main

import (
	"flag"
	"fmt"
	"io"
	"os"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func runForensics(args []string) int {
	return runForensicsIO(args, os.Stdin, stdoutWriter(), os.Stderr)
}

func runForensicsIO(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fail := func(err error) int {
		fmt.Fprintf(stderr, "kgrun forensics: %v\n", err)
		return 2
	}
	fs, f := buildForensicsFlagSet()
	reordered := reorderFlagArgs(fs, args)
	helped, err := parseKgrunFlagsTo(stdout, fs, reordered, "kgrun forensics [flags] [path]", "Analyze T4X2_OBS_FORENSICS JSONL dumps")
	if helped {
		return 0
	}
	if err != nil {
		return fail(err)
	}
	if fs.NArg() > 1 {
		return fail(fmt.Errorf("unexpected positional argument: %s", fs.Arg(1)))
	}
	path := "-"
	pathSet := false
	if fs.NArg() == 1 {
		path = fs.Arg(0)
		pathSet = true
	}
	if *f.remote != "" {
		if pathSet && path != "-" {
			return fail(fmt.Errorf("--remote cannot be combined with path argument %q", path))
		}
		path = *f.remote
	}
	var cap20NHot *int
	fs.Visit(func(fl *flag.Flag) {
		if fl.Name == "cap20-n-hot" {
			v := *f.cap20NHot
			cap20NHot = &v
		}
	})
	var input io.Reader
	if path == "-" {
		input = stdin
	} else {
		file, err := os.Open(path)
		if err != nil {
			return fail(err)
		}
		defer file.Close()
		input = file
	}
	rec, err := qualify.LoadRecord(input)
	if err != nil {
		return fail(err)
	}
	result, err := qualify.Analyze(rec, cap20NHot, *f.minGainPct)
	if err != nil {
		return fail(err)
	}
	if *f.asJSON {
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
