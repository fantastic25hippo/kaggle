// Command kgrun-vm is the static on-VM companion binary for kgrun: pure
// stdlib Go (CGO_ENABLED=0), built linux/amd64 with -ldflags="-s -w" and
// kept <= 4 MiB gzipped (see build_size_test.go).
package main

import (
	"fmt"
	"io"
	"os"
)

var version = "dev"

const usage = `usage: kgrun-vm <prewarm|probe-sys|bench-suite|qualify-vm|health-check|version> [args]

subcommands:
  prewarm <path>          pre-read a /kaggle/input file into page cache (fail-open)
  probe-sys [--input-root dir]
                          RLIMIT_MEMLOCK + input read benchmarks as JSON (fail-open)
  bench-suite [--config path] [--base-url url]
                          cold/warm/tool/soak chat bench as JSON (config JSON on stdin by default)
  qualify-vm [--config path] [--base-url url]
                          /completion parity probe or dual-backend lifecycle as JSON
  health-check <url> <pid>
                          exit 0 iff HTTP 200 + JSON content-type/body and pid alive
  version                 print version
`

func main() { os.Exit(run(os.Args[1:], os.Stdout, os.Stderr)) }

func run(args []string, stdout, stderr io.Writer) int {
	if len(args) < 1 {
		fmt.Fprint(stderr, usage)
		return 2
	}
	switch args[0] {
	case "prewarm":
		return runPrewarm(args[1:], stdout, stderr)
	case "probe-sys":
		return runProbeSys(args[1:], stdout, stderr)
	case "bench-suite":
		return runBenchSuite(args[1:], os.Stdin, stdout, stderr)
	case "qualify-vm":
		return runQualifyVM(args[1:], os.Stdin, stdout, stderr)
	case "health-check":
		return runHealthCheck(args[1:], stdout, stderr)
	case "version":
		fmt.Fprintf(stdout, "kgrun-vm %s\n", version)
		return 0
	case "-h", "--help", "help":
		fmt.Fprint(stdout, usage)
		return 0
	default:
		fmt.Fprintf(stderr, "kgrun-vm: unknown subcommand %q\n", args[0])
		fmt.Fprint(stderr, usage)
		return 2
	}
}
