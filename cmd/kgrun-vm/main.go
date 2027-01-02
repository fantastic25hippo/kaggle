// Command kgrun-vm is the static on-VM companion binary for kgrun: pure
// stdlib Go (CGO_ENABLED=0), built linux/amd64 with -ldflags="-s -w" and
// kept <= 4 MiB gzipped (see build_size_test.go).
package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
)

var version = "dev"

const usage = `usage: kgrun-vm <supervise|proc-guard|prewarm|probe-sys|bench-suite|qualify-vm|health-check|version> [args]

subcommands:
  supervise <start|stop|status>
                          on-VM engine supervision, teardown, and status
  proc-guard <starttime|kill>
                          fail-closed /proc process-identity verification and termination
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
	case "supervise":
		return runSupervise(args[1:], stdout, stderr)
	case "proc-guard":
		return runProcGuard(args[1:], stdout, stderr)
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

// loadJSONConfigCLI parses [--config path] [--base-url url] [-h|--help], reads
// JSON from --config or stdin, and unmarshals it into T. When ok is false, the
// caller should immediately return exitCode (0 for -h/--help, 2 on error).
func loadJSONConfigCLI[T any](subcmd, usageText string, args []string, stdin io.Reader, stdout, stderr io.Writer) (cfg T, baseURL string, exitCode int, ok bool) {
	var configPath string
	for i := 0; i < len(args); i++ {
		switch {
		case args[i] == "-h" || args[i] == "--help":
			fmt.Fprint(stdout, usageText)
			return cfg, "", 0, false
		case args[i] == "--config" && i+1 < len(args):
			configPath = args[i+1]
			i++
		case args[i] == "--base-url" && i+1 < len(args):
			baseURL = args[i+1]
			i++
		case strings.HasPrefix(args[i], "--config="):
			configPath = strings.TrimPrefix(args[i], "--config=")
		case strings.HasPrefix(args[i], "--base-url="):
			baseURL = strings.TrimPrefix(args[i], "--base-url=")
		default:
			fmt.Fprintf(stderr, "kgrun-vm %s: unknown arg %q\n", subcmd, args[i])
			return cfg, "", 2, false
		}
	}
	var raw []byte
	var err error
	if configPath != "" {
		raw, err = os.ReadFile(configPath)
	} else {
		raw, err = io.ReadAll(stdin)
	}
	if err != nil {
		fmt.Fprintf(stderr, "kgrun-vm %s: read config: %v\n", subcmd, err)
		return cfg, "", 2, false
	}
	if err := json.Unmarshal(raw, &cfg); err != nil {
		fmt.Fprintf(stderr, "kgrun-vm %s: parse config: %v\n", subcmd, err)
		return cfg, "", 2, false
	}
	return cfg, baseURL, 0, true
}
