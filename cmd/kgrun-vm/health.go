package main

import (
	"fmt"
	"io"
	"net/http"
	"strconv"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/healthcheck"
	"github.com/fantastic25hippo/kaggle/internal/httpbody"
)

// procRoot is injectable for unit tests.
var procRoot = "/proc"

// pidAlive reports whether pid is a live, non-zombie process under procRoot.
var pidAlive = func(pid int) bool {
	return healthcheck.ProcessAlive(procRoot, pid)
}

// healthCheckOnce passes iff the URL returns HTTP 200 with an
// application/json content type and a ready JSON health payload, and pid is
// alive. httpClient is injectable for unit tests.
var httpClient = &http.Client{Timeout: 5 * time.Second}

func healthCheckOnce(url string, pid int) bool {
	if !pidAlive(pid) {
		return false
	}
	resp, err := httpClient.Get(url) //nolint:bodyclose
	if err != nil {
		return false
	}
	defer httpbody.DrainAndClose(resp.Body)
	return healthcheck.ValidateHealthResponse(resp) == nil
}

func runHealthCheck(args []string, stdout, stderr io.Writer) int {
	if len(args) == 1 && (args[0] == "-h" || args[0] == "--help") {
		fmt.Fprintln(stdout, "usage: kgrun-vm health-check <url> <pid>")
		return 0
	}
	if len(args) != 2 {
		fmt.Fprintln(stderr, "usage: kgrun-vm health-check <url> <pid>")
		return 2
	}
	pid, err := strconv.Atoi(args[1])
	if err != nil || pid <= 0 {
		fmt.Fprintf(stderr, "kgrun-vm health-check: invalid pid %q\n", args[1])
		return 2
	}
	if healthCheckOnce(args[0], pid) {
		return 0
	}
	return 1
}
