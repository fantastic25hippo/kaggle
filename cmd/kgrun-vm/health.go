package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
)

// procRoot is injectable for unit tests.
var procRoot = "/proc"

// pidAlive reports whether /proc/<pid> exists.
var pidAlive = func(pid int) bool {
	_, err := os.Stat(filepath.Join(procRoot, strconv.Itoa(pid)))
	return err == nil
}

// healthCheckOnce passes iff the URL returns HTTP 200 with an
// application/json content type and a valid JSON body, and pid is
// alive. httpClient is injectable for unit tests.
var httpClient = &http.Client{Timeout: 5 * time.Second}

func healthCheckOnce(url string, pid int) bool {
	if !pidAlive(pid) {
		return false
	}
	resp, err := httpClient.Get(url) //nolint:bodyclose,gosec // closed by httpbody.DrainAndClose; health-check URL is operator-configured local endpoint
	if err != nil {
		return false
	}
	defer httpbody.DrainAndClose(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return false
	}
	ct := resp.Header.Get("Content-Type")
	if !strings.Contains(strings.ToLower(ct), "application/json") {
		return false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return false
	}
	return json.Valid(body)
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
