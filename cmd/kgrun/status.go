package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const statusHealthProbeTimeout = 3 * time.Second

type localProxyStatus struct {
	PID          int    `json:"pid,omitempty"`
	PIDFile      string `json:"pidfile"`
	Listen       string `json:"listen"`
	Alive        bool   `json:"alive"`
	Reachable    bool   `json:"reachable"`
	HealthStatus int    `json:"health_status,omitempty"`
	IdleTimeout  string `json:"idle_timeout,omitempty"`
	LastActivity string `json:"last_activity,omitempty"`
	Error        string `json:"error,omitempty"`
}

func (s localProxyStatus) healthy() bool {
	return s.Alive && s.Reachable && s.HealthStatus == http.StatusOK
}

type statusReport struct {
	LocalProxy         localProxyStatus `json:"local_proxy"`
	RemoteKernelsCount int              `json:"remote_kernels_count"`
	RemoteBoot         json.RawMessage  `json:"remote_boot,omitempty"`
	RemoteGPU          json.RawMessage  `json:"remote_gpu,omitempty"`
	RemoteErr          string           `json:"remote_error,omitempty"`
}

type statusOptions struct {
	pidPath string
	listen  string
	timeout time.Duration
}

func probeLocalProxy(ctx context.Context, pidPath, listen string, timeout time.Duration) localProxyStatus {
	st := localProxyStatus{PIDFile: pidPath, Listen: listen}
	if idleSt, ok := readIdleState(pidPath); ok {
		st.IdleTimeout = idleSt.IdleTimeout
		st.LastActivity = idleSt.LastActivity
	}
	if b, err := os.ReadFile(pidPath); err == nil {
		if pid, pe := strconv.Atoi(strings.TrimSpace(string(b))); pe == nil && isKgrunPID(pid) {
			st.PID = pid
			p, _ := os.FindProcess(pid)
			st.Alive = p.Signal(syscall.Signal(0)) == nil
		}
	}
	probeTO := min(timeout, statusHealthProbeTimeout)
	if dl, ok := ctx.Deadline(); ok {
		probeTO = min(probeTO, max(time.Until(dl), time.Millisecond))
	}
	pCtx, cancel := context.WithTimeout(ctx, probeTO)
	defer cancel()
	req, err := http.NewRequestWithContext(pCtx, http.MethodGet, "http://"+listen+"/health", nil)
	if err != nil {
		st.Error = err.Error()
		return st
	}
	hc := &http.Client{
		Timeout: probeTO,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	resp, err := hc.Do(req)
	if err != nil {
		st.Error = err.Error()
		return st
	}
	httpbody.DrainAndClose(resp.Body)
	st.Reachable = true
	st.HealthStatus = resp.StatusCode
	if resp.StatusCode != http.StatusOK {
		st.Error = fmt.Sprintf("health returned %d", resp.StatusCode)
	}
	return st
}

func executeStatus(parent context.Context, fullArgs []string, opts statusOptions) (statusReport, int) {
	ctx, cancel := context.WithTimeout(parent, opts.timeout)
	defer cancel()
	rep := statusReport{LocalProxy: probeLocalProxy(ctx, opts.pidPath, opts.listen, opts.timeout)}
	secret, err := secreturl.Resolve(secreturl.ResolveOptions{Args: fullArgs})
	if err != nil {
		rep.RemoteErr = err.Error()
		return rep, 1
	}
	if rep.LocalProxy.Error != "" {
		rep.LocalProxy.Error = secret.Scrub(rep.LocalProxy.Error)
	}
	hc := secret.HTTPClient(nil, opts.timeout)
	jc := jws.New(secret, hc)
	kernels, err := jc.ListKernels(ctx)
	if err != nil {
		rep.RemoteErr = secret.ScrubError(err).Error()
		return rep, 1
	}
	rep.RemoteKernelsCount = len(kernels)
	if len(kernels) > 0 {
		kid := kernels[0].ID
		// Atomic #54 status script: boot.json + gpu.json in 1 ExecShell dial.
		remTO := opts.timeout
		if dl, ok := ctx.Deadline(); ok {
			remTO = max(time.Until(dl), time.Millisecond)
		}
		rep.RemoteBoot, rep.RemoteGPU = fetchRemoteStatus(ctx, jc, kid, remTO)
	}
	if rep.RemoteErr != "" || !rep.LocalProxy.healthy() {
		return rep, 1
	}
	return rep, 0
}

func remoteStatusScript() string {
	return `vmbin=$(ls /tmp/kgrun/bin/kgrun-vm-* 2>/dev/null | head -n1); [ -x "$vmbin" ] || { echo 'missing staged kgrun-vm' >&2; exit 127; }; "$vmbin" supervise status --remote-dir /tmp/kgrun`
}

func parseRemoteStatusOutput(stdout string) (boot, gpu json.RawMessage) {
	var res struct {
		Boot json.RawMessage `json:"boot"`
		GPU  json.RawMessage `json:"gpu"`
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(stdout)), &res); err != nil {
		return nil, nil
	}
	if len(res.Boot) > 0 && json.Valid(res.Boot) && string(res.Boot) != "null" {
		boot = res.Boot
	}
	if len(res.GPU) > 0 && json.Valid(res.GPU) && string(res.GPU) != "null" {
		gpu = res.GPU
	}
	return boot, gpu
}

func fetchRemoteStatus(ctx context.Context, jc *jws.Client, kid string, timeout time.Duration) (boot, gpu json.RawMessage) {
	res, err := jc.ExecShell(ctx, kid, remoteStatusScript(), timeout)
	if err != nil || res == nil {
		return nil, nil
	}
	return parseRemoteStatusOutput(res.Stdout)
}

type statusFlags struct {
	pidPath, listen *string
	timeout         *time.Duration
	asJSON          *bool
}

func buildStatusFlagSet() (*flag.FlagSet, statusFlags) {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	return fs, statusFlags{
		pidPath: fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile"),
		listen:  fs.String("listen", "127.0.0.1:18080", "local proxy listen address"),
		timeout: fs.Duration("timeout", 15*time.Second, "remote status timeout"),
		asJSON:  fs.Bool("json", true, jsonOnlyFlagUsage),
	}
}

func runStatus(fullArgs, args []string) int {
	fs, f := buildStatusFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun status [flags]", "Report local proxy and remote kernel status")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 || *f.timeout <= 0 || secreturl.ValidateLoopbackListen(*f.listen) != nil {
		return die(2, "usage: kgrun status [--pidfile path] [--listen addr] [--timeout 15s] [--json]")
	}
	if code := requireJSONOnly(*f.asJSON); code != 0 {
		return code
	}
	pidPath, listen, timeout := f.pidPath, f.listen, f.timeout
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	rep, code := executeStatus(ctx, fullArgs, statusOptions{
		pidPath: *pidPath,
		listen:  *listen,
		timeout: *timeout,
	})
	if err := writeJSON(rep); err != nil {
		return die(1, err)
	}
	return code
}
