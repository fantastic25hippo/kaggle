package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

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
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	_ = resp.Body.Close()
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
		readJSONFile := func(path string) json.RawMessage {
			remTO := opts.timeout
			if dl, ok := ctx.Deadline(); ok {
				remTO = max(time.Until(dl), time.Millisecond)
			}
			res, re := jc.ExecShell(ctx, kid, "cat "+path+" 2>/dev/null || true", remTO)
			if re != nil {
				return nil
			}
			raw := strings.TrimSpace(res.Stdout)
			if raw == "" || !json.Valid([]byte(raw)) {
				return nil
			}
			return json.RawMessage(raw)
		}
		rep.RemoteBoot = readJSONFile("/tmp/kgrun/state/boot.json")
		rep.RemoteGPU = readJSONFile("/tmp/kgrun/state/gpu.json")
	}
	if rep.RemoteErr != "" || !rep.LocalProxy.healthy() {
		return rep, 1
	}
	return rep, 0
}

func runStatus(fullArgs, args []string) int {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	pidPath := fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile")
	listen := fs.String("listen", "127.0.0.1:18080", "local proxy listen address")
	timeout := fs.Duration("timeout", 15*time.Second, "remote status timeout")
	_ = fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 || *timeout <= 0 || secreturl.ValidateLoopbackListen(*listen) != nil {
		return die(2, "usage: kgrun status [--pidfile path] [--listen addr] [--timeout 15s] [--json]")
	}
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
