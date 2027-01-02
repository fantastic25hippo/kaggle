package main

import (
	"cmp"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	stopVRAMPollInterval   = 50 * time.Millisecond
	stopHardTimeoutCap     = 30 * time.Second
	stopHealthProbeTimeout = 3 * time.Second
)

func sleepForPoll(deadline time.Time, interval time.Duration) bool {
	remaining := time.Until(deadline)
	if remaining <= 0 {
		return false
	}
	time.Sleep(min(remaining, interval))
	return true
}

type stopResult struct {
	Stopped          bool   `json:"stopped"`
	VRAMUsedMiB      []int  `json:"vram_used_mib,omitempty"`
	HealthDown       bool   `json:"health_down"`
	KeptProxy        bool   `json:"kept_proxy"`
	KilledEngine     bool   `json:"killed_engine"`
	KilledDmon       bool   `json:"killed_dmon"`
	RefusedMismatch  bool   `json:"refused_mismatch,omitempty"`
	StoppedProxy     bool   `json:"stopped_proxy"`
	KernelsDeleted   int    `json:"kernels_deleted"`
	KernelsRemaining int    `json:"kernels_remaining"`
	ServerShutdown   bool   `json:"server_shutdown"`
	KernelKept       bool   `json:"kernel_kept"`
	Error            string `json:"error,omitempty"`
}

type stopOptions struct {
	keepProxy, keepKernel, allowEmptyVRAM bool
	timeout, vramTimeout                  time.Duration
	baselineMiB                           int
	pidPath                               string
}

func parseVRAMLines(out string) []int {
	var vals []int
	for _, line := range strings.Split(out, "\n") {
		if v, err := strconv.Atoi(strings.TrimSpace(line)); err == nil {
			vals = append(vals, v)
		}
	}
	return vals
}

func checkHealthDown(ctx context.Context, secret *secreturl.SecretURL, hc *http.Client) bool {
	if ctx.Err() != nil {
		return false
	}
	hTO := stopHealthProbeTimeout
	if dl, ok := ctx.Deadline(); ok {
		rem := time.Until(dl)
		if rem <= 0 {
			return false
		}
		hTO = min(hTO, rem)
	}
	hCtx, hCancel := context.WithTimeout(ctx, hTO)
	defer hCancel()
	req, re := secret.NewRequest(hCtx, http.MethodGet, "/proxy/8080/health", "", nil)
	if re != nil {
		return false
	}
	resp, re := hc.Do(req)
	if re != nil {
		if errors.Is(re, context.DeadlineExceeded) || errors.Is(re, context.Canceled) || ctx.Err() != nil || hCtx.Err() != nil {
			return false
		}
		var ne net.Error
		if errors.As(re, &ne) && ne.Timeout() {
			return false
		}
		return true
	}
	httpbody.DrainAndClose(resp.Body)
	return resp.StatusCode != http.StatusOK
}

func executeStop(parent context.Context, secret *secreturl.SecretURL, opts stopOptions) stopResult {
	if opts.timeout <= 0 || opts.timeout > stopHardTimeoutCap {
		opts.timeout = stopHardTimeoutCap
	}
	if opts.vramTimeout <= 0 {
		opts.vramTimeout = opts.timeout
	}
	opts.vramTimeout = min(opts.vramTimeout, opts.timeout)
	ctx, cancel := context.WithTimeout(parent, opts.timeout)
	defer cancel()
	hc := secret.HTTPClient(nil, opts.timeout)
	jc := jws.New(secret, hc)
	out := stopResult{KeptProxy: opts.keepProxy, KernelKept: opts.keepKernel}
	stopProxy := func() {
		if !opts.keepProxy {
			out.StoppedProxy, _ = stopLocalProxy(opts.pidPath)
		}
	}
	fail := func(err error) stopResult {
		out.Error = secret.ScrubError(err).Error()
		stopProxy()
		return out
	}
	remTO := func(capD time.Duration) time.Duration {
		if dl, ok := ctx.Deadline(); ok {
			return max(min(time.Until(dl), capD), time.Millisecond)
		}
		return capD
	}
	kid, err := jc.EnsureKernel(ctx)
	if err != nil {
		return fail(err)
	}
	nonce := jws.ScriptNonce()
	stopRes, err := jc.ExecShell(ctx, kid, stopAtomicScript(opts, nonce), remTO(opts.timeout))
	if err != nil {
		return fail(err)
	}
	var pidAbsent, vramOK bool
	out.KilledEngine, out.KilledDmon, out.RefusedMismatch, pidAbsent, out.VRAMUsedMiB, vramOK = parseStopAtomicOutput(stopRes.Stdout, nonce, opts)
	if pidAbsent {
		out.HealthDown = checkHealthDown(ctx, secret, hc)
	} else {
		dl := time.Now().Add(opts.vramTimeout)
		if cdl, ok := ctx.Deadline(); ok && cdl.Before(dl) {
			dl = cdl
		}
		for {
			out.HealthDown = checkHealthDown(ctx, secret, hc)
			if (vramOK && out.HealthDown) || ctx.Err() != nil || !sleepForPoll(dl, stopVRAMPollInterval) {
				break
			}
		}
	}
	stopProxy()
	kernelTeardownOK := true
	if !opts.keepKernel {
		if vramOK && out.HealthDown && !out.RefusedMismatch {
			kernelTeardownOK = teardownJupyter(ctx, jc, secret, &out)
		} else {
			kernelTeardownOK = false
		}
	}
	out.Stopped = vramOK && out.HealthDown && !out.RefusedMismatch && kernelTeardownOK
	if !out.Stopped && out.Error == "" {
		if out.RefusedMismatch {
			out.Error = "refused to kill mismatched pid/starttime/cmdline"
		} else {
			out.Error = "timed out waiting for VRAM baseline or health down"
		}
	}
	return out
}

func teardownJupyter(ctx context.Context, jc *jws.Client, secret *secreturl.SecretURL, out *stopResult) bool {
	kernels, err := jc.ListKernels(ctx)
	if err != nil {
		out.Error = secret.ScrubError(err).Error()
		return false
	}
	for _, k := range kernels {
		if err := jc.DeleteKernel(ctx, k.ID); err != nil {
			out.Error = secret.ScrubError(err).Error()
			return false
		}
		out.KernelsDeleted++
	}
	remaining, err := jc.ListKernels(ctx)
	if err != nil {
		// The server may already be dying from kernel deletion: a
		// session-expired response after at least one successful delete
		// means no kernels remain reachable. Fail-closed when nothing
		// was deleted (first ListKernels error path above stays strict).
		if out.KernelsDeleted > 0 && errors.Is(err, jws.ErrSessionExpired) {
			out.KernelsRemaining = 0
			out.ServerShutdown = true
			return true
		}
		out.Error = secret.ScrubError(err).Error()
		return false
	}
	out.KernelsRemaining = len(remaining)
	if len(remaining) > 0 {
		out.Error = fmt.Sprintf("%d jupyter kernel(s) still active after delete", len(remaining))
		return false
	}
	if err := jc.ShutdownServer(ctx); err != nil {
		if isShutdownDrop(err) {
			// Kaggle's dying server answers POST /api/shutdown with
			// 404/403 (mapped to ErrSessionExpired by jws.apiCall) or
			// drops the connection mid-response. Confirm fail-closed
			// with one ListKernels probe: only a second drop counts as
			// shutdown; a 200 (server still alive) or any non-drop
			// error (5xx, timeout, cancel) stays failed.
			if _, probeErr := jc.ListKernels(ctx); probeErr != nil && isShutdownDrop(probeErr) {
				out.ServerShutdown = true
				return true
			}
		}
		out.Error = secret.ScrubError(err).Error()
		return false
	}
	out.ServerShutdown = true
	return true
}

// isShutdownDrop reports whether err looks like the Jupyter server dying
// mid-shutdown: jws.ErrSessionExpired (401/403/404/3xx/text-html from a
// dying server) or a transport drop (EOF, reset, refused). It never
// matches context cancellation/deadline or 5xx errors. Note jws.apiCall
// scrubs transport errors via secreturl.ScrubError, which drops the wrap
// chain except for context errors, so the scrubbed message text is the
// only surviving signal for EOF/reset/refused and is matched as a
// fallback after the errors.Is checks.
func isShutdownDrop(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, context.Canceled) {
		return false
	}
	if errors.Is(err, jws.ErrSessionExpired) || errors.Is(err, io.EOF) ||
		errors.Is(err, io.ErrUnexpectedEOF) || errors.Is(err, syscall.ECONNRESET) ||
		errors.Is(err, syscall.ECONNREFUSED) {
		return true
	}
	msg := err.Error()
	return strings.Contains(msg, "EOF") || strings.Contains(msg, "connection reset") ||
		strings.Contains(msg, "connection refused") || strings.Contains(msg, "broken pipe")
}

type stopFlags struct {
	keepProxy, keepKernel, allowEmptyVRAM, asJSON *bool
	timeout, vramTO                               *time.Duration
	baseline                                      *int
	pidPath                                       *string
}

func buildStopFlagSet() (*flag.FlagSet, stopFlags) {
	fs := flag.NewFlagSet("stop", flag.ContinueOnError)
	return fs, stopFlags{
		keepProxy:      fs.Bool("keep-proxy", false, "keep local proxy running"),
		keepKernel:     fs.Bool("keep-kernel", false, "keep Kaggle Jupyter kernel and server running"),
		timeout:        fs.Duration("timeout", stopHardTimeoutCap, "overall stop timeout (capped at 30s)"),
		vramTO:         fs.Duration("vram-timeout", 15*time.Second, "timeout waiting for VRAM baseline"),
		baseline:       fs.Int("vram-baseline-mib", 256, "per-GPU VRAM baseline MiB"),
		pidPath:        fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile"),
		allowEmptyVRAM: fs.Bool("allow-empty-vram", false, "allow empty nvidia-smi output (CPU/mock runs)"),
		asJSON:         fs.Bool("json", true, jsonOnlyFlagUsage),
	}
}

func runStop(fullArgs, args []string) int {
	fs, f := buildStopFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun stop [flags]", "Stop remote engine, local proxy, and Jupyter server")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 || *f.timeout <= 0 || *f.vramTO <= 0 || *f.baseline < 0 {
		return die(2, "usage: kgrun stop [--keep-proxy] [--keep-kernel] [--timeout 30s] [--vram-timeout 15s] [--vram-baseline-mib 256] [--allow-empty-vram] [--json]")
	}
	if code := requireJSONOnly(*f.asJSON); code != 0 {
		return code
	}
	keepProxy, keepKernel, timeout, vramTO, baseline, pidPath, allowEmptyVRAM := f.keepProxy, f.keepKernel, f.timeout, f.vramTO, f.baseline, f.pidPath, f.allowEmptyVRAM
	*timeout = min(*timeout, stopHardTimeoutCap)
	*vramTO = min(*vramTO, *timeout)
	secret, err := secreturl.Resolve(secreturl.ResolveOptions{Args: fullArgs})
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	out := executeStop(ctx, secret, stopOptions{
		keepProxy: *keepProxy, keepKernel: *keepKernel, allowEmptyVRAM: *allowEmptyVRAM,
		timeout: *timeout, vramTimeout: *vramTO, baselineMiB: *baseline, pidPath: *pidPath,
	})
	if err := writeJSON(out); err != nil || !out.Stopped {
		return 1
	}
	return 0
}

func validateLoopbackURL(raw string) error {
	if raw == "" {
		return nil
	}
	u, err := url.Parse(raw)
	if err != nil || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil {
		return fmt.Errorf("proxy-url must be a loopback http/https URL without credentials")
	}
	if strings.Contains(u.Path, "/k/") || strings.Contains(u.Path, "/proxy") {
		return fmt.Errorf("proxy-url must not contain Kaggle proxy paths")
	}
	if !secreturl.IsLoopbackHost(u.Hostname()) {
		return fmt.Errorf("proxy-url host must be loopback (127.0.0.1, localhost, or ::1)")
	}
	return nil
}

// rejectVerifyArgs allows a validated loopback --proxy-url while enforcing RejectArgs on all other args.
func rejectVerifyArgs(args []string) error {
	filtered := make([]string, 0, len(args))
	for i := 0; i < len(args); i++ {
		a := args[i]
		if a == "--proxy-url" && i+1 < len(args) {
			if err := validateLoopbackURL(args[i+1]); err != nil {
				return err
			}
			i++
			continue
		}
		if strings.HasPrefix(a, "--proxy-url=") {
			if err := validateLoopbackURL(strings.TrimPrefix(a, "--proxy-url=")); err != nil {
				return err
			}
			continue
		}
		filtered = append(filtered, a)
	}
	return secreturl.RejectArgs(filtered)
}

// hasProfileFlag pre-scans raw args for --profile (both forms) so
// qualify-only flags can delegate before verify's FlagSet rejects them.
func hasProfileFlag(args []string) bool {
	for i, a := range args {
		if a == "--profile" && i+1 < len(args) {
			return true
		}
		if strings.HasPrefix(a, "--profile=") {
			return true
		}
	}
	return false
}

type verifyFlags struct {
	suiteID, modelID, engineID, hwID, configsDir, nsysMode, outDir, proxyURL, vmBin, profile *string
	dryRun, asJSON                                                                           *bool
}

func buildVerifyFlagSet() (*flag.FlagSet, verifyFlags) {
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	return fs, verifyFlags{
		suiteID:    fs.String("suite", "", "verification suite id (defaults to configs/defaults.json)"),
		modelID:    fs.String("model", "", "model cartridge id"),
		engineID:   fs.String("engine", "", "engine config id"),
		hwID:       fs.String("hardware", "", "hardware config id"),
		configsDir: fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		nsysMode:   fs.String("nsys", "auto", "nsys profiling mode (auto|on|off)"),
		dryRun:     fs.Bool("dry-run", false, "validate configs and fixture with zero GPU/network spend"),
		outDir:     fs.String("out", "", "directory to write boot.json, gpu.json, workload.json"),
		proxyURL:   fs.String("proxy-url", "http://127.0.0.1:18080", "loopback proxy base URL for Pi E2E"),
		vmBin:      fs.String("vm-bin", "", "remote staged kgrun-vm path for bench-suite (empty discovers /tmp/kgrun/bin/kgrun-vm-*)"),
		profile:    fs.String("profile", "", "9-clause qualification profile (phase2|phase3); delegates to cmd_qualify laptop orchestrator"),
		asJSON:     fs.Bool("json", true, jsonOnlyFlagUsage),
	}
}

func runVerify(fullArgs, args []string) int {
	if hasProfileFlag(args) {
		return runQualifyProfile(args)
	}
	fs, f := buildVerifyFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun verify [flags]", "Run verification suite and collect qualification artifacts")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun verify [--suite id] [--model id] [--engine id] [--hardware id] [--configs-dir configs] [--nsys auto|on|off] [--dry-run] [--out dir] [--proxy-url http://127.0.0.1:18080] [--profile phase2|phase3] [--json]")
	}
	if code := requireJSONOnly(*f.asJSON); code != 0 {
		return code
	}
	suiteID, modelID, engineID, hwID, configsDir := f.suiteID, f.modelID, f.engineID, f.hwID, f.configsDir
	nsysMode, dryRun, outDir, proxyURL, vmBin, profile := f.nsysMode, f.dryRun, f.outDir, f.proxyURL, f.vmBin, f.profile
	if err := validateLoopbackURL(*proxyURL); err != nil {
		return die(2, err)
	}
	if *nsysMode != "auto" && *nsysMode != "on" && *nsysMode != "off" {
		return die(2, "invalid --nsys mode (expected auto|on|off)")
	}
	if *profile != "" {
		if *profile != "phase2" && *profile != "phase3" {
			return die(2, "invalid --profile (expected phase2|phase3)")
		}
		return runQualifyProfile(args)
	}
	opts := qualify.RunOptions{
		SuiteID: *suiteID, HardwareID: *hwID, EngineID: *engineID, ModelID: *modelID,
		ConfigsDir: config.ResolveConfigsDir(*configsDir), NsysMode: *nsysMode, OutDir: *outDir, ProxyBaseURL: *proxyURL, DryRun: *dryRun, VMBinPath: *vmBin,
	}
	if *dryRun {
		res, err := qualify.Run(context.Background(), qualify.RunDeps{}, opts)
		if err != nil {
			return die(1, err)
		}
		if err := writeJSON(res); err != nil {
			return die(1, err)
		}
		return 0
	}
	bundle, err := config.Load(opts.ConfigsDir, config.LoadOptions{})
	if err != nil {
		return die(1, err)
	}
	if err := validateVerifyLocal(bundle, opts); err != nil {
		return die(2, err)
	}
	secret, err := secreturl.Resolve(secreturl.ResolveOptions{})
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hc := secret.HTTPClient(nil, 2*time.Minute)
	jc := jws.New(secret, hc)
	kid, err := jc.EnsureKernel(ctx)
	if err != nil {
		return die(1, secret.ScrubError(err))
	}
	res, err := qualify.Run(ctx, qualify.RunDeps{JWS: jc, KernelID: kid, HTTPClient: &http.Client{Timeout: 2 * time.Minute}}, opts)
	if err != nil {
		return die(1, secret.ScrubError(err))
	}
	if err := writeJSON(res); err != nil {
		return die(1, secret.ScrubError(err))
	}
	if res.Workload == nil || !res.Workload.Gates.OverallPass {
		return 1
	}
	return 0
}

func validateVerifyLocal(bundle *config.Bundle, opts qualify.RunOptions) error {
	suiteID := cmp.Or(opts.SuiteID, bundle.Defaults.DefaultSuite)
	if _, err := bundle.LookupSuite(suiteID); err != nil {
		return err
	}
	hwID := cmp.Or(opts.HardwareID, bundle.Defaults.DefaultHardware)
	if _, err := bundle.LookupHardware(hwID); err != nil {
		return err
	}
	engID := cmp.Or(opts.EngineID, bundle.Defaults.DefaultEngine)
	if _, err := bundle.LookupEngine(engID); err != nil {
		return err
	}
	if opts.ModelID != "" || (bundle.Defaults.DefaultModel != nil && *bundle.Defaults.DefaultModel != "") {
		return plan.ValidateLocal(bundle, plan.Request{
			HardwareID: hwID,
			EngineID:   engID,
			ModelID:    opts.ModelID,
			SuiteID:    suiteID,
		})
	}
	return nil
}
