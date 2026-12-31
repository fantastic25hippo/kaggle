package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"net"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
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

type remoteBootFile struct {
	State        string `json:"state,omitempty"`
	PlanSHA256   string `json:"plan_sha256,omitempty"`
	PID          int    `json:"pid,omitempty"`
	PGID         int    `json:"pgid,omitempty"`
	PIDStartTime string `json:"pid_starttime,omitempty"`
	CmdlineMatch string `json:"cmdline_match,omitempty"`
	DmonPID      int    `json:"dmon_pid,omitempty"`
	DmonStart    string `json:"dmon_starttime,omitempty"`
	Error        string `json:"error,omitempty"`
}

type stopResult struct {
	Stopped         bool   `json:"stopped"`
	VRAMUsedMiB     []int  `json:"vram_used_mib,omitempty"`
	HealthDown      bool   `json:"health_down"`
	KeptProxy       bool   `json:"kept_proxy"`
	KilledEngine    bool   `json:"killed_engine"`
	KilledDmon      bool   `json:"killed_dmon"`
	RefusedMismatch bool   `json:"refused_mismatch,omitempty"`
	StoppedProxy    bool   `json:"stopped_proxy"`
	Error           string `json:"error,omitempty"`
}

type stopOptions struct {
	keepProxy, allowEmptyVRAM bool
	timeout, vramTimeout      time.Duration
	baselineMiB               int
	pidPath                   string
}

func posixSingleQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func stopRemoteScript(b remoteBootFile) string {
	return fmt.Sprintf(`check_and_kill() {
  pid="$1"; pgid="$2"; want_st="$3"; want_cmd="$4"; is_grp="$5"
  [ -n "$pid" ] && [ "$pid" -gt 0 ] 2>/dev/null || return 2
  [ -r "/proc/$pid/stat" ] || return 2
  cur_st=$(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null | awk '{print $20}')
  cur_cmd=$(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null || true)
  if [ -n "$want_st" ] && [ "$cur_st" != "$want_st" ]; then return 3; fi
  if [ -n "$want_cmd" ] && ! printf '%%s' "$cur_cmd" | grep -qF "$want_cmd"; then return 3; fi
  if [ "$is_grp" = "1" ] && [ -n "$pgid" ] && [ "$pgid" -gt 0 ] 2>/dev/null; then
    kill -TERM -"$pgid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    sleep 1
    kill -0 "$pid" 2>/dev/null && (kill -KILL -"$pgid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true)
  else
    kill -TERM "$pid" 2>/dev/null || true
    sleep 1
    kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null || true
  fi
  return 0
}
check_and_kill %d %d %s %s 1; ec_e=$?
check_and_kill %d 0 %s '' 0; ec_d=$?
rm -f /tmp/kgrun/state/dmon.pid 2>/dev/null || true
printf 'STOP_EC:%%d:%%d\n' "$ec_e" "$ec_d"
`, b.PID, b.PGID, posixSingleQuote(b.PIDStartTime), posixSingleQuote(b.CmdlineMatch), b.DmonPID, posixSingleQuote(b.DmonStart))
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
	_ = resp.Body.Close()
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
	out := stopResult{KeptProxy: opts.keepProxy}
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
	bootRes, err := jc.ExecShell(ctx, kid, "cat /tmp/kgrun/state/boot.json 2>/dev/null || true", remTO(15*time.Second))
	if err != nil {
		return fail(err)
	}
	var boot remoteBootFile
	if raw := strings.TrimSpace(bootRes.Stdout); raw != "" {
		_ = json.Unmarshal([]byte(raw), &boot)
	}
	pidAbsent := boot.PID <= 0 && boot.DmonPID <= 0
	if !pidAbsent {
		kRes, kErr := jc.ExecShell(ctx, kid, stopRemoteScript(boot), remTO(15*time.Second))
		if kErr != nil {
			return fail(kErr)
		}
		for _, line := range strings.Split(kRes.Stdout, "\n") {
			if parts := strings.Split(strings.TrimPrefix(strings.TrimSpace(line), "STOP_EC:"), ":"); strings.HasPrefix(line, "STOP_EC:") && len(parts) == 2 {
				out.KilledEngine = out.KilledEngine || parts[0] == "0"
				out.KilledDmon = out.KilledDmon || parts[1] == "0"
				out.RefusedMismatch = out.RefusedMismatch || parts[0] == "3" || parts[1] == "3"
				if parts[0] == "2" && parts[1] == "2" {
					pidAbsent = true
				}
			}
		}
	}
	checkVRAM := func(capD time.Duration) bool {
		if ctx.Err() != nil {
			return false
		}
		vRes, vErr := jc.ExecShell(ctx, kid, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true", remTO(capD))
		if vErr != nil {
			return false
		}
		out.VRAMUsedMiB = parseVRAMLines(vRes.Stdout)
		allLow := len(out.VRAMUsedMiB) > 0
		for _, m := range out.VRAMUsedMiB {
			if m > opts.baselineMiB {
				allLow = false
				break
			}
		}
		return allLow || (opts.allowEmptyVRAM && len(out.VRAMUsedMiB) == 0)
	}
	vramOK := false
	if pidAbsent {
		vramOK = checkVRAM(5 * time.Second)
		out.HealthDown = checkHealthDown(ctx, secret, hc)
	} else {
		dl := time.Now().Add(opts.vramTimeout)
		if cdl, ok := ctx.Deadline(); ok && cdl.Before(dl) {
			dl = cdl
		}
		for {
			vramOK = checkVRAM(10 * time.Second)
			out.HealthDown = checkHealthDown(ctx, secret, hc)
			if (vramOK && out.HealthDown) || ctx.Err() != nil || !sleepForPoll(dl, stopVRAMPollInterval) {
				break
			}
		}
	}
	stopProxy()
	out.Stopped = vramOK && out.HealthDown && !out.RefusedMismatch
	if !out.Stopped && out.Error == "" {
		if out.RefusedMismatch {
			out.Error = "refused to kill mismatched pid/starttime/cmdline"
		} else {
			out.Error = "timed out waiting for VRAM baseline or health down"
		}
	}
	return out
}

func runStop(fullArgs, args []string) int {
	fs := flag.NewFlagSet("stop", flag.ContinueOnError)
	keepProxy := fs.Bool("keep-proxy", false, "keep local proxy running")
	timeout := fs.Duration("timeout", stopHardTimeoutCap, "overall stop timeout (capped at 30s)")
	vramTO := fs.Duration("vram-timeout", 15*time.Second, "timeout waiting for VRAM baseline")
	baseline := fs.Int("vram-baseline-mib", 256, "per-GPU VRAM baseline MiB")
	pidPath := fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile")
	allowEmptyVRAM := fs.Bool("allow-empty-vram", false, "allow empty nvidia-smi output (CPU/mock runs)")
	_ = fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 || *timeout <= 0 || *vramTO <= 0 || *baseline < 0 {
		return die(2, "usage: kgrun stop [--keep-proxy] [--timeout 30s] [--vram-timeout 15s] [--vram-baseline-mib 256] [--allow-empty-vram] [--json]")
	}
	*timeout = min(*timeout, stopHardTimeoutCap)
	*vramTO = min(*vramTO, *timeout)
	secret, err := loadSecretFallback(fullArgs, true)
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	out := executeStop(ctx, secret, stopOptions{
		keepProxy: *keepProxy, allowEmptyVRAM: *allowEmptyVRAM,
		timeout: *timeout, vramTimeout: *vramTO, baselineMiB: *baseline, pidPath: *pidPath,
	})
	if err := writeJSON(out); err != nil || !out.Stopped {
		return 1
	}
	return 0
}

type localProxyStatus struct {
	PID     int    `json:"pid,omitempty"`
	PIDFile string `json:"pidfile"`
	Listen  string `json:"listen"`
	Alive   bool   `json:"alive"`
}

type statusReport struct {
	LocalProxy localProxyStatus `json:"local_proxy"`
	RemoteBoot json.RawMessage  `json:"remote_boot,omitempty"`
	RemoteGPU  json.RawMessage  `json:"remote_gpu,omitempty"`
	RemoteErr  string           `json:"remote_error,omitempty"`
}

func runStatus(fullArgs, args []string) int {
	fs := flag.NewFlagSet("status", flag.ContinueOnError)
	pidPath := fs.String("pidfile", "/tmp/kgrun.pid", "local proxy pidfile")
	listen := fs.String("listen", "127.0.0.1:18080", "local proxy listen address")
	timeout := fs.Duration("timeout", 15*time.Second, "remote status timeout")
	_ = fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 || *timeout <= 0 {
		return die(2, "usage: kgrun status [--pidfile path] [--listen addr] [--timeout 15s] [--json]")
	}
	rep := statusReport{LocalProxy: localProxyStatus{PIDFile: *pidPath, Listen: *listen}}
	if b, err := os.ReadFile(*pidPath); err == nil {
		if pid, pe := strconv.Atoi(strings.TrimSpace(string(b))); pe == nil && isKgrunPID(pid) {
			rep.LocalProxy.PID = pid
			p, _ := os.FindProcess(pid)
			rep.LocalProxy.Alive = p.Signal(syscall.Signal(0)) == nil
		}
	}
	secret, err := loadSecretFallback(fullArgs, false)
	if err != nil {
		rep.RemoteErr = err.Error()
		_ = writeJSON(rep)
		return 0
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hc := secret.HTTPClient(nil, *timeout)
	jc := jws.New(secret, hc)
	kid, err := jc.EnsureKernel(ctx)
	if err != nil {
		rep.RemoteErr = secret.ScrubError(err).Error()
		_ = writeJSON(rep)
		return 0
	}
	readJSONFile := func(path string) json.RawMessage {
		res, re := jc.ExecShell(ctx, kid, "cat "+path+" 2>/dev/null || true", *timeout)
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
	if err := writeJSON(rep); err != nil {
		return die(1, err)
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
	h := strings.ToLower(u.Hostname())
	if h != "127.0.0.1" && h != "localhost" && h != "::1" {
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

func runVerify(fullArgs, args []string) int {
	if hasProfileFlag(args) {
		return runQualifyProfile(args)
	}
	fs := flag.NewFlagSet("verify", flag.ContinueOnError)
	suiteID := fs.String("suite", "", "verification suite id (defaults to configs/defaults.json)")
	modelID := fs.String("model", "", "model cartridge id")
	engineID := fs.String("engine", "", "engine config id")
	hwID := fs.String("hardware", "", "hardware config id")
	configsDir := fs.String("configs-dir", "configs", "path to configs directory")
	nsysMode := fs.String("nsys", "auto", "nsys profiling mode (auto|on|off)")
	dryRun := fs.Bool("dry-run", false, "validate configs and fixture with zero GPU/network spend")
	outDir := fs.String("out", "", "directory to write boot.json, gpu.json, workload.json")
	proxyURL := fs.String("proxy-url", "http://127.0.0.1:18080", "loopback proxy base URL for Pi E2E")
	vmBin := fs.String("vm-bin", "", "remote staged kgrun-vm path for bench-suite (empty discovers /tmp/kgrun/bin/kgrun-vm-*)")
	profile := fs.String("profile", "", "9-clause qualification profile (phase2|phase3); delegates to cmd_qualify laptop orchestrator")
	_ = fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun verify [--suite id] [--model id] [--engine id] [--hardware id] [--configs-dir configs] [--nsys auto|on|off] [--dry-run] [--out dir] [--proxy-url http://127.0.0.1:18080] [--profile phase2|phase3] [--json]")
	}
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
		ConfigsDir: *configsDir, NsysMode: *nsysMode, OutDir: *outDir, ProxyBaseURL: *proxyURL, DryRun: *dryRun, VMBinPath: *vmBin,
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
	secret, err := resolveSecret(false, false)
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
