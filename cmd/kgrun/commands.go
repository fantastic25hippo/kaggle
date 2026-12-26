package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/verify"
)

func loadSecretFallback(args []string, readStdin bool) (*secreturl.SecretURL, error) {
	var r io.Reader
	if readStdin {
		r = os.Stdin
	}
	sec, err := secreturl.Load(args, r)
	if err == nil {
		return sec, nil
	}
	if err.Error() == "missing "+secreturl.EnvVar {
		if urlPath := secreturl.RuntimeURLPath(); urlPath != "" {
			return secreturl.LoadFile(urlPath)
		}
	}
	return nil, err
}

func isKgrunPID(pid int) bool {
	if pid <= 0 {
		return false
	}
	cl, _ := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
	cm, _ := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
	return (len(cl) > 0 && filepath.Base(string(bytes.SplitN(cl, []byte{0}, 2)[0])) == "kgrun") ||
		strings.TrimSpace(string(cm)) == "kgrun"
}

func stopLocalProxy(pidPath string) (bool, error) {
	b, err := os.ReadFile(pidPath)
	if err != nil {
		if os.IsNotExist(err) {
			return false, nil
		}
		return false, err
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 0 || pid == os.Getpid() || !isKgrunPID(pid) {
		_ = os.Remove(pidPath)
		return false, nil
	}
	p, _ := os.FindProcess(pid)
	_ = p.Signal(syscall.SIGTERM)
	for dl := time.Now().Add(2 * time.Second); time.Now().Before(dl) && p.Signal(syscall.Signal(0)) == nil; time.Sleep(50 * time.Millisecond) {
	}
	if p.Signal(syscall.Signal(0)) == nil && isKgrunPID(pid) {
		_ = p.Signal(syscall.SIGKILL)
	}
	_ = os.Remove(pidPath)
	return true, nil
}

func runProbe(fullArgs, args []string) int {
	fs := flag.NewFlagSet("probe", flag.ContinueOnError)
	_ = fs.Bool("json", true, "output JSON")
	timeout := fs.Duration("timeout", probe.DefaultTimeout, "probe timeout")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 || *timeout <= 0 {
		return die(2, "usage: kgrun probe [--json] [--timeout 15s]")
	}
	secret, err := loadSecretFallback(fullArgs, true)
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hc := secret.HTTPClient(nil, *timeout)
	jc := jws.New(secret, hc)
	rep := probe.RunWithBoot(ctx, secret, hc, jc)
	if err := writeJSON(rep); err != nil || !rep.OK {
		return 1
	}
	return 0
}

func runExec(fullArgs, args []string) int {
	fs := flag.NewFlagSet("exec", flag.ContinueOnError)
	timeout := fs.Duration("timeout", 60*time.Second, "command timeout")
	asJSON := fs.Bool("json", false, "output JSON ExecResult")
	fromStdin := fs.Bool("stdin", false, "read shell script from stdin")
	if err := fs.Parse(args); err != nil || *timeout <= 0 {
		return die(2, "usage: kgrun exec [--timeout 60s] [--json] [--stdin] [-- <cmd...>]")
	}
	var script string
	if *fromStdin {
		raw, err := io.ReadAll(io.LimitReader(os.Stdin, 4<<20))
		if err != nil {
			return die(1, err)
		}
		script = string(raw)
	} else {
		cmdArgs := fs.Args()
		if len(cmdArgs) == 0 {
			return die(2, "usage: kgrun exec [--timeout 60s] [--json] [--stdin] [-- <cmd...>]")
		}
		script = strings.Join(cmdArgs, " ")
	}
	if strings.TrimSpace(script) == "" {
		return die(2, "empty command")
	}
	secret, err := loadSecretFallback(nil, !*fromStdin)
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hc := secret.HTTPClient(nil, *timeout+5*time.Second)
	jc := jws.New(secret, hc)
	kid, err := jc.EnsureKernel(ctx)
	if err != nil {
		return die(1, secret.ScrubError(err))
	}
	res, err := jc.ExecShell(ctx, kid, script, *timeout)
	if err != nil {
		return die(1, secret.ScrubError(err))
	}
	if *asJSON {
		if err := writeJSON(res); err != nil {
			return die(1, err)
		}
	} else {
		if res.Stdout != "" {
			_, _ = io.WriteString(os.Stdout, res.Stdout)
		}
		if res.Stderr != "" {
			_, _ = io.WriteString(os.Stderr, res.Stderr)
		}
	}
	if res.TimedOut && res.ExitCode == 0 {
		return 124
	}
	return res.ExitCode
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

func posixSingleQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func stopRemoteScript(b remoteBootFile) string {
	var sb strings.Builder
	sb.WriteString("check_and_kill() {\n")
	sb.WriteString("  pid=\"$1\"; pgid=\"$2\"; want_st=\"$3\"; want_cmd=\"$4\"; is_grp=\"$5\"\n")
	sb.WriteString("  [ -n \"$pid\" ] && [ \"$pid\" -gt 0 ] 2>/dev/null || return 2\n")
	sb.WriteString("  [ -r \"/proc/$pid/stat\" ] || return 2\n")
	sb.WriteString("  cur_st=$(awk '{print $22}' \"/proc/$pid/stat\" 2>/dev/null || true)\n")
	sb.WriteString("  cur_cmd=$(tr '\\0' ' ' < \"/proc/$pid/cmdline\" 2>/dev/null || true)\n")
	sb.WriteString("  if [ -n \"$want_st\" ] && [ \"$cur_st\" != \"$want_st\" ]; then return 3; fi\n")
	sb.WriteString("  if [ -n \"$want_cmd\" ] && ! printf '%s' \"$cur_cmd\" | grep -qF \"$want_cmd\"; then return 3; fi\n")
	sb.WriteString("  if [ \"$is_grp\" = \"1\" ] && [ -n \"$pgid\" ] && [ \"$pgid\" -gt 0 ] 2>/dev/null; then\n")
	sb.WriteString("    kill -TERM -\"$pgid\" 2>/dev/null || kill -TERM \"$pid\" 2>/dev/null || true\n")
	sb.WriteString("    sleep 1\n")
	sb.WriteString("    kill -0 \"$pid\" 2>/dev/null && (kill -KILL -\"$pgid\" 2>/dev/null || kill -KILL \"$pid\" 2>/dev/null || true)\n")
	sb.WriteString("  else\n")
	sb.WriteString("    kill -TERM \"$pid\" 2>/dev/null || true\n")
	sb.WriteString("    sleep 1\n")
	sb.WriteString("    kill -0 \"$pid\" 2>/dev/null && kill -KILL \"$pid\" 2>/dev/null || true\n")
	sb.WriteString("  fi\n")
	sb.WriteString("  return 0\n}\n")
	fmt.Fprintf(&sb, "check_and_kill %d %d %s %s 1; ec_e=$?\n", b.PID, b.PGID, posixSingleQuote(b.PIDStartTime), posixSingleQuote(b.CmdlineMatch))
	fmt.Fprintf(&sb, "check_and_kill %d 0 %s '' 0; ec_d=$?\n", b.DmonPID, posixSingleQuote(b.DmonStart))
	sb.WriteString("printf 'STOP_EC:%d:%d\\n' \"$ec_e\" \"$ec_d\"\n")
	return sb.String()
}

func parseVRAMLines(out string) []int {
	var vals []int
	for _, line := range strings.Split(out, "\n") {
		s := strings.TrimSpace(line)
		if s == "" {
			continue
		}
		if v, err := strconv.Atoi(s); err == nil {
			vals = append(vals, v)
		}
	}
	return vals
}

func runStop(fullArgs, args []string) int {
	fs := flag.NewFlagSet("stop", flag.ContinueOnError)
	keepProxy := fs.Bool("keep-proxy", false, "keep local proxy running")
	vramTO := fs.Duration("vram-timeout", 15*time.Second, "timeout waiting for VRAM baseline")
	baseline := fs.Int("vram-baseline-mib", 256, "per-GPU VRAM baseline MiB")
	pidPath := fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile")
	allowEmptyVRAM := fs.Bool("allow-empty-vram", false, "allow empty nvidia-smi output (CPU/mock runs)")
	_ = fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 || *vramTO <= 0 || *baseline < 0 {
		return die(2, "usage: kgrun stop [--keep-proxy] [--vram-timeout 15s] [--vram-baseline-mib 256] [--allow-empty-vram] [--json]")
	}
	secret, err := loadSecretFallback(fullArgs, true)
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	hc := secret.HTTPClient(nil, *vramTO+5*time.Second)
	jc := jws.New(secret, hc)
	out := stopResult{KeptProxy: *keepProxy}

	kid, err := jc.EnsureKernel(ctx)
	if err != nil {
		out.Error = secret.ScrubError(err).Error()
		_ = writeJSON(out)
		return 1
	}

	bootRes, err := jc.ExecShell(ctx, kid, "cat /tmp/kgrun/state/boot.json 2>/dev/null || true", 15*time.Second)
	if err != nil {
		out.Error = secret.ScrubError(err).Error()
		_ = writeJSON(out)
		return 1
	}
	var boot remoteBootFile
	if raw := strings.TrimSpace(bootRes.Stdout); raw != "" {
		_ = json.Unmarshal([]byte(raw), &boot)
	}

	if boot.PID > 0 || boot.DmonPID > 0 {
		kRes, kErr := jc.ExecShell(ctx, kid, stopRemoteScript(boot), 15*time.Second)
		if kErr != nil {
			out.Error = secret.ScrubError(kErr).Error()
			_ = writeJSON(out)
			return 1
		}
		for _, line := range strings.Split(kRes.Stdout, "\n") {
			if strings.HasPrefix(line, "STOP_EC:") {
				parts := strings.Split(strings.TrimPrefix(strings.TrimSpace(line), "STOP_EC:"), ":")
				if len(parts) == 2 {
					switch parts[0] {
					case "0":
						out.KilledEngine = true
					case "3":
						out.RefusedMismatch = true
					}
					switch parts[1] {
					case "0":
						out.KilledDmon = true
					case "3":
						out.RefusedMismatch = true
					}
				}
			}
		}
	}

	checkHealthDown := func() bool {
		req, re := secret.NewRequest(ctx, http.MethodGet, "/proxy/8080/health", "", nil)
		if re != nil {
			return true
		}
		resp, re := hc.Do(req)
		if re != nil {
			return true
		}
		_ = resp.Body.Close()
		return resp.StatusCode != http.StatusOK
	}

	dl := time.Now().Add(*vramTO)
	vramOK := false
	for {
		vRes, vErr := jc.ExecShell(ctx, kid, "nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true", 10*time.Second)
		if vErr == nil {
			out.VRAMUsedMiB = parseVRAMLines(vRes.Stdout)
			allLow := len(out.VRAMUsedMiB) > 0
			for _, m := range out.VRAMUsedMiB {
				if m > *baseline {
					allLow = false
					break
				}
			}
			vramOK = allLow || (*allowEmptyVRAM && len(out.VRAMUsedMiB) == 0)
		}
		out.HealthDown = checkHealthDown()
		if vramOK && out.HealthDown {
			break
		}
		if time.Now().After(dl) {
			break
		}
		time.Sleep(250 * time.Millisecond)
	}

	if !*keepProxy {
		stopped, _ := stopLocalProxy(*pidPath)
		out.StoppedProxy = stopped
	}

	out.Stopped = vramOK && out.HealthDown && !out.RefusedMismatch
	if !out.Stopped && out.Error == "" {
		if out.RefusedMismatch {
			out.Error = "refused to kill mismatched pid/starttime/cmdline"
		} else {
			out.Error = "timed out waiting for VRAM baseline or health down"
		}
	}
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
	rep := statusReport{
		LocalProxy: localProxyStatus{PIDFile: *pidPath, Listen: *listen},
	}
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

func runModels(args []string) int {
	if len(args) < 1 || args[0] != "export-pi" {
		return die(2, "usage: kgrun models export-pi [--configs-dir configs] [--include-archived]")
	}
	fs := flag.NewFlagSet("models export-pi", flag.ContinueOnError)
	configsDir := fs.String("configs-dir", "configs", "path to configs directory")
	includeArchived := fs.Bool("include-archived", false, "include archived models")
	if err := fs.Parse(args[1:]); err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun models export-pi [--configs-dir configs] [--include-archived]")
	}
	bundle, err := config.Load(*configsDir, config.LoadOptions{IncludeArchived: *includeArchived})
	if err != nil {
		return die(1, err)
	}
	exported, err := config.ExportPiProvider(bundle, config.PiExportOptions{IncludeArchived: *includeArchived})
	if err != nil {
		return die(1, err)
	}
	if err := writeJSON(exported); err != nil {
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

func runVerify(fullArgs, args []string) int {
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
	_ = fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun verify [--suite id] [--model id] [--engine id] [--hardware id] [--configs-dir configs] [--nsys auto|on|off] [--dry-run] [--out dir] [--proxy-url http://127.0.0.1:18080] [--json]")
	}
	if err := validateLoopbackURL(*proxyURL); err != nil {
		return die(2, err)
	}
	if *nsysMode != "auto" && *nsysMode != "on" && *nsysMode != "off" {
		return die(2, "invalid --nsys mode (expected auto|on|off)")
	}
	opts := verify.RunOptions{
		SuiteID:      *suiteID,
		HardwareID:   *hwID,
		EngineID:     *engineID,
		ModelID:      *modelID,
		ConfigsDir:   *configsDir,
		NsysMode:     *nsysMode,
		OutDir:       *outDir,
		ProxyBaseURL: *proxyURL,
		DryRun:       *dryRun,
	}
	if *dryRun {
		res, err := verify.Run(context.Background(), verify.RunDeps{}, opts)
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
	res, err := verify.Run(ctx, verify.RunDeps{
		JWS:        jc,
		KernelID:   kid,
		HTTPClient: &http.Client{Timeout: 2 * time.Minute},
	}, opts)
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
