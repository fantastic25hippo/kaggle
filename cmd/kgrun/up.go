package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func defaultRuntimeFile(name, fallback string) string {
	if dir := os.Getenv("XDG_RUNTIME_DIR"); dir != "" {
		return filepath.Join(dir, name)
	}
	return fallback
}

// openNoFollow creates/opens a regular file without following symlinks (O_NOFOLLOW).
func openNoFollow(path string, flags int, perm os.FileMode) (*os.File, error) {
	if fi, err := os.Lstat(path); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
		return nil, fmt.Errorf("refusing non-regular or symlink: %s", path)
	} else if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	return os.OpenFile(path, flags|syscall.O_NOFOLLOW, perm)
}

func writeFileNoFollow(path string, data []byte, perm os.FileMode) error {
	f, err := openNoFollow(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, perm)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := f.Write(data); err != nil {
		return err
	}
	return f.Chmod(perm)
}

func clipIO(clearTool string) (string, string, bool, error) {
	if clearTool != "" {
		cl := map[string][]string{"xclip": {"xclip", "-i", "-selection", "clipboard"}, "xsel": {"xsel", "-bc"}, "wl-paste": {"wl-copy", "--clear"}}[clearTool]
		cc := exec.Command(cl[0], cl[1:]...)
		cc.Stdin = bytes.NewReader(nil)
		return "", "", true, cc.Run()
	}
	for _, c := range map[bool][][]string{false: {{"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}, {"wl-paste", "--no-newline"}}, true: {{"wl-paste", "--no-newline"}, {"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}}}[os.Getenv("WAYLAND_DISPLAY") != ""] {
		if _, e := exec.LookPath(c[0]); e == nil {
			out, oe := exec.Command(c[0], c[1:]...).Output()
			return string(out), c[0], true, oe
		}
	}
	return "", "", false, nil
}

func runSaveURL(args []string) int {
	if len(args) != 0 {
		return die(2, "usage: kgrun save-url")
	}
	urlPath := secreturl.RuntimeURLPath()
	if urlPath == "" {
		return die(1, "KGRUN_URL_FILE or XDG_RUNTIME_DIR not set")
	}
	fi, fe := os.Stdin.Stat()
	sec, err := secreturl.Resolve(secreturl.ResolveOptions{
		ReadStdin: fe == nil && fi.Mode()&os.ModeCharDevice == 0,
		Stdin:     os.Stdin,
		SkipFile:  true,
	})
	var clipTool string
	if errors.Is(err, secreturl.ErrMissingEnvVar) {
		raw, t, ok, ce := clipIO("")
		if !ok {
			return die(1, "no clipboard CLI found")
		}
		if ce != nil {
			return die(1, "clipboard read failed")
		}
		sec, err = secreturl.Parse(raw)
		if err != nil {
			return die(1, err)
		}
		clipTool = t
	} else if err != nil {
		return die(1, err)
	}
	if err := secreturl.SaveFile(urlPath, sec); err != nil {
		return die(1, err)
	}
	if clipTool != "" {
		_, _, _, _ = clipIO(clipTool)
	}
	fmt.Println(`{"saved":true}`)
	return 0
}

type upResponse struct {
	Ready         bool                  `json:"ready"`
	Listen        string                `json:"listen"`
	Bootstrapped  bool                  `json:"bootstrapped"`
	Noop          bool                  `json:"noop,omitempty"`
	PlanSHA256    string                `json:"plan_sha256,omitempty"`
	HardwareID    string                `json:"hardware_id,omitempty"`
	EngineID      string                `json:"engine_id,omitempty"`
	ModelID       string                `json:"model_id,omitempty"`
	LiveP2P       bool                  `json:"live_p2p,omitempty"`
	LocalBound    bool                  `json:"local_bound"`
	UpstreamReady bool                  `json:"upstream_ready"`
	V1ModelsReady bool                  `json:"v1_models_ready,omitempty"`
	PiSynced      bool                  `json:"pi_synced,omitempty"`
	UpTimingsMS   upTimingsMS           `json:"up_timings_ms"`
	Boot          *collect.BootArtifact `json:"boot,omitempty"`
	GPU           *collect.GPUArtifact  `json:"gpu,omitempty"`
}

func engineNeedsP2P(eng config.Engine) bool {
	for _, ov := range eng.P2POverrides {
		if len(ov.Params)+len(ov.ExtraArgs)+len(ov.Env) > 0 {
			return true
		}
	}
	return false
}

func populateModelLoadStats(ba *collect.BootArtifact, bundle *config.Bundle, modelID string) {
	if ba == nil || ba.ModelSizeBytes != 0 || bundle == nil {
		return
	}
	var total int64
	for _, f := range bundle.Models[modelID].Artifact.Files {
		total += f.SizeBytes
	}
	if total > 0 {
		ba.ModelSizeBytes, ba.EffectiveLoadGiBS = total, collect.ComputeEffectiveLoadGiBS(total, int64(ba.TimingsMS["launch_to_ready"]))
	}
}

func runUp(args []string) int {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	listen, configsDir := fs.String("listen", "127.0.0.1:18080", "loopback listen address"), fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)")
	logPath, pidPath := fs.String("log", defaultRuntimeFile("kgrun.log", "/tmp/kgrun.log"), "local proxy log path"), fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile path")
	fromClip, skipBoot := fs.Bool("from-clipboard", false, "read Kaggle URL from clipboard"), fs.Bool("skip-bootstrap", false, "skip remote probe/bootstrap")
	readStdin := fs.Bool("read-stdin", false, "read Kaggle URL from stdin")
	bootTO := fs.Duration("bootstrap-timeout", 3*time.Minute, "remote bootstrap timeout")
	model, engine := fs.String("model", "", "model cartridge id"), fs.String("engine", "", "engine config id")
	hardware, suite := fs.String("hardware", "", "hardware config id"), fs.String("suite", "", "suite config id")
	kvType := fs.String("kv-type", "", "KV cache dtype override")
	var ctxSize int
	fs.IntVar(&ctxSize, "ctx", 0, "context size override")
	fs.IntVar(&ctxSize, "context-length", 0, "alias for --ctx")
	installPi := fs.Bool("install-pi", false, "sync Pi and T3 models.json during bring-up")
	var piDir string
	fs.StringVar(&piDir, "pi-dir", "", "Pi agent directory containing models.json (explicit target for --install-pi)")
	fs.StringVar(&piDir, "agent-dir", "", "alias for --pi-dir")
	force, reconf := fs.Bool("force", false, "force restart even if plan_sha256 matches"), fs.Bool("reconfigure", false, "legacy alias for --force")
	collectGPU, saveStderr := fs.Bool("collect-gpu", false, "collect remote GPU/host telemetry during up"), fs.Bool("save-stderr", false, "fetch engine stderr snippet even on clean READY")
	_ = fs.Bool("json", true, "output JSON")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			fs.SetOutput(os.Stderr)
			fs.Usage()
			return 0
		}
		return die(2, err)
	}
	if fs.NArg() > 0 {
		return die(2, "unexpected positional arguments")
	}
	visited := map[string]bool{}
	fs.Visit(func(f *flag.Flag) { visited[f.Name] = true })
	if (visited["pi-dir"] || visited["agent-dir"]) && strings.TrimSpace(piDir) == "" {
		return die(2, "kgrun up: --pi-dir/--agent-dir requires a path")
	}
	if err := secreturl.ValidateLoopbackListen(*listen); err != nil {
		return die(2, err)
	}
	if err := validateUpFlags(*model, ctxSize, *kvType, *skipBoot, *reconf || *force); err != nil {
		return die(2, err)
	}
	resolvedConfigsDir := config.ResolveConfigsDir(*configsDir)
	var clipTool string
	var clipFn func() (*secreturl.SecretURL, error)
	if *fromClip {
		clipFn = func() (*secreturl.SecretURL, error) {
			raw, t, ok, ce := clipIO("")
			if !ok || ce != nil {
				return nil, nil
			}
			u, pe := secreturl.Parse(raw)
			if pe != nil {
				return nil, nil
			}
			clipTool = t
			return u, nil
		}
	}
	sec, err := secreturl.Resolve(secreturl.ResolveOptions{
		Clipboard: clipFn,
		ReadStdin: *readStdin,
		Stdin:     os.Stdin,
	})
	if err != nil {
		return die(1, err)
	}
	if urlPath := secreturl.RuntimeURLPath(); urlPath != "" {
		if err := secreturl.SaveFile(urlPath, sec); err != nil {
			return die(1, err)
		}
	}
	if clipTool != "" {
		_, _, _, _ = clipIO(clipTool)
	}
	started, runID := time.Now(), time.Now().UTC().Format("20060102T150405.000000Z")
	var engineLog, expectedModelID string
	var modelAliases map[string]string
	for _, p := range []string{*logPath, *pidPath} {
		if err := os.MkdirAll(filepath.Dir(p), 0o700); err != nil {
			return die(1, "cannot create runtime dir")
		}
	}
	lf, e2 := openNoFollow(*logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if e2 != nil {
		return die(1, fmt.Sprintf("cannot open log file: %v", e2))
	}
	defer lf.Close()
	if fi, err := os.Lstat(*pidPath); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
		return die(1, fmt.Sprintf("refusing non-regular or symlink pidfile: %s", *pidPath))
	}
	exe, e1 := os.Executable()
	if e1 != nil {
		return die(1, "cannot locate executable")
	}
	flog, modelVal, kvVal := newLogger(lf), cmp.Or(*model, "default"), cmp.Or(*kvType, "f16")
	prog := newProgressReporter(os.Stderr, sec, "kgrun up")
	fail := func(ev, launcher, msg string, e error) int {
		flog.Error(ev, "event", ev, "listen", *listen, "model", modelVal, "launcher", launcher, "duration_ms", time.Since(started).Milliseconds(), "err", sec.ScrubError(e))
		return die(1, msg)
	}
	resp := upResponse{Listen: *listen}
	flog.Info("up_start", "event", "up_start", "listen", *listen, "model", modelVal, "ctx", ctxSize, "kv_type", kvVal, "reconfigure", *force || *reconf, "force", *force || *reconf, "skip_bootstrap", *skipBoot)
	if !*skipBoot {
		ctx, cancel := context.WithTimeout(context.Background(), *bootTO)
		defer cancel()
		tPhase := prog.phaseStart("config_load")
		bundle, err := config.Load(resolvedConfigsDir, config.LoadOptions{})
		resp.UpTimingsMS.ConfigLoadMS = time.Since(tPhase).Milliseconds()
		if err != nil {
			prog.phaseFail("config_load", tPhase, err)
			return fail("up_config_failed", "", sec.ScrubError(err).Error(), err)
		}
		prog.phaseDone("config_load", tPhase, "")
		eng, engOK := bundle.Engines[cmp.Or(*engine, bundle.Defaults.DefaultEngine)]
		hc := sec.HTTPClient(nil, 30*time.Second)
		jc := jws.New(sec, hc)
		tPhase = prog.phaseStart("ensure_kernel")
		kid, err := jc.EnsureKernel(ctx)
		resp.UpTimingsMS.EnsureKernelMS = time.Since(tPhase).Milliseconds()
		if err != nil {
			prog.phaseFail("ensure_kernel", tPhase, err)
			return fail("up_bootstrap_failed", "", sec.ScrubError(err).Error(), err)
		}
		prog.phaseDone("ensure_kernel", tPhase, "")
		if *collectGPU || (engOK && engineNeedsP2P(eng)) {
			tPhase = prog.phaseStart("collect_gpu")
			gpuArt, gpuErr := collect.CollectGPU(ctx, jc, kid, collect.GPUCollectOptions{RunID: runID, Timeout: 30 * time.Second})
			resp.UpTimingsMS.CollectGPUMS = time.Since(tPhase).Milliseconds()
			if gpuErr == nil {
				resp.GPU, resp.LiveP2P = gpuArt, gpuArt.LiveP2P()
				prog.phaseDone("collect_gpu", tPhase, fmt.Sprintf("live_p2p=%t", resp.LiveP2P))
			} else {
				prog.phaseFail("collect_gpu", tPhase, gpuErr)
			}
		}
		req := plan.Request{HardwareID: *hardware, EngineID: *engine, ModelID: *model, SuiteID: *suite, LiveP2P: resp.LiveP2P, CtxOverride: ctxSize}
		if *kvType != "" {
			req.ParamOverrides = map[string]any{"kv_type": *kvType}
		}
		tPhase = prog.phaseStart("plan_compile")
		rp, err := plan.Compile(bundle, req)
		resp.UpTimingsMS.PlanCompileMS = time.Since(tPhase).Milliseconds()
		if err != nil {
			prog.phaseFail("plan_compile", tPhase, err)
			return fail("up_plan_failed", "", sec.ScrubError(err).Error(), err)
		}
		expectedModelID, modelAliases = deriveModelAliases(bundle, rp)
		prog.phaseDone("plan_compile", tPhase, fmt.Sprintf("engine=%s model=%s", rp.EngineID, rp.ModelID))
		resp.PlanSHA256, resp.HardwareID, resp.EngineID, resp.ModelID = rp.PlanSHA256, rp.HardwareID, rp.EngineID, rp.ModelID
		if resp.GPU != nil {
			resp.GPU.PlanSHA256 = rp.PlanSHA256
		}
		checkUpstreamHealth := func() bool {
			if hreq, he := sec.NewRequest(ctx, http.MethodGet, "/proxy/8080/health", "", nil); he == nil {
				if hresp, he := hc.Do(hreq); he == nil {
					httpbody.DrainAndClose(hresp.Body)
					return hresp.StatusCode == http.StatusOK
				}
			}
			return false
		}
		setPhase, stopHeartbeat := prog.startPhaseHeartbeat(ctx, "")
		bs, be := supervisor.StageAndStart(ctx, jc, kid, rp, bundle, supervisor.StageConfig{
			Force:   *force || *reconf,
			OnPhase: setPhase,
		})
		stopHeartbeat()
		if bs != nil && (*saveStderr || bs.State == "FAILED") {
			if rawLog, le := supervisor.FetchEngineStderrSnippet(ctx, jc, kid, supervisor.DefaultRemoteDir, supervisor.MaxEngineStderrBytes); le == nil {
				engineLog = sec.Scrub(rawLog)
			} else {
				flog.Warn("engine_stderr_fetch_failed", "event", "engine_stderr_fetch_failed", "err", sec.ScrubError(le))
			}
		}
		if be != nil {
			if engineLog != "" {
				flog.Error("engine_stderr_tail", "event", "engine_stderr_tail", "stderr_tail", engineLog)
			}
			return fail("up_bootstrap_failed", "", sec.ScrubError(be).Error(), be)
		}
		resp.UpTimingsMS.StageFilesMS, resp.UpTimingsMS.SupervisorStartMS = bs.StageFilesMS, bs.SupervisorStartMS
		bsBytes, _ := json.Marshal(bs)
		if ba, ae := collect.AssembleBoot(rp, bsBytes, engineLog, runID); ae == nil {
			populateModelLoadStats(ba, bundle, rp.ModelID)
			resp.Boot = ba
		}
		resp.Noop, resp.Bootstrapped = bs.Reused, !bs.Reused
		resp.UpstreamReady = (bs != nil && bs.State == "READY") || checkUpstreamHealth()
	} else {
		resp.UpstreamReady = true
	}
	tProxy := prog.phaseStart("local_proxy")
	lockFile, le := openNoFollow(*pidPath+".lock", os.O_CREATE|os.O_RDWR, 0o600)
	if le != nil {
		return fail("up_lock_failed", "", fmt.Sprintf("cannot open lockfile: %v", le), le)
	}
	defer lockFile.Close()
	if err := syscall.Flock(int(lockFile.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return fail("up_lock_busy", "", "another kgrun up holds the lock", err)
	}
	defer func() { _ = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN) }()
	_, _ = stopLocalProxy(*pidPath)
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool { return strings.HasPrefix(kv, secreturl.EnvVar+"=") })
	useSD := os.Getenv("KGRUN_NO_SYSTEMD") != "1" && func() bool { _, e := exec.LookPath("systemd-run"); return e == nil }() && (os.Getenv("DBUS_SESSION_BUS_ADDRESS") != "" || (os.Getenv("XDG_RUNTIME_DIR") != "" && func() bool { _, e := os.Stat(filepath.Join(os.Getenv("XDG_RUNTIME_DIR"), "bus")); return e == nil }()))
	serveArgs := buildServeArgs(*listen, expectedModelID, modelAliases)
	for _, sd := range map[bool][]bool{true: {true, false}, false: {false}}[useSD] {
		launcher := map[bool]string{true: "systemd", false: "setsid"}[sd]
		sdArgs := append([]string{"--user", "--scope", "--unit=kgrun-serve-" + strconv.Itoa(os.Getpid()), "--collect", "--", exe}, serveArgs...)
		cmd := map[bool]*exec.Cmd{true: exec.Command("systemd-run", sdArgs...), false: exec.Command(exe, serveArgs...)}[sd]
		if !sd {
			cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		}
		cmd.Stdout, cmd.Stderr, cmd.Env = lf, lf, env
		pw, e := cmd.StdinPipe()
		if e == nil {
			e = cmd.Start()
		}
		if e != nil {
			if sd {
				continue
			}
			return fail("up_failed", launcher, "failed to start kgrun serve", e)
		}
		_ = sec.WriteLine(pw)
		_ = pw.Close()
		exited, localBound, early := make(chan error, 1), false, false
		go func() { exited <- cmd.Wait() }()
		for dl := time.Now().Add(10 * time.Second); time.Now().Before(dl); time.Sleep(tightPollInterval) {
			select {
			case e = <-exited:
				early = true
			default:
			}
			if early {
				break
			}
			if conn, de := net.DialTimeout("tcp", *listen, 200*time.Millisecond); de == nil {
				_ = conn.Close()
				localBound = true
				break
			}
		}
		if localBound {
			if err := writeFileNoFollow(*pidPath, []byte(strconv.Itoa(cmd.Process.Pid)+"\n"), 0o600); err != nil {
				_ = cmd.Process.Kill()
				return fail("up_pidfile_failed", launcher, fmt.Sprintf("cannot write pidfile: %v", err), err)
			}
			resp.UpTimingsMS.LocalProxyMS, resp.LocalBound = time.Since(tProxy).Milliseconds(), true
			prog.phaseDone("local_proxy", tProxy, fmt.Sprintf("listen=%s launcher=%s", *listen, launcher))
			tV1 := time.Now()
			resp.V1ModelsReady = checkV1ModelsReady(*listen, expectedModelID)
			resp.UpTimingsMS.V1ModelsReadyMS = time.Since(tV1).Milliseconds()
			resp.Ready, resp.UpTimingsMS.TotalMS = resp.LocalBound && resp.UpstreamReady && resp.V1ModelsReady, time.Since(started).Milliseconds()
			if *installPi && resp.Ready {
				if _, serr := syncPiOnUp(resolvedConfigsDir, piDir, syncPiModelID(*model, resp.ModelID), ctxSize, *kvType, flog, prog); serr != nil {
					return fail("up_sync_pi_failed", launcher, sec.ScrubError(serr).Error(), serr)
				}
				resp.PiSynced = true
			}
			prog.logf("phase=ready status=done ready=%t duration_ms=%d", resp.Ready, resp.UpTimingsMS.TotalMS)
			timingsJSON, _ := json.Marshal(resp.UpTimingsMS)
			flog.Info("up_ready", "event", "up_ready", "ready", resp.Ready, "listen", *listen, "model", cmp.Or(resp.ModelID, modelVal), "ctx", ctxSize, "kv_type", kvVal, "plan_sha256", resp.PlanSHA256, "bootstrapped", resp.Bootstrapped, "noop", resp.Noop, "launcher", launcher, "v1_models_ready", resp.V1ModelsReady, "pi_synced", resp.PiSynced, "up_timings_ms", string(timingsJSON), "duration_ms", resp.UpTimingsMS.TotalMS)
			if runsDir, rerr := resolveRunsDir(); rerr != nil {
				flog.Warn("runlog_dir_failed", "event", "runlog_dir_failed", "err", sec.ScrubError(rerr))
			} else if _, serr := saveRunArtifacts(runsDir, runID, sec, resp, engineLog); serr != nil {
				flog.Warn("runlog_save_failed", "event", "runlog_save_failed", "err", sec.ScrubError(serr))
			}
			_ = writeJSON(resp)
			if !resp.Ready {
				return 1
			}
			return 0
		}
		_ = cmd.Process.Kill()
		if !sd {
			fe := map[bool]error{true: fmt.Errorf("kgrun serve exited early: %v", e), false: fmt.Errorf("timed out waiting for local bind")}[early]
			return fail("up_failed", launcher, sec.ScrubError(fe).Error(), fe)
		}
	}
	return die(1, "failed to start kgrun serve")
}

func deriveModelAliases(bundle *config.Bundle, rp *plan.RunPlan) (string, map[string]string) {
	if rp == nil {
		return "", nil
	}
	served := cmp.Or(rp.ServedModelID, rp.ModelID)
	if served == "" {
		return "", nil
	}
	aliases := map[string]string{}
	add := func(alias string) {
		if alias != "" && alias != served {
			aliases[alias] = served
		}
	}
	add(rp.ModelID)
	providerID := ""
	if bundle != nil {
		providerID = bundle.Defaults.ProviderID
		if m, ok := bundle.Models[rp.ModelID]; ok {
			add(m.DisplayName)
		}
	}
	if providerID != "" {
		if rp.ModelID != "" {
			add(providerID + "/" + rp.ModelID)
		}
		add(providerID + "/" + served)
	}
	if len(aliases) == 0 {
		return served, nil
	}
	return served, aliases
}

func buildServeArgs(listen, servedModelID string, aliases map[string]string) []string {
	args := []string{"serve", "--read-stdin", "--listen", listen}
	if servedModelID != "" {
		args = append(args, "--served-model", servedModelID)
	}
	if len(aliases) > 0 {
		keys := make([]string, 0, len(aliases))
		for k := range aliases {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			args = append(args, "--model-alias", k+"="+aliases[k])
		}
	}
	return args
}
