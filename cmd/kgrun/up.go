package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/config"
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
	if fi, err := os.Lstat(path); err == nil {
		if fi.Mode()&os.ModeSymlink != 0 {
			return nil, fmt.Errorf("refusing symlink: %s", path)
		}
		if !fi.Mode().IsRegular() {
			return nil, fmt.Errorf("not a regular file: %s", path)
		}
	} else if !os.IsNotExist(err) {
		return nil, err
	}
	f, err := os.OpenFile(path, flags|syscall.O_NOFOLLOW, perm)
	if err != nil {
		return nil, err
	}
	return f, nil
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

func resolveSecret(fromClip, saveMode bool) (*secreturl.SecretURL, error) {
	urlPath, tool, sec, err := secreturl.RuntimeURLPath(), "", (*secreturl.SecretURL)(nil), error(nil)
	if saveMode && urlPath == "" {
		return nil, fmt.Errorf("KGRUN_URL_FILE or XDG_RUNTIME_DIR not set")
	}
	if !fromClip {
		fi, fe := os.Stdin.Stat()
		if sec, err = secreturl.Load(nil, map[bool]io.Reader{true: os.Stdin}[fe == nil && fi.Mode()&os.ModeCharDevice == 0]); err != nil && err.Error() != "missing "+secreturl.EnvVar {
			return nil, err
		}
		err = nil
	}
	if sec == nil && (fromClip || saveMode) {
		raw, t, ok, ce := clipIO("")
		if ok && ce == nil {
			sec, err = secreturl.Parse(raw)
			tool = map[bool]string{true: t}[err == nil]
		}
		if saveMode && (!ok || ce != nil || err != nil) {
			return nil, cmp.Or(err, fmt.Errorf(map[bool]string{true: "no clipboard CLI found", false: "clipboard read failed"}[!ok]))
		}
	}
	if sec == nil {
		return map[bool]func() (*secreturl.SecretURL, error){true: func() (*secreturl.SecretURL, error) { return secreturl.LoadFile(urlPath) }, false: func() (*secreturl.SecretURL, error) { return nil, fmt.Errorf("missing " + secreturl.EnvVar) }}[urlPath != ""]()
	}
	if urlPath != "" {
		if err = secreturl.SaveFile(urlPath, sec); err != nil {
			return nil, err
		}
	}
	if tool != "" {
		_, _, _, _ = clipIO(tool)
	}
	return sec, nil
}

func runSaveURL(args []string) int {
	if len(args) != 0 {
		return die(2, "usage: kgrun save-url")
	}
	if _, err := resolveSecret(false, true); err != nil {
		return die(1, err)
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
	UpTimingsMS   upTimingsMS           `json:"up_timings_ms"`
	Boot          *collect.BootArtifact `json:"boot,omitempty"`
	GPU           *collect.GPUArtifact  `json:"gpu,omitempty"`
}

func populateModelLoadStats(ba *collect.BootArtifact, bundle *config.Bundle, modelID string) {
	if ba == nil || ba.ModelSizeBytes != 0 || bundle == nil {
		return
	}
	m, ok := bundle.Models[modelID]
	if !ok {
		return
	}
	var total int64
	for _, f := range m.Artifact.Files {
		total += f.SizeBytes
	}
	if total > 0 {
		ba.ModelSizeBytes = total
		ba.EffectiveLoadGiBS = collect.ComputeEffectiveLoadGiBS(ba.ModelSizeBytes, int64(ba.TimingsMS["launch_to_ready"]))
	}
}

func runUp(args []string) int {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	listen := fs.String("listen", "127.0.0.1:18080", "loopback listen address")
	logPath := fs.String("log", defaultRuntimeFile("kgrun.log", "/tmp/kgrun.log"), "local proxy log path")
	pidPath := fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile path")
	fromClip := fs.Bool("from-clipboard", false, "read Kaggle URL from clipboard")
	skipBoot := fs.Bool("skip-bootstrap", false, "skip remote probe/bootstrap")
	bootTO := fs.Duration("bootstrap-timeout", 3*time.Minute, "remote bootstrap timeout")
	model := fs.String("model", "", "model cartridge id")
	engine := fs.String("engine", "", "engine config id")
	hardware := fs.String("hardware", "", "hardware config id")
	suite := fs.String("suite", "", "suite config id")
	configsDir := fs.String("configs-dir", "configs", "path to configs directory")
	kvType := fs.String("kv-type", "", "KV cache dtype override")
	ctxSize := fs.Int("ctx", 0, "context size override")
	force := fs.Bool("force", false, "force restart even if plan_sha256 matches")
	reconf := fs.Bool("reconfigure", false, "legacy alias for --force")
	_ = fs.Bool("json", true, "output JSON")
	if fs.Parse(args) != nil || fs.NArg() > 0 || secreturl.ValidateLoopbackListen(*listen) != nil || !validUp(*model, *ctxSize, *kvType, *skipBoot, *reconf || *force) {
		return die(2, "invalid flags or arguments")
	}
	sec, err := resolveSecret(*fromClip, false)
	if err != nil {
		return die(1, err)
	}
	started := time.Now()
	runID := time.Now().UTC().Format("20060102T150405.000000Z")
	var engineLog string
	var expectedModelID string

	if err := os.MkdirAll(filepath.Dir(*logPath), 0o700); err != nil {
		return die(1, "cannot create log dir")
	}
	if err := os.MkdirAll(filepath.Dir(*pidPath), 0o700); err != nil {
		return die(1, "cannot create pidfile dir")
	}
	lf, e2 := openNoFollow(*logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o600)
	if e2 != nil {
		return die(1, fmt.Sprintf("cannot open log file: %v", e2))
	}
	defer lf.Close()
	// Verify pidfile path is not a symlink before launching or locking.
	if fi, err := os.Lstat(*pidPath); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
		return die(1, fmt.Sprintf("refusing non-regular or symlink pidfile: %s", *pidPath))
	}
	exe, e1 := os.Executable()
	if e1 != nil {
		return die(1, "cannot locate executable")
	}
	flog := newLogger(lf)
	modelVal := cmp.Or(*model, "default")
	fail := func(ev, launcher, msg string, e error) int {
		flog.Error(ev, "event", ev, "listen", *listen, "model", modelVal, "launcher", launcher, "duration_ms", time.Since(started).Milliseconds(), "err", sec.ScrubError(e))
		return die(1, msg)
	}

	kvVal := cmp.Or(*kvType, "f16")
	resp := upResponse{Listen: *listen}
	flog.Info("up_start", "event", "up_start", "listen", *listen, "model", modelVal, "ctx", *ctxSize, "kv_type", kvVal, "reconfigure", *force || *reconf, "force", *force || *reconf, "skip_bootstrap", *skipBoot)

	if !*skipBoot {
		ctx, cancel := context.WithTimeout(context.Background(), *bootTO)
		defer cancel()
		hc := sec.HTTPClient(nil, 30*time.Second)
		jc := jws.New(sec, hc)
		tPhase := time.Now()
		kid, err := jc.EnsureKernel(ctx)
		resp.UpTimingsMS.EnsureKernelMS = time.Since(tPhase).Milliseconds()
		if err != nil {
			return fail("up_bootstrap_failed", "", sec.ScrubError(err).Error(), err)
		}
		tPhase = time.Now()
		bundle, err := config.Load(*configsDir, config.LoadOptions{})
		resp.UpTimingsMS.ConfigLoadMS = time.Since(tPhase).Milliseconds()
		if err != nil {
			return fail("up_config_failed", "", sec.ScrubError(err).Error(), err)
		}
		tPhase = time.Now()
		gpuArt, gpuErr := collect.CollectGPU(ctx, jc, kid, collect.GPUCollectOptions{
			RunID:   runID,
			Timeout: 30 * time.Second,
		})
		resp.UpTimingsMS.CollectGPUMS = time.Since(tPhase).Milliseconds()
		if gpuErr == nil {
			resp.GPU = gpuArt
			resp.LiveP2P = gpuArt.LiveP2P()
		}
		req := plan.Request{
			HardwareID:  *hardware,
			EngineID:    *engine,
			ModelID:     *model,
			SuiteID:     *suite,
			LiveP2P:     resp.LiveP2P,
			CtxOverride: *ctxSize,
		}
		if *kvType != "" {
			req.ParamOverrides = map[string]any{"kv_type": *kvType}
		}
		tPhase = time.Now()
		rp, err := plan.Compile(bundle, req)
		resp.UpTimingsMS.PlanCompileMS = time.Since(tPhase).Milliseconds()
		if err != nil {
			return fail("up_plan_failed", "", sec.ScrubError(err).Error(), err)
		}
		expectedModelID = cmp.Or(rp.ServedModelID, rp.ModelID)
		resp.PlanSHA256 = rp.PlanSHA256
		resp.HardwareID = rp.HardwareID
		resp.EngineID = rp.EngineID
		resp.ModelID = rp.ModelID
		if resp.GPU != nil {
			resp.GPU.PlanSHA256 = rp.PlanSHA256
		}

		checkUpstreamHealth := func() bool {
			hreq, he := sec.NewRequest(ctx, http.MethodGet, "/proxy/8080/health", "", nil)
			if he != nil {
				return false
			}
			hresp, he := hc.Do(hreq)
			if he != nil {
				return false
			}
			_ = hresp.Body.Close()
			return hresp.StatusCode == http.StatusOK
		}

		var curBoot remoteBootFile
		var curRaw string
		tPhase = time.Now()
		if bRes, be := jc.ExecShell(ctx, kid, "cat /tmp/kgrun/state/boot.json 2>/dev/null || true", 15*time.Second); be == nil {
			curRaw = strings.TrimSpace(bRes.Stdout)
			if curRaw != "" {
				_ = json.Unmarshal([]byte(curRaw), &curBoot)
			}
		}
		reuseExisting := !*force && !*reconf && curBoot.State == "READY" && curBoot.PlanSHA256 == rp.PlanSHA256 && checkUpstreamHealth()
		resp.UpTimingsMS.CheckExistingMS = time.Since(tPhase).Milliseconds()
		if reuseExisting {
			resp.Noop = true
			resp.Bootstrapped = false
			resp.UpstreamReady = true
			if rawLog, le := supervisor.FetchEngineStderrSnippet(ctx, jc, kid, supervisor.DefaultRemoteDir, supervisor.MaxEngineStderrBytes); le == nil {
				engineLog = sec.Scrub(rawLog)
			} else {
				flog.Warn("engine_stderr_fetch_failed", "event", "engine_stderr_fetch_failed", "err", sec.ScrubError(le))
			}
			if ba, be := collect.AssembleBoot(rp, []byte(curRaw), engineLog, runID); be == nil {
				populateModelLoadStats(ba, bundle, rp.ModelID)
				resp.Boot = ba
			}
		} else {
			if curBoot.PID > 0 || curBoot.DmonPID > 0 {
				tPhase = time.Now()
				_, _ = jc.ExecShell(ctx, kid, stopRemoteScript(curBoot), 15*time.Second)
				resp.UpTimingsMS.StopExistingMS = time.Since(tPhase).Milliseconds()
			}
			bs, be := supervisor.StageAndStart(ctx, jc, kid, rp, bundle, supervisor.StageConfig{})
			if be != nil {
				return fail("up_bootstrap_failed", "", sec.ScrubError(be).Error(), be)
			}
			resp.UpTimingsMS.StageFilesMS = bs.StageFilesMS
			resp.UpTimingsMS.SupervisorStartMS = bs.SupervisorStartMS
			if rawLog, le := supervisor.FetchEngineStderrSnippet(ctx, jc, kid, supervisor.DefaultRemoteDir, supervisor.MaxEngineStderrBytes); le == nil {
				engineLog = sec.Scrub(rawLog)
			} else {
				flog.Warn("engine_stderr_fetch_failed", "event", "engine_stderr_fetch_failed", "err", sec.ScrubError(le))
			}
			bsBytes, _ := json.Marshal(bs)
			if ba, ae := collect.AssembleBoot(rp, bsBytes, engineLog, runID); ae == nil {
				populateModelLoadStats(ba, bundle, rp.ModelID)
				resp.Boot = ba
			}
			resp.Bootstrapped = true
			resp.UpstreamReady = checkUpstreamHealth() || (bs != nil && bs.State == "READY")
		}
	} else {
		resp.UpstreamReady = true
	}

	tProxy := time.Now()
	// Acquire exclusive flock while replacing the local proxy pidfile.
	lockPath := *pidPath + ".lock"
	lockFile, le := openNoFollow(lockPath, os.O_CREATE|os.O_RDWR, 0o600)
	if le != nil {
		return fail("up_lock_failed", "", fmt.Sprintf("cannot open lockfile: %v", le), le)
	}
	defer lockFile.Close()
	if err := syscall.Flock(int(lockFile.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		return fail("up_lock_busy", "", "another kgrun up holds the lock", err)
	}
	defer func() { _ = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN) }()

	// If existing local proxy is already alive and bound, reuse it when possible, otherwise restart.
	_, _ = stopLocalProxy(*pidPath)

	env := slices.DeleteFunc(os.Environ(), func(kv string) bool { return strings.HasPrefix(kv, secreturl.EnvVar+"=") })
	useSD := os.Getenv("KGRUN_NO_SYSTEMD") != "1" && func() bool { _, e := exec.LookPath("systemd-run"); return e == nil }() && (os.Getenv("DBUS_SESSION_BUS_ADDRESS") != "" || (os.Getenv("XDG_RUNTIME_DIR") != "" && func() bool { _, e := os.Stat(filepath.Join(os.Getenv("XDG_RUNTIME_DIR"), "bus")); return e == nil }()))
	for _, sd := range map[bool][]bool{true: {true, false}, false: {false}}[useSD] {
		launcher := map[bool]string{true: "systemd", false: "setsid"}[sd]
		cmd := map[bool]*exec.Cmd{true: exec.Command("systemd-run", "--user", "--scope", "--unit=kgrun-serve-"+strconv.Itoa(os.Getpid()), "--collect", "--", exe, "serve", "--listen", *listen), false: exec.Command(exe, "serve", "--listen", *listen)}[sd]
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
		exited := make(chan error, 1)
		go func() { exited <- cmd.Wait() }()
		localBound, early := false, false
		for dl := time.Now().Add(10 * time.Second); time.Now().Before(dl); time.Sleep(tightPollInterval) {
			select {
			case e = <-exited:
				early = true
			default:
			}
			if early {
				break
			}
			// Local proxy bind readiness check (distinct from upstream /proxy/8080/health).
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
			resp.UpTimingsMS.LocalProxyMS = time.Since(tProxy).Milliseconds()
			resp.LocalBound = true
			tV1 := time.Now()
			resp.V1ModelsReady = checkV1ModelsReady(*listen, expectedModelID)
			resp.UpTimingsMS.V1ModelsReadyMS = time.Since(tV1).Milliseconds()
			resp.Ready = resp.LocalBound && resp.UpstreamReady
			resp.UpTimingsMS.TotalMS = time.Since(started).Milliseconds()
			timingsJSON, _ := json.Marshal(resp.UpTimingsMS)
			flog.Info("up_ready", "event", "up_ready", "listen", *listen, "model", cmp.Or(resp.ModelID, modelVal), "ctx", *ctxSize, "kv_type", kvVal, "plan_sha256", resp.PlanSHA256, "bootstrapped", resp.Bootstrapped, "noop", resp.Noop, "launcher", launcher, "v1_models_ready", resp.V1ModelsReady, "up_timings_ms", string(timingsJSON), "duration_ms", resp.UpTimingsMS.TotalMS)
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

func validUp(model string, ctxSize int, kvType string, skipBoot, reconf bool) bool {
	return (model == "" || strings.IndexFunc(model, func(r rune) bool {
		return !strings.ContainsRune("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-", r)
	}) < 0) && !(ctxSize < 0 || ctxSize > 0 && ctxSize < 512) && !(kvType != "" && kvType != "f16") && !(skipBoot && (reconf || model != "" || ctxSize > 0 || kvType != ""))
}
