package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/procguard"
)

type superviseStartOptions struct {
	remoteDir          string
	planPath           string
	inputRoot          string
	procRoot           string
	force              bool
	healthPollInterval time.Duration
}

func runSuperviseStart(args []string, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("supervise start", flag.ContinueOnError)
	fs.SetOutput(stderr)
	defDir := cmp.Or(os.Getenv("KGRUN_REMOTE_DIR"), defaultRemoteDir)
	remoteDir := fs.String("remote-dir", defDir, "remote kgrun working directory")
	planPath := fs.String("plan", "", "path to plan.json (default <remote-dir>/plan.json)")
	inputRoot := fs.String("input-root", defaultInputRoot, "kaggle input mount root")
	procDir := fs.String("proc-root", procguard.DefaultProcRoot, "procfs root")
	force := fs.Bool("force", false, "bypass reuse check and restart engine")
	pollInterval := fs.Duration("health-poll-interval", 200*time.Millisecond, "in-process health poll interval")
	if err := fs.Parse(args); err != nil {
		return 2
	}
	if fs.NArg() != 0 {
		fmt.Fprintln(stderr, "kgrun-vm supervise start: unexpected positional arguments")
		return 2
	}
	pp := *planPath
	if pp == "" {
		pp = filepath.Join(*remoteDir, "plan.json")
	}
	return executeSuperviseStart(superviseStartOptions{
		remoteDir:          *remoteDir,
		planPath:           pp,
		inputRoot:          *inputRoot,
		procRoot:           *procDir,
		force:              *force,
		healthPollInterval: *pollInterval,
	}, stdout, stderr)
}

func healthCheckJSONReuse(url string) bool {
	cl := &http.Client{Timeout: 2 * time.Second}
	if httpClient != nil {
		cl = httpClient
	}
	resp, err := cl.Get(url) //nolint:bodyclose
	if err != nil {
		return false
	}
	defer httpbody.DrainAndClose(resp.Body)
	if resp.StatusCode != http.StatusOK {
		return false
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return false
	}
	trimmed := bytes.TrimSpace(body)
	if len(trimmed) == 0 || (trimmed[0] != '{' && trimmed[0] != '[') {
		return false
	}
	return json.Valid(trimmed)
}

func canReuseExistingBoot(stateDir, procDir, wantPlanSHA, healthURL string) ([]byte, bool) {
	bootPath := filepath.Join(stateDir, "boot.json")
	raw, err := os.ReadFile(bootPath)
	if err != nil {
		return nil, false
	}
	var existing bootState
	if err := json.Unmarshal(raw, &existing); err != nil {
		return nil, false
	}
	if existing.State != "READY" || existing.PlanSHA256 == "" || existing.PlanSHA256 != wantPlanSHA {
		return nil, false
	}
	if existing.PID <= 0 {
		return nil, false
	}
	st, err := procguard.ReadStat(procDir, existing.PID)
	if err != nil || st.State == 'Z' {
		return nil, false
	}
	if existing.PIDStarttime != "" && st.Starttime != existing.PIDStarttime {
		return nil, false
	}
	if !healthCheckJSONReuse(healthURL) {
		return nil, false
	}
	return bytes.TrimSpace(raw), true
}

func buildEngineEnv(baseEnv []string, planEnv map[string]string) []string {
	m := make(map[string]string, len(baseEnv)+len(planEnv)+1)
	for _, kv := range baseEnv {
		if k, v, ok := strings.Cut(kv, "="); ok {
			m[k] = v
		}
	}
	for k, v := range planEnv {
		m[k] = v
	}
	const nvLib = "/usr/local/nvidia/lib64"
	ld := m["LD_LIBRARY_PATH"]
	if !strings.Contains(":"+ld+":", ":"+nvLib+":") {
		if ld == "" {
			m["LD_LIBRARY_PATH"] = nvLib
		} else {
			m["LD_LIBRARY_PATH"] = nvLib + ":" + ld
		}
	}
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	out := make([]string, 0, len(keys))
	for _, k := range keys {
		out = append(out, k+"="+m[k])
	}
	return out
}

func stopStaleDmon(dmonPIDPath, procDir string) {
	raw, err := os.ReadFile(dmonPIDPath)
	if err != nil {
		return
	}
	oldPID, err := strconv.Atoi(strings.TrimSpace(string(raw)))
	if err != nil || oldPID <= 1 {
		return
	}
	st, err := procguard.ReadStat(procDir, oldPID)
	if err != nil || st.State == 'Z' {
		return
	}
	_ = procguard.Terminate(procDir, procguard.Spec{
		PID:            oldPID,
		Starttime:      st.Starttime,
		CmdlineMatch:   "nvidia-smi",
		RequireCmdline: true,
	}, 500*time.Millisecond, nil)
}

func executeSuperviseStart(opts superviseStartOptions, stdout, stderr io.Writer) int {
	stateDir := filepath.Join(opts.remoteDir, "state")
	cacheDir := filepath.Join(opts.remoteDir, "cache")
	for _, d := range []string{stateDir, filepath.Join(cacheDir, "engine"), filepath.Join(cacheDir, "models")} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			fmt.Fprintf(stderr, "kgrun-vm supervise start: mkdir %s: %v\n", d, err)
			return 2
		}
	}
	planRaw, err := os.ReadFile(opts.planPath)
	if err != nil {
		fmt.Fprintf(stderr, "kgrun-vm supervise start: read plan %s: %v\n", opts.planPath, err)
		return 2
	}
	var sp supervisorPlan
	if err := json.Unmarshal(planRaw, &sp); err != nil {
		fmt.Fprintf(stderr, "kgrun-vm supervise start: parse plan: %v\n", err)
		return 2
	}
	meta := sp.Supervisor
	meta.HealthPath = cmp.Or(meta.HealthPath, defaultHealthPath)
	if meta.HealthTimeoutSec <= 0 {
		meta.HealthTimeoutSec = defaultHealthTimeoutSec
	}
	if meta.EnginePort <= 0 {
		meta.EnginePort = defaultEnginePort
	}
	meta.ModelVerifyMode = cmp.Or(meta.ModelVerifyMode, "sha256")
	healthURL := fmt.Sprintf("http://127.0.0.1:%d%s", meta.EnginePort, meta.HealthPath)

	if !opts.force {
		if raw, ok := canReuseExistingBoot(stateDir, opts.procRoot, sp.PlanSHA256, healthURL); ok {
			fmt.Fprintf(stdout, "%s\n%s\n", reusedMarker, string(raw))
			return 0
		}
	}

	// Stop previous engine recorded in boot.json (if any) before starting.
	if prevRaw, rerr := os.ReadFile(filepath.Join(stateDir, "boot.json")); rerr == nil {
		var prev bootState
		if json.Unmarshal(prevRaw, &prev) == nil && prev.PID > 1 && prev.PIDStarttime != "" {
			pg := prev.PGID
			if pg <= 1 {
				pg = prev.PID
			}
			_ = procguard.Terminate(opts.procRoot, procguard.Spec{
				PID:          prev.PID,
				PGID:         pg,
				Starttime:    prev.PIDStarttime,
				ProcessGroup: true,
			}, 500*time.Millisecond, nil)
		}
	}

	startAt := time.Now()
	engineOutPath := filepath.Join(stateDir, "engine.stdout.log")
	engineErrPath := filepath.Join(stateDir, "engine.stderr.log")
	dmonLogPath := filepath.Join(stateDir, "dmon.log")
	dmonPIDPath := filepath.Join(stateDir, "dmon.pid")

	bs := &bootState{
		PlanSHA256:     sp.PlanSHA256,
		HardwareID:     sp.HardwareID,
		EngineID:       sp.EngineID,
		EngineVersion:  sp.EngineVersion,
		ModelID:        sp.ModelID,
		EngineSource:   "unknown",
		ModelSource:    "unknown",
		VerifyMode:     meta.ModelVerifyMode,
		ModelSizeBytes: meta.ModelSizeBytes,
		StderrSink:     "file",
		BootID:         fmt.Sprintf("%s-%d", startAt.UTC().Format("20060102T150405Z"), os.Getpid()),
		VRAMPreMiB:     []int{},
		VRAMPostMiB:    []int{},
	}

	saveState := func(state string) []byte {
		bs.State = state
		bs.TimingsMS.Total = time.Since(startAt).Milliseconds()
		if bs.StderrTail == "" && (state == "READY" || state == "FAILED") {
			bs.StderrTail = collectStderrTail(engineErrPath)
		}
		data, _ := writeBootJSON(stateDir, bs)
		return data
	}

	failBoot := func(msg string) int {
		bs.Error = msg
		bs.StderrTail = collectStderrTail(engineErrPath)
		if bs.PID > 1 && bs.PIDStarttime != "" {
			pg := bs.PGID
			if pg <= 1 {
				pg = bs.PID
			}
			_ = procguard.Terminate(opts.procRoot, procguard.Spec{
				PID:          bs.PID,
				PGID:         pg,
				Starttime:    bs.PIDStarttime,
				ProcessGroup: true,
			}, 500*time.Millisecond, nil)
		}
		if bs.DmonPID > 1 && bs.DmonStarttime != "" {
			_ = procguard.Terminate(opts.procRoot, procguard.Spec{
				PID:       bs.DmonPID,
				Starttime: bs.DmonStarttime,
			}, 500*time.Millisecond, nil)
			_ = os.Remove(dmonPIDPath)
		}
		bs.VRAMPostMiB = queryVRAMMiB()
		data := saveState("FAILED")
		_, _ = stdout.Write(data)
		return 1
	}

	// PROBING
	saveState("PROBING")
	t0 := time.Now()
	bs.VRAMPreMiB = queryVRAMMiB()
	bs.TimingsMS.Probe = time.Since(t0).Milliseconds()

	// STAGING
	saveState("STAGING")
	t0 = time.Now()
	engineBin, engSrc, err := resolveEngine(opts.inputRoot, cacheDir, meta)
	if err != nil {
		return failBoot(err.Error())
	}
	bs.EngineSource = engSrc

	modelPath, modSrc, err := resolveModel(opts.inputRoot, cacheDir, meta)
	if err != nil {
		return failBoot(err.Error())
	}
	bs.ModelSource = modSrc
	if bs.ModelSizeBytes == 0 {
		if fi, sErr := os.Stat(modelPath); sErr == nil {
			bs.ModelSizeBytes = fi.Size()
		}
	}
	bs.TimingsMS.Stage = time.Since(t0).Milliseconds()

	// In-process PREWARM for kaggle_input models (zero fork).
	if bs.ModelSource == "kaggle_input" {
		tp0 := time.Now()
		sum := prewarmFile(modelPath, defaultPrewarmConfig())
		if data, mErr := json.Marshal(sum); mErr == nil {
			pState := os.Getenv("KGRUN_PREWARM_STATE_PATH")
			if pState == "" {
				pState = filepath.Join(stateDir, "prewarm.json")
			}
			writePrewarmState(pState, append(data, '\n'))
		}
		bs.TimingsMS.Prewarm = time.Since(tp0).Milliseconds()
	}

	// Build engine argv with __MODEL_PATH__ and model_input_path substitution.
	engineArgv := make([]string, len(sp.Argv))
	for i, a := range sp.Argv {
		if meta.ModelInputPath != "" && a == meta.ModelInputPath {
			a = modelPath
		} else {
			a = strings.ReplaceAll(a, "__MODEL_PATH__", modelPath)
		}
		engineArgv[i] = a
	}

	// Launch dmon (if nvidia-smi is available).
	stopStaleDmon(dmonPIDPath, opts.procRoot)
	dmonFile, err := os.OpenFile(dmonLogPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err == nil {
		if smiPath, lErr := exec.LookPath("nvidia-smi"); lErr == nil {
			dmonCmd := exec.Command(smiPath, "dmon", "-s", "puctm", "-d", "1")
			dmonCmd.Stdout = dmonFile
			dmonCmd.Stderr = dmonFile
			dmonCmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
			if sErr := dmonCmd.Start(); sErr == nil {
				bs.DmonPID = dmonCmd.Process.Pid
				_ = os.WriteFile(dmonPIDPath, []byte(strconv.Itoa(bs.DmonPID)+"\n"), 0o600)
				go func() { _ = dmonCmd.Wait() }()
			}
		}
		_ = dmonFile.Close()
	}

	// File-backed stderr invariant: NEVER attach engine stdout or stderr to a pipe.
	outFile, err := os.OpenFile(engineOutPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		return failBoot(fmt.Sprintf("open engine.stdout.log: %v", err))
	}
	errFile, err := os.OpenFile(engineErrPath, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, 0o600)
	if err != nil {
		_ = outFile.Close()
		return failBoot(fmt.Sprintf("open engine.stderr.log: %v", err))
	}

	tLaunch := time.Now()
	engCmd := exec.Command(engineBin, engineArgv...)
	engCmd.Env = buildEngineEnv(os.Environ(), sp.Env)
	engCmd.Stdout = outFile
	engCmd.Stderr = errFile
	engCmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	if err := engCmd.Start(); err != nil {
		_ = outFile.Close()
		_ = errFile.Close()
		return failBoot(fmt.Sprintf("start engine: %v", err))
	}
	_ = outFile.Close()
	_ = errFile.Close()

	exited := make(chan error, 1)
	go func() { exited <- engCmd.Wait() }()

	bs.PID = engCmd.Process.Pid
	time.Sleep(50 * time.Millisecond)

	if st, sErr := procguard.ReadStat(opts.procRoot, bs.PID); sErr == nil {
		bs.PGID = st.PGRP
		bs.PIDStarttime = st.Starttime
	} else {
		bs.PGID = bs.PID
	}
	bs.CmdlineMatch = filepath.Base(engineBin)

	if bs.DmonPID > 0 {
		if dst, dErr := procguard.ReadStat(opts.procRoot, bs.DmonPID); dErr == nil && dst.State != 'Z' && dst.Starttime != "" {
			bs.DmonStarttime = dst.Starttime
			bs.DmonCmdlineMatch = "nvidia-smi"
		} else {
			bs.DmonPID = 0
			bs.DmonStarttime = ""
			bs.DmonCmdlineMatch = ""
		}
	}

	saveState("STARTING")

	pollEvery := opts.healthPollInterval
	if pollEvery <= 0 {
		pollEvery = 200 * time.Millisecond
	}
	deadline := time.Now().Add(time.Duration(meta.HealthTimeoutSec) * time.Second)
	for time.Now().Before(deadline) {
		select {
		case <-exited:
			return failBoot("engine exited before health became ready")
		default:
		}
		if st, sErr := procguard.ReadStat(opts.procRoot, bs.PID); sErr != nil || st.State == 'Z' {
			return failBoot("engine exited before health became ready")
		}
		if healthCheckOnce(healthURL, bs.PID) {
			bs.TimingsMS.LaunchToReady = time.Since(tLaunch).Milliseconds()
			bs.VRAMPostMiB = queryVRAMMiB()
			data := saveState("READY")
			_, _ = stdout.Write(data)
			return 0
		}
		time.Sleep(pollEvery)
	}
	return failBoot("timed out waiting for engine health")
}
