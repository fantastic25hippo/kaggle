package main

import (
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func deriveModelAliases(bundle *config.Bundle, rp *plan.RunPlan) (string, map[string]string) {
	if rp == nil {
		return "", nil
	}
	served := rp.ServedModelID
	if served == "" {
		served = rp.ModelID
	}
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

type localProxyLaunchOpts struct {
	exe             string
	listen          string
	pidPath         string
	expectedModelID string
	modelAliases    map[string]string
	effIdleTimeout  time.Duration
	sec             *secreturl.SecretURL
	logFile         *os.File
	prog            *progressReporter
}

type localProxyResult struct {
	launcher string
	pid      int
	ms       int64
	errEvent string
	errMsg   string
	err      error
}

func startLocalProxy(opts localProxyLaunchOpts) localProxyResult {
	tProxy := opts.prog.phaseStart("local_proxy")
	_, _ = stopLocalProxy(opts.pidPath)
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool { return strings.HasPrefix(kv, secreturl.EnvVar+"=") })
	useSD := os.Getenv("KGRUN_NO_SYSTEMD") != "1" &&
		func() bool { _, e := exec.LookPath("systemd-run"); return e == nil }() &&
		(os.Getenv("DBUS_SESSION_BUS_ADDRESS") != "" || (os.Getenv("XDG_RUNTIME_DIR") != "" && func() bool { _, e := os.Stat(filepath.Join(os.Getenv("XDG_RUNTIME_DIR"), "bus")); return e == nil }()))
	serveArgs := appendIdleServeArgs(buildServeArgs(opts.listen, opts.expectedModelID, opts.modelAliases), opts.effIdleTimeout, opts.pidPath)
	for _, sd := range map[bool][]bool{true: {true, false}, false: {false}}[useSD] {
		launcher := map[bool]string{true: "systemd", false: "setsid"}[sd]
		sdArgs := append([]string{"--user", "--scope", "--unit=kgrun-serve-" + strconv.Itoa(os.Getpid()), "--collect", "--", opts.exe}, serveArgs...)
		cmd := map[bool]*exec.Cmd{true: exec.Command("systemd-run", sdArgs...), false: exec.Command(opts.exe, serveArgs...)}[sd]
		if !sd {
			cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		}
		cmd.Stdout, cmd.Stderr, cmd.Env = opts.logFile, opts.logFile, env
		pw, e := cmd.StdinPipe()
		if e == nil {
			e = cmd.Start()
		}
		if e != nil {
			if sd {
				continue
			}
			return localProxyResult{launcher: launcher, errEvent: "up_failed", errMsg: "failed to start kgrun serve", err: e}
		}
		_ = opts.sec.WriteLine(pw)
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
			if conn, de := net.DialTimeout("tcp", opts.listen, 200*time.Millisecond); de == nil {
				_ = conn.Close()
				localBound = true
				break
			}
		}
		if localBound {
			if err := writeFileNoFollow(opts.pidPath, []byte(strconv.Itoa(cmd.Process.Pid)+"\n"), 0o600); err != nil {
				_ = cmd.Process.Kill()
				return localProxyResult{launcher: launcher, errEvent: "up_pidfile_failed", errMsg: fmt.Sprintf("cannot write pidfile: %v", err), err: err}
			}
			ms := time.Since(tProxy).Milliseconds()
			opts.prog.phaseDone("local_proxy", tProxy, fmt.Sprintf("listen=%s launcher=%s", opts.listen, launcher))
			return localProxyResult{launcher: launcher, pid: cmd.Process.Pid, ms: ms}
		}
		_ = cmd.Process.Kill()
		if !sd {
			fe := map[bool]error{true: fmt.Errorf("kgrun serve exited early: %v", e), false: fmt.Errorf("timed out waiting for local bind")}[early]
			return localProxyResult{launcher: launcher, errEvent: "up_failed", errMsg: opts.sec.ScrubError(fe).Error(), err: fe}
		}
	}
	return localProxyResult{errEvent: "up_failed", errMsg: "failed to start kgrun serve", err: fmt.Errorf("failed to start kgrun serve")}
}
