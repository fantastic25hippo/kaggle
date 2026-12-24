package main

import (
	"bytes"
	"cmp"
	"context"
	"flag"
	"fmt"
	"github.com/fantastic25hippo/kaggle/internal/remoteboot"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func runUp(args []string) int {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	listen, logPath, pidPath := fs.String("listen", "127.0.0.1:18080", ""), fs.String("log", "/tmp/kgrun.log", ""), fs.String("pidfile", "/tmp/kgrun.pid", "")
	fromClip, skipBoot, bootTO := fs.Bool("from-clipboard", false, ""), fs.Bool("skip-bootstrap", false, ""), fs.Duration("bootstrap-timeout", remoteboot.DefaultBootstrapTimeout, "")
	model, kvType := fs.String("model", "", ""), fs.String("kv-type", "", "")
	ctxSize, reconf := fs.Int("ctx", 0, ""), fs.Bool("reconfigure", false, "")
	if fs.Parse(args) != nil || fs.NArg() > 0 || secreturl.ValidateLoopbackListen(*listen) != nil || !validUp(*model, *ctxSize, *kvType, *skipBoot, *reconf) {
		return die(2, "invalid flags or arguments")
	}
	sec, err := (*secreturl.SecretURL)(nil), fmt.Errorf("no clipboard CLI found")
	if *fromClip {
		for _, c := range map[bool][][]string{false: {{"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}, {"wl-paste", "--no-newline"}}, true: {{"wl-paste", "--no-newline"}, {"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}}}[os.Getenv("WAYLAND_DISPLAY") != ""] {
			if _, le := exec.LookPath(c[0]); le != nil {
				continue
			}
			out, oe := exec.Command(c[0], c[1:]...).Output()
			if oe != nil {
				return die(1, "clipboard read failed")
			}
			if sec, err = secreturl.Parse(string(out)); err == nil {
				cl := map[string][]string{"xclip": {"xclip", "-i", "-selection", "clipboard"}, "xsel": {"xsel", "-bc"}, "wl-paste": {"wl-copy", "--clear"}}[c[0]]
				cc := exec.Command(cl[0], cl[1:]...)
				cc.Stdin = bytes.NewReader(nil)
				_ = cc.Run()
			}
			break
		}
	} else {
		sec, err = secreturl.Load(os.Args, os.Stdin)
	}
	if err != nil {
		return die(1, err)
	}
	started := time.Now()
	lf, e2 := os.OpenFile(*logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	if e2 != nil {
		return die(1, "cannot open log or executable")
	}
	defer lf.Close()
	flog := newLogger(lf)
	modelVal, kvVal := cmp.Or(*model, "default"), cmp.Or(*kvType, "default")
	flog.Info("up_start", "event", "up_start", "listen", *listen, "model", modelVal, "ctx", *ctxSize, "kv_type", kvVal, "reconfigure", *reconf || *model != "" || *ctxSize > 0 || *kvType != "", "skip_bootstrap", *skipBoot)
	bootstrapped := false
	if !*skipBoot {
		res, be := remoteboot.EnsureHealthy(context.Background(), sec, remoteboot.Options{Timeout: *bootTO, Model: *model, Ctx: *ctxSize, KVType: *kvType, Reconfigure: *reconf})
		bootstrapped, err = res.Bootstrapped, be
		if be != nil {
			flog.Error("up_bootstrap_failed", "event", "up_bootstrap_failed", "listen", *listen, "model", modelVal, "duration_ms", time.Since(started).Milliseconds(), "err", sec.ScrubError(be))
		}
	}
	if err != nil {
		return die(1, err)
	}
	isKg := func(pid int) bool {
		cl, _ := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
		cm, _ := os.ReadFile(fmt.Sprintf("/proc/%d/comm", pid))
		return (len(cl) > 0 && filepath.Base(string(bytes.SplitN(cl, []byte{0}, 2)[0])) == "kgrun") || strings.TrimSpace(string(cm)) == "kgrun"
	}
	b, _ := os.ReadFile(*pidPath)
	if pid, pe := strconv.Atoi(strings.TrimSpace(string(b))); pe == nil && pid > 0 && pid != os.Getpid() && isKg(pid) {
		p, _ := os.FindProcess(pid)
		_ = p.Signal(syscall.SIGTERM)
		for dl := time.Now().Add(2 * time.Second); time.Now().Before(dl) && p.Signal(syscall.Signal(0)) == nil; time.Sleep(50 * time.Millisecond) {
		}
		if p.Signal(syscall.Signal(0)) == nil && isKg(pid) {
			_ = p.Signal(syscall.SIGKILL)
		}
	}
	exe, e1 := os.Executable()
	if e1 != nil {
		return die(1, "cannot open log or executable")
	}
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool { return strings.HasPrefix(kv, secreturl.EnvVar+"=") })
	useSD := os.Getenv("KGRUN_NO_SYSTEMD") != "1"
	if _, e := exec.LookPath("systemd-run"); e != nil {
		useSD = false
	}
	if d := os.Getenv("XDG_RUNTIME_DIR"); useSD && os.Getenv("DBUS_SESSION_BUS_ADDRESS") == "" {
		_, e := os.Stat(filepath.Join(d, "bus"))
		useSD = d != "" && e == nil
	}
	start := func(sd bool) (*exec.Cmd, chan error, error) {
		var cmd *exec.Cmd
		if sd {
			cmd = exec.Command("systemd-run", "--user", "--scope", "--unit=kgrun-serve-"+strconv.Itoa(os.Getpid()), "--collect", "--", exe, "serve", "--listen", *listen)
		} else {
			cmd = exec.Command(exe, "serve", "--listen", *listen)
			cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
		}
		cmd.Stdout, cmd.Stderr, cmd.Env = lf, lf, env
		pw, err := cmd.StdinPipe()
		if err != nil {
			return nil, nil, err
		}
		if err := cmd.Start(); err != nil {
			return nil, nil, err
		}
		_ = sec.WriteLine(pw)
		_ = pw.Close()
		exited := make(chan error, 1)
		go func() { exited <- cmd.Wait() }()
		return cmd, exited, nil
	}
	cli := &http.Client{Timeout: time.Second}
	health := func() bool {
		r, e := cli.Get("http://" + *listen + "/health")
		return e == nil && r.Body.Close() == nil && r.StatusCode == 200
	}
	modes := []bool{useSD}
	if useSD {
		modes = append(modes, false)
	}
	for _, sd := range modes {
		launcher := map[bool]string{true: "systemd", false: "setsid"}[sd]
		cmd, exited, err := start(sd)
		if err != nil {
			if sd {
				continue
			}
			flog.Error("up_failed", "event", "up_failed", "listen", *listen, "launcher", launcher, "duration_ms", time.Since(started).Milliseconds(), "err", sec.ScrubError(err))
			return die(1, "failed to start kgrun serve")
		}
		ready, early := false, false
		for dl := time.Now().Add(10 * time.Second); time.Now().Before(dl); time.Sleep(50 * time.Millisecond) {
			select {
			case err = <-exited:
				early = true
			default:
			}
			if early || health() {
				ready = !early
				break
			}
		}
		if ready {
			_ = os.WriteFile(*pidPath, []byte(strconv.Itoa(cmd.Process.Pid)+"\n"), 0600)
			flog.Info("up_ready", "event", "up_ready", "listen", *listen, "model", modelVal, "ctx", *ctxSize, "kv_type", kvVal, "bootstrapped", bootstrapped, "launcher", launcher, "duration_ms", time.Since(started).Milliseconds())
			fmt.Printf("{\"ready\":true,\"listen\":%q,\"bootstrapped\":%t}\n", *listen, bootstrapped)
			return 0
		}
		_ = cmd.Process.Kill()
		if sd {
			continue
		}
		if early {
			fe := fmt.Errorf("kgrun serve exited early: %v", err)
			flog.Error("up_failed", "event", "up_failed", "listen", *listen, "launcher", launcher, "duration_ms", time.Since(started).Milliseconds(), "err", sec.ScrubError(fe))
			return die(1, sec.ScrubError(fe))
		}
		te := fmt.Errorf("timed out waiting for local health")
		flog.Error("up_failed", "event", "up_failed", "listen", *listen, "launcher", launcher, "duration_ms", time.Since(started).Milliseconds(), "err", sec.ScrubError(te))
		return die(1, "timed out waiting for local health")
	}
	return die(1, "failed to start kgrun serve")
}

func validUp(model string, ctxSize int, kvType string, skipBoot, reconf bool) bool {
	okModel := model == "" || strings.IndexFunc(model, func(r rune) bool {
		return !strings.ContainsRune("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-", r)
	}) < 0
	return okModel && !(ctxSize < 0 || ctxSize > 0 && ctxSize < 512) && !(kvType != "" && kvType != "f16") && !(skipBoot && (reconf || model != "" || ctxSize > 0 || kvType != ""))
}
