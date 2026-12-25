package main

import (
	"bytes"
	"cmp"
	"context"
	"flag"
	"fmt"
	"github.com/fantastic25hippo/kaggle/internal/remoteboot"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"io"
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
func runUp(args []string) int {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	listen, logPath, pidPath := fs.String("listen", "127.0.0.1:18080", ""), fs.String("log", "/tmp/kgrun.log", ""), fs.String("pidfile", "/tmp/kgrun.pid", "")
	fromClip, skipBoot, bootTO := fs.Bool("from-clipboard", false, ""), fs.Bool("skip-bootstrap", false, ""), fs.Duration("bootstrap-timeout", remoteboot.DefaultBootstrapTimeout, "")
	model, kvType, ctxSize, reconf := fs.String("model", "", ""), fs.String("kv-type", "", ""), fs.Int("ctx", 0, ""), fs.Bool("reconfigure", false, "")
	if fs.Parse(args) != nil || fs.NArg() > 0 || secreturl.ValidateLoopbackListen(*listen) != nil || !validUp(*model, *ctxSize, *kvType, *skipBoot, *reconf) {
		return die(2, "invalid flags or arguments")
	}
	sec, err := resolveSecret(*fromClip, false)
	if err != nil {
		return die(1, err)
	}
	started := time.Now()
	lf, e2 := os.OpenFile(*logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	exe, e1 := os.Executable()
	if e2 != nil || e1 != nil {
		return die(1, "cannot open log or executable")
	}
	defer lf.Close()
	flog, modelVal, kvVal, bootstrapped := newLogger(lf), cmp.Or(*model, "default"), cmp.Or(*kvType, "default"), false
	fail := func(ev, launcher, msg string, e error) int {
		flog.Error(ev, "event", ev, "listen", *listen, "model", modelVal, "launcher", launcher, "duration_ms", time.Since(started).Milliseconds(), "err", sec.ScrubError(e))
		return die(1, msg)
	}
	flog.Info("up_start", "event", "up_start", "listen", *listen, "model", modelVal, "ctx", *ctxSize, "kv_type", kvVal, "reconfigure", *reconf || *model != "" || *ctxSize > 0 || *kvType != "", "skip_bootstrap", *skipBoot)
	if !*skipBoot {
		res, be := remoteboot.EnsureHealthy(context.Background(), sec, remoteboot.Options{Timeout: *bootTO, Model: *model, Ctx: *ctxSize, KVType: *kvType, Reconfigure: *reconf})
		bootstrapped = res.Bootstrapped
		if be != nil {
			return fail("up_bootstrap_failed", "", sec.ScrubError(be).Error(), be)
		}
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
	env := slices.DeleteFunc(os.Environ(), func(kv string) bool { return strings.HasPrefix(kv, secreturl.EnvVar+"=") })
	useSD := os.Getenv("KGRUN_NO_SYSTEMD") != "1" && func() bool { _, e := exec.LookPath("systemd-run"); return e == nil }() && (os.Getenv("DBUS_SESSION_BUS_ADDRESS") != "" || (os.Getenv("XDG_RUNTIME_DIR") != "" && func() bool { _, e := os.Stat(filepath.Join(os.Getenv("XDG_RUNTIME_DIR"), "bus")); return e == nil }()))
	cli := &http.Client{Timeout: time.Second}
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
		ready, early := false, false
		for dl := time.Now().Add(10 * time.Second); time.Now().Before(dl); time.Sleep(50 * time.Millisecond) {
			select {
			case e = <-exited:
				early = true
			default:
			}
			if early {
				break
			}
			if r, he := cli.Get("http://" + *listen + "/health"); he == nil && r.Body.Close() == nil && r.StatusCode == 200 {
				ready = true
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
		if !sd {
			fe := map[bool]error{true: fmt.Errorf("kgrun serve exited early: %v", e), false: fmt.Errorf("timed out waiting for local health")}[early]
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
