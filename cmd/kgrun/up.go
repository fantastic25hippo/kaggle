package main

import (
	"bytes"
	"context"
	"flag"
	"fmt"
	"github.com/fantastic25hippo/kaggle/internal/remoteboot"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

func runUp(args []string) int {
	fs := flag.NewFlagSet("up", flag.ContinueOnError)
	listen, logPath, pidPath := fs.String("listen", "127.0.0.1:18080", ""), fs.String("log", "/tmp/kgrun.log", ""), fs.String("pidfile", "/tmp/kgrun.pid", "")
	fromClip, skipBoot, bootTO := fs.Bool("from-clipboard", false, ""), fs.Bool("skip-bootstrap", false, ""), fs.Duration("bootstrap-timeout", remoteboot.DefaultBootstrapTimeout, "")
	if fs.Parse(args) != nil || fs.NArg() > 0 || secreturl.ValidateLoopbackListen(*listen) != nil {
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
	bootstrapped := false
	if err == nil && !*skipBoot {
		res, be := remoteboot.EnsureHealthy(context.Background(), sec, remoteboot.Options{Timeout: *bootTO})
		bootstrapped, err = res.Bootstrapped, be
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
	lf, e2 := os.OpenFile(*logPath, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0600)
	if e1 != nil || e2 != nil {
		return die(1, "cannot open log or executable")
	}
	defer lf.Close()
	cmd := exec.Command(exe, "serve", "--listen", *listen)
	cmd.Stdout, cmd.Stderr, cmd.SysProcAttr = lf, lf, &syscall.SysProcAttr{Setsid: true}
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, secreturl.EnvVar+"=") {
			cmd.Env = append(cmd.Env, kv)
		}
	}
	pw, err := cmd.StdinPipe()
	if err != nil || cmd.Start() != nil {
		return die(1, "failed to start kgrun serve")
	}
	_, _ = sec.WriteLine(pw), pw.Close()
	_ = os.WriteFile(*pidPath, []byte(strconv.Itoa(cmd.Process.Pid)+"\n"), 0600)
	exited, cli := make(chan error, 1), &http.Client{Timeout: time.Second}
	go func() { exited <- cmd.Wait() }()
	for dl := time.Now().Add(10 * time.Second); time.Now().Before(dl); time.Sleep(50 * time.Millisecond) {
		select {
		case err = <-exited:
			return die(1, sec.ScrubError(fmt.Errorf("kgrun serve exited early: %v", err)))
		default:
		}
		if r, e := cli.Get("http://" + *listen + "/health"); e == nil && r.Body.Close() == nil && r.StatusCode == 200 {
			fmt.Printf("{\"ready\":true,\"listen\":%q,\"bootstrapped\":%t}\n", *listen, bootstrapped)
			return 0
		}
	}
	_ = cmd.Process.Kill()
	return die(1, "timed out waiting for local health")
}
