package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

var (
	clipIOTimeout       = 2 * time.Second
	clipIOWaitDelay     = 200 * time.Millisecond
	saveURLStdinTimeout = 200 * time.Millisecond
)

func clipCommand(ctx context.Context, name string, args ...string) *exec.Cmd {
	cc := exec.CommandContext(ctx, name, args...)
	cc.WaitDelay = clipIOWaitDelay
	cc.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cc.Cancel = func() error {
		if cc.Process == nil {
			return nil
		}
		return syscall.Kill(-cc.Process.Pid, syscall.SIGKILL)
	}
	return cc
}

func clipIO(ctx context.Context, clearTool string) (string, string, bool, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	cctx, cancel := context.WithTimeout(ctx, clipIOTimeout)
	defer cancel()
	var zero secreturl.SecretURL

	if clearTool != "" {
		cl := map[string][]string{
			"xclip":    {"xclip", "-i", "-selection", "clipboard"},
			"xsel":     {"xsel", "-bc"},
			"wl-paste": {"wl-copy", "--clear"},
		}[clearTool]
		if len(cl) == 0 {
			return "", "", false, nil
		}
		cc := clipCommand(cctx, cl[0], cl[1:]...)
		cc.Stdin = bytes.NewReader(nil)
		err := cc.Run()
		if err != nil {
			if cctx.Err() != nil {
				return "", "", true, zero.ScrubError(fmt.Errorf("clipboard %s: %w", cl[0], cctx.Err()))
			}
			return "", "", true, zero.ScrubError(err)
		}
		return "", "", true, nil
	}
	for _, c := range map[bool][][]string{
		false: {{"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}, {"wl-paste", "--no-newline"}},
		true:  {{"wl-paste", "--no-newline"}, {"xclip", "-o", "-selection", "clipboard"}, {"xsel", "-ob"}},
	}[os.Getenv("WAYLAND_DISPLAY") != ""] {
		if _, e := exec.LookPath(c[0]); e == nil {
			cc := clipCommand(cctx, c[0], c[1:]...)
			out, oe := cc.Output()
			if oe != nil {
				if cctx.Err() != nil {
					return "", c[0], true, zero.ScrubError(fmt.Errorf("clipboard %s: %w", c[0], cctx.Err()))
				}
				return "", c[0], true, zero.ScrubError(oe)
			}
			return string(out), c[0], true, nil
		}
	}
	return "", "", false, nil
}

func runSaveURL(args []string) int {
	fs := buildSaveURLFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun save-url", "Save Kaggle proxy URL from stdin or clipboard to runtime file")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() != 0 {
		return die(2, "usage: kgrun save-url")
	}
	urlPath := secreturl.RuntimeURLPath()
	if urlPath == "" {
		return die(1, "KGRUN_URL_FILE or XDG_RUNTIME_DIR not set")
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	fi, fe := os.Stdin.Stat()
	sec, err := secreturl.Resolve(secreturl.ResolveOptions{
		Context:      ctx,
		ReadStdin:    fe == nil && fi.Mode()&os.ModeCharDevice == 0,
		Stdin:        os.Stdin,
		StdinTimeout: saveURLStdinTimeout,
		SkipFile:     true,
	})
	var clipTool string
	if errors.Is(err, secreturl.ErrMissingEnvVar) {
		raw, t, ok, ce := clipIO(ctx, "")
		if !ok {
			return die(1, "no clipboard CLI found")
		}
		if ce != nil {
			if errors.Is(ce, context.DeadlineExceeded) {
				return die(1, "clipboard read timed out")
			}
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
		_, _, _, _ = clipIO(ctx, clipTool)
	}
	fmt.Println(`{"saved":true}`)
	return 0
}
