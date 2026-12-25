package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"syscall"
	"time"
)

var stderrLog = newLogger(os.Stderr)

func newLogger(w io.Writer) *slog.Logger {
	return slog.New(slog.NewTextHandler(w, &slog.HandlerOptions{ReplaceAttr: func(g []string, a slog.Attr) slog.Attr {
		if t, ok := a.Value.Any().(time.Time); ok && len(g) == 0 && a.Key == slog.TimeKey {
			return slog.String(slog.TimeKey, t.UTC().Format(time.RFC3339))
		}
		return a
	}}))
}
func main() { os.Exit(run(os.Args)) }
func die(code int, v any) int {
	stderrLog.Error(fmt.Sprintf("kgrun: %v", v))
	return code
}
func run(args []string) int {
	if err := secreturl.RejectArgs(args); err != nil {
		return die(2, err)
	}
	if len(args) >= 2 && (args[1] == "up" || args[1] == "save-url") {
		return map[string]func([]string) int{"up": runUp, "save-url": runSaveURL}[args[1]](args[2:])
	}
	if len(args) < 2 || (args[1] != "serve" && args[1] != "probe") {
		return die(2, "usage: kgrun <serve|probe|up|save-url> [flags]")
	}
	fs := flag.NewFlagSet(args[1], flag.ContinueOnError)
	listen, kaInt, cInt := fs.String("listen", "127.0.0.1:18080", "loopback listen address"), fs.Duration("keepalive-interval", keepalive.DefaultInterval, "keep-alive interval"), fs.Duration("keepalive-comment-interval", proxy.DefaultKeepAliveCommentInterval, "SSE comment interval")
	if args[1] == "probe" && len(args) != 2 || args[1] == "serve" && (fs.Parse(args[2:]) != nil || fs.NArg() > 0 || secreturl.ValidateLoopbackListen(*listen) != nil) {
		return die(2, "invalid flags or arguments")
	}
	secret, err := secreturl.Load(args, os.Stdin)
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	if args[1] == "probe" {
		rep := probe.Run(ctx, secret, nil)
		return map[bool]int{true: 0, false: 1}[json.NewEncoder(os.Stdout).Encode(rep) == nil && rep.OK]
	}
	ln, err := net.Listen("tcp", *listen)
	if err != nil {
		stderrLog.Error("bind failed", "event", "bind_failed", "listen", *listen, "err", secret.ScrubError(err))
		return die(1, "bind failed")
	}
	keeper := keepalive.New(secret, nil, *kaInt, nil)
	h, err := proxy.New(proxy.Config{Secret: secret, KeepAliveCommentInterval: *cInt, OnActivity: keeper.Touch, Logger: stderrLog})
	if err != nil {
		_ = ln.Close()
		return die(1, secret.ScrubError(err))
	}
	srv, kaDone := &http.Server{Handler: h}, make(chan struct{})
	go func() { defer close(kaDone); keeper.Run(ctx) }()
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(sctx)
	}()
	stderrLog.Info("kgrun listening on "+ln.Addr().String(), "event", "serve_listen", "listen", ln.Addr().String())
	err = srv.Serve(ln)
	stop()
	<-kaDone
	if err != nil && err != http.ErrServerClosed {
		return die(1, secret.ScrubError(err))
	}
	return 0
}
