package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/keepalive"
	"github.com/fantastic25hippo/kaggle/internal/proxy"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

type modelAliasFlag map[string]string

func (m *modelAliasFlag) String() string {
	if m == nil || len(*m) == 0 {
		return ""
	}
	keys := make([]string, 0, len(*m))
	for k := range *m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	parts := make([]string, 0, len(keys))
	for _, k := range keys {
		parts = append(parts, k+"="+(*m)[k])
	}
	return strings.Join(parts, ",")
}

func (m *modelAliasFlag) Set(val string) error {
	alias, target, ok := strings.Cut(val, "=")
	alias, target = strings.TrimSpace(alias), strings.TrimSpace(target)
	if !ok || alias == "" || target == "" {
		return fmt.Errorf("model alias must be alias=target")
	}
	if *m == nil {
		*m = map[string]string{}
	}
	(*m)[alias] = target
	return nil
}

func newKeepAliveCallback(secret *secreturl.SecretURL, logger *slog.Logger) func(int, error) {
	return func(status int, err error) {
		if err == nil || errors.Is(err, context.Canceled) {
			return
		}
		scrubbed := err
		if secret != nil {
			scrubbed = secret.ScrubError(err)
		}
		if errors.Is(err, keepalive.ErrSessionExpired) {
			logger.Warn(
				"keepalive session expired; refresh with 'kgrun save-url' or 'kgrun up --from-clipboard'",
				"event", "keepalive_session_expired",
				"status", status,
				"err", scrubbed,
				"recovery", "kgrun save-url || kgrun up --from-clipboard",
			)
			return
		}
		logger.Warn(
			"keepalive ping failed; run 'kgrun status' or refresh with 'kgrun up --from-clipboard'",
			"event", "keepalive_error",
			"status", status,
			"err", scrubbed,
			"recovery", "kgrun status || kgrun up --from-clipboard",
		)
	}
}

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
	if len(args) >= 2 && args[1] == "exec" {
		if err := secreturl.RejectExecArgs(args); err != nil {
			return die(2, err)
		}
		return runExec(args, args[2:])
	}
	if len(args) >= 2 && (args[1] == "verify" || args[1] == "qualify") {
		if err := rejectVerifyArgs(args); err != nil {
			return die(2, err)
		}
		return runVerify(args, args[2:])
	}
	if err := secreturl.RejectArgs(args); err != nil {
		return die(2, err)
	}
	if len(args) < 2 {
		return die(2, "usage: kgrun <serve|probe|up|save-url|exec|logs|stop|status|models|build|forensics|qualify|verify> [flags]")
	}
	switch args[1] {
	case "up":
		return runUp(args[2:])
	case "save-url":
		return runSaveURL(args[2:])
	case "probe":
		return runProbe(args, args[2:])
	case "logs":
		return runLogs(args, args[2:])
	case "stop":
		return runStop(args, args[2:])
	case "status":
		return runStatus(args, args[2:])
	case "models":
		return runModels(args[2:])
	case "build":
		return runBuild(args[2:])
	case "forensics":
		return runForensics(args[2:])
	case "serve":
	default:
		return die(2, "usage: kgrun <serve|probe|up|save-url|exec|logs|stop|status|models|build|forensics|qualify|verify> [flags]")
	}
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	listen, kaInt, cInt := fs.String("listen", "127.0.0.1:18080", "loopback listen address"), fs.Duration("keepalive-interval", keepalive.DefaultInterval, "keep-alive interval"), fs.Duration("keepalive-comment-interval", proxy.DefaultKeepAliveCommentInterval, "SSE comment interval")
	idleTimeout := fs.Duration("idle-timeout", 0, "stop remote engine and exit after this duration of inference inactivity (0 disables)")
	pidPath := fs.String("pidfile", defaultRuntimeFile("kgrun.pid", "/tmp/kgrun.pid"), "local proxy pidfile path")
	readStdin := fs.Bool("read-stdin", false, "read Kaggle URL from stdin")
	servedModel := fs.String("served-model", "", "active served model ID for request rewriting")
	var aliases modelAliasFlag
	fs.Var(&aliases, "model-alias", "repeatable model alias mapping (alias=target)")
	if fs.Parse(args[2:]) != nil || fs.NArg() > 0 || *idleTimeout < 0 || secreturl.ValidateLoopbackListen(*listen) != nil {
		return die(2, "invalid flags or arguments")
	}
	secret, err := secreturl.Resolve(secreturl.ResolveOptions{
		Args:      args,
		ReadStdin: *readStdin,
		Stdin:     os.Stdin,
	})
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	ln, err := net.Listen("tcp", *listen)
	if err != nil {
		stderrLog.Error("bind failed", "event", "bind_failed", "listen", *listen, "err", secret.ScrubError(err))
		return die(1, "bind failed")
	}
	keeper := keepalive.New(secret, nil, *kaInt, newKeepAliveCallback(secret, stderrLog))
	var idleWatcher *keepalive.IdleWatcher
	idleWatcher = keepalive.NewIdleWatcher(
		*idleTimeout,
		func(context.Context) {
			triggerIdleStop(secret, *pidPath, *idleTimeout, idleWatcher.LastActivity(), stderrLog, stop)
		},
		keepalive.WithIdleOnTouch(func(t time.Time) {
			writeIdleState(*pidPath, *idleTimeout, t)
		}),
	)
	writeIdleState(*pidPath, *idleTimeout, idleWatcher.LastActivity())
	h, err := proxy.New(proxy.Config{
		Secret:                   secret,
		KeepAliveCommentInterval: *cInt,
		OnActivity:               keeper.Touch,
		OnInferenceStart:         idleWatcher.BeginInference,
		OnInferenceEnd:           idleWatcher.EndInference,
		Logger:                   stderrLog,
		ServedModelID:            strings.TrimSpace(*servedModel),
		ModelAliasMap:            aliases,
		BearerToken:              os.Getenv("KGRUN_BEARER_TOKEN"),
	})
	if err != nil {
		_ = ln.Close()
		return die(1, secret.ScrubError(err))
	}
	srv, kaDone, idleDone := &http.Server{Handler: h}, make(chan struct{}), make(chan struct{})
	go func() { defer close(kaDone); keeper.Run(ctx) }()
	go func() { defer close(idleDone); idleWatcher.Run(ctx) }()
	go func() {
		<-ctx.Done()
		sctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()
		_ = srv.Shutdown(sctx)
	}()
	stderrLog.Info("kgrun listening on "+ln.Addr().String(), "event", "serve_listen", "listen", ln.Addr().String(), "idle_timeout", idleTimeout.String())
	err = srv.Serve(ln)
	stop()
	<-kaDone
	<-idleDone
	if err != nil && err != http.ErrServerClosed {
		return die(1, secret.ScrubError(err))
	}
	return 0
}

func writeJSON(v any) error {
	return writeJSONTo(os.Stdout, v)
}

func writeJSONTo(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	return enc.Encode(v)
}
