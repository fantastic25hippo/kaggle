package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"os"
	"os/signal"
	"sort"
	"strings"
	"sync"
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

const sessionExpiredRecoveryHint = "kgrun save-url || kgrun up --from-clipboard"

func newKeepAliveStateUpdater(pidPath string, initialMode keepalive.Mode, secret *secreturl.SecretURL) func(keepalive.ProbeResult) {
	var mu sync.Mutex
	st := keepaliveState{Mode: string(initialMode)}
	writeKeepaliveState(pidPath, st)
	return func(res keepalive.ProbeResult) {
		if errors.Is(res.Err, context.Canceled) {
			return
		}
		mu.Lock()
		defer mu.Unlock()
		if res.Mode != "" {
			st.Mode = string(res.Mode)
		}
		switch {
		case res.Err == nil:
			ts := res.Timestamp
			if ts.IsZero() {
				ts = time.Now().UTC()
			}
			st.LastSuccess = ts.UTC().Format(time.RFC3339)
			st.LastResult = "ok"
			st.SessionExpired = false
			st.Recovery = ""
		case errors.Is(res.Err, keepalive.ErrSessionExpired):
			st.LastResult = "expired"
			st.SessionExpired = true
			st.Recovery = sessionExpiredRecoveryHint
		default:
			scrubbed := res.Err
			if secret != nil {
				scrubbed = secret.ScrubError(res.Err)
			}
			st.LastResult = "error: " + scrubbed.Error()
			st.SessionExpired = false
			st.Recovery = ""
		}
		writeKeepaliveState(pidPath, st)
	}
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
				"recovery", sessionExpiredRecoveryHint,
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
	} else if len(args) >= 2 && (args[1] == "verify" || args[1] == "qualify") {
		if err := rejectVerifyArgs(args); err != nil {
			return die(2, err)
		}
	} else if err := secreturl.RejectArgs(args); err != nil {
		return die(2, err)
	}
	if len(args) < 2 {
		return die(2, topLevelUsageLine())
	}
	if isHelpArg(args[1]) {
		printTopLevelUsage(cliStdout)
		return 0
	}
	cmd, ok := lookupKgrunCommand(args[1])
	if !ok {
		return die(2, topLevelUsageLine())
	}
	return cmd.run(args, args[2:])
}

func runServe(fullArgs, args []string) int {
	fs, f := buildServeFlagSet()
	helped, err := parseKgrunFlags(fs, args, "kgrun serve [flags]", "Run local loopback proxy to Kaggle Jupyter backend")
	if helped {
		return 0
	}
	kaMode, kaModeErr := keepalive.ParseMode(*f.kaMode)
	if err != nil || fs.NArg() > 0 || *f.idleTimeout < 0 || kaModeErr != nil || secreturl.ValidateLoopbackListen(*f.listen) != nil {
		return die(2, "invalid flags or arguments")
	}
	secret, err := secreturl.Resolve(secreturl.ResolveOptions{
		Args:      fullArgs,
		ReadStdin: *f.readStdin,
		Stdin:     os.Stdin,
	})
	if err != nil {
		return die(1, err)
	}
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	ln, err := net.Listen("tcp", *f.listen)
	if err != nil {
		stderrLog.Error("bind failed", "event", "bind_failed", "listen", *f.listen, "err", secret.ScrubError(err))
		return die(1, "bind failed")
	}
	keeper := keepalive.New(
		secret,
		nil,
		*f.kaInt,
		newKeepAliveCallback(secret, stderrLog),
		keepalive.WithMode(kaMode),
		keepalive.WithOnProbe(newKeepAliveStateUpdater(*f.pidfile, kaMode, secret)),
	)
	var idleWatcher *keepalive.IdleWatcher
	idleWatcher = keepalive.NewIdleWatcher(
		*f.idleTimeout,
		func(context.Context) {
			triggerIdleStop(secret, *f.pidfile, *f.idleTimeout, idleWatcher.LastActivity(), stderrLog, stop)
		},
		keepalive.WithIdleOnTouch(func(t time.Time) {
			writeIdleState(*f.pidfile, *f.idleTimeout, t)
		}),
	)
	writeIdleState(*f.pidfile, *f.idleTimeout, idleWatcher.LastActivity())
	h, err := proxy.New(proxy.Config{
		Secret:                   secret,
		KeepAliveCommentInterval: *f.cInt,
		OnActivity:               keeper.Touch,
		OnInferenceStart:         idleWatcher.BeginInference,
		OnInferenceEnd:           idleWatcher.EndInference,
		Logger:                   stderrLog,
		ServedModelID:            strings.TrimSpace(*f.servedModel),
		ModelAliasMap:            *f.aliases,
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
	stderrLog.Info("kgrun listening on "+ln.Addr().String(), "event", "serve_listen", "listen", ln.Addr().String(), "idle_timeout", f.idleTimeout.String(), "keepalive_mode", string(kaMode))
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
