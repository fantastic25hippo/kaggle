package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"sync"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/build"
	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const buildUsage = "usage: kgrun build [--engine id] [--compile-only] [--require-cache] [--remote-timeout 30m] [--patch-path path] [--allow-unpatched] [--configs-dir configs] [--json]"

// jwsDetachedRunner adapts the Jupyter WS client to build.DetachedRunner at
// integration time; build.Run only depends on the small interface.
type jwsDetachedRunner struct {
	client   *jws.Client
	progress *progressReporter
	mu       sync.Mutex
	kernelID string
}

func newJWSDetachedRunner(sec *secreturl.SecretURL, stderr io.Writer) *jwsDetachedRunner {
	// Per-poll ExecShell calls carry their own <=30s timeouts; the transport
	// timeout only bounds each individual HTTP/WS request.
	return &jwsDetachedRunner{
		client:   jws.New(sec, sec.HTTPClient(nil, 90*time.Second)),
		progress: newProgressReporter(stderr, sec, "kgrun build"),
	}
}

func (r *jwsDetachedRunner) RunDetached(ctx context.Context, script string, timeout time.Duration) (string, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	kid := r.kernelID
	if kid == "" {
		t0 := r.progress.phaseStart("ensure_kernel")
		var err error
		kid, err = r.client.EnsureKernel(ctx)
		if err != nil {
			r.progress.phaseFail("ensure_kernel", t0, err)
			return "", err
		}
		r.progress.phaseDone("ensure_kernel", t0, "")
		r.kernelID = kid
	}
	// Detached path: jws.RunDetached runs the script under setsid behind
	// the mandatory remote timeout and drains its combined log by offset,
	// instead of blocking one ExecShell call for the whole compile.
	if timeout <= 0 {
		timeout = build.DefaultRemoteTimeout
	}
	tRun := r.progress.phaseStart("detached_build")
	res, err := r.client.RunDetached(ctx, kid, script, jws.DetachedOptions{
		RemoteTimeout:     timeout,
		HeartbeatInterval: r.progress.heartbeatInterval,
		OnChunk:           r.progress.writeChunk,
		OnHeartbeat: func(elapsed time.Duration, bytes int64) {
			r.progress.logf("status=running elapsed=%s bytes=%d", elapsed.Truncate(time.Millisecond), bytes)
		},
	})
	if err != nil {
		r.progress.phaseFail("detached_build", tRun, err)
	} else if res != nil {
		r.progress.phaseDone("detached_build", tRun, fmt.Sprintf("exit_code=%d bytes=%d", res.ExitCode, res.Bytes))
	}
	if res == nil {
		return "", err
	}
	out := res.Output
	if err == nil && res.ExitCode != 0 {
		return out, fmt.Errorf("remote build script exited %d", res.ExitCode)
	}
	return out, err
}

type buildJSONOut struct {
	build.Result
	OK    bool   `json:"ok"`
	Error string `json:"error,omitempty"`
}

type buildFlags struct {
	engineID, configsDir, patchPath                   *string
	compileOnly, requireCache, allowUnpatched, asJSON *bool
	remoteTimeout                                     *time.Duration
}

func buildBuildFlagSet() (*flag.FlagSet, buildFlags) {
	fs := flag.NewFlagSet("build", flag.ContinueOnError)
	return fs, buildFlags{
		engineID:       fs.String("engine", "", "engine config id (default: configs default_engine)"),
		configsDir:     fs.String("configs-dir", "", "path to configs directory (default $KGRUN_CONFIGS_DIR or discovered configs)"),
		compileOnly:    fs.Bool("compile-only", false, "compile (or restore) only; no deploy step"),
		requireCache:   fs.Bool("require-cache", false, "fail closed unless the build-cache archive is present and its SHA-256 verifies"),
		remoteTimeout:  fs.Duration("remote-timeout", build.DefaultRemoteTimeout, "timeout for the remote build script"),
		patchPath:      fs.String("patch-path", "", "remote VM path to the TP MoE cache patch (required for cold compile unless --allow-unpatched)"),
		allowUnpatched: fs.Bool("allow-unpatched", false, "permit a cold compile without the TP MoE cache patch"),
		asJSON:         fs.Bool("json", false, "emit JSON result"),
	}
}

func runBuild(args []string) int {
	return runBuildWithIO(args, nil, cliStdout, os.Stderr)
}

func runBuildWith(args []string, runner build.DetachedRunner, stdout io.Writer) int {
	return runBuildWithIO(args, runner, stdout, os.Stderr)
}

func runBuildWithIO(args []string, runner build.DetachedRunner, stdout, stderr io.Writer) int {
	fs, f := buildBuildFlagSet()
	helped, err := parseKgrunFlagsTo(stdout, fs, args, "kgrun build [flags]", "Build or restore remote engine binaries")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, buildUsage)
	}
	engineID, configsDir, compileOnly, requireCache := f.engineID, f.configsDir, f.compileOnly, f.requireCache
	remoteTimeout, patchPath, allowUnpatched, jsonOut := f.remoteTimeout, f.patchPath, f.allowUnpatched, f.asJSON
	bundle, err := config.Load(config.ResolveConfigsDir(*configsDir), config.LoadOptions{})
	if err != nil {
		return die(1, err)
	}
	id := *engineID
	if id == "" {
		id = bundle.Defaults.DefaultEngine
	}
	eng, ok := bundle.Engines[id]
	if !ok {
		return die(2, fmt.Sprintf("kgrun build: unknown engine %q", id))
	}
	var cacheBinSHA string
	if eng.BuildCache != nil {
		cacheBinSHA = eng.BuildCache.BinarySHA256
	}
	opts := build.Options{
		EngineID:       id,
		BuildCache:     eng.BuildCache,
		BinarySHA256:   cacheBinSHA,
		Commit:         eng.Commit,
		RequireCache:   *requireCache,
		CompileOnly:    *compileOnly,
		AllowUnpatched: *allowUnpatched,
		PatchPath:      *patchPath,
		RemoteTimeout:  *remoteTimeout,
	}
	var sec *secreturl.SecretURL
	if runner == nil {
		sec, err = secreturl.Resolve(secreturl.ResolveOptions{})
		if err != nil {
			return die(1, err)
		}
		runner = newJWSDetachedRunner(sec, stderr)
	}
	prog := newProgressReporter(stderr, sec, "kgrun build")
	prog.logf("phase=build status=start engine=%s require_cache=%t", id, *requireCache)
	// Signal context (matching runExec) so Ctrl-C triggers RunDetached's
	// verified pid_starttime PGID kill instead of orphaning the remote job.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	res, runErr := build.Run(ctx, runner, opts)
	if *jsonOut {
		out := buildJSONOut{Result: res, OK: runErr == nil}
		if runErr != nil {
			out.Error = runErr.Error()
		}
		enc := json.NewEncoder(stdout)
		enc.SetEscapeHTML(false)
		_ = enc.Encode(out)
		if runErr != nil {
			return die(1, runErr)
		}
		return 0
	}
	if runErr != nil {
		return die(1, runErr)
	}
	switch res.Action {
	case "cache-hit":
		fmt.Fprintf(stdout, "kgrun build: cache-hit engine=%s cache=%s sha256=%s verified=%t binary=%s\n",
			res.EngineID, res.CachePath, res.CacheSHA256, res.Verified, res.BinaryPath)
	case "cache-patch-build":
		fmt.Fprintf(stdout, "kgrun build: cache-patch-build engine=%s cache=%s sha256=%s verified=%t patch=%s binary=%s\n",
			res.EngineID, res.CachePath, res.CacheSHA256, res.Verified, res.PatchPath, res.BinaryPath)
	default:
		fmt.Fprintf(stdout, "kgrun build: %s engine=%s binary=%s\n", res.Action, res.EngineID, res.BinaryPath)
	}
	return 0
}
