package main

import (
	"context"
	"io"
	"os"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

// runExecDetached backs `kgrun exec --detach`: the remote command runs
// detached under setsid + mandatory --remote-timeout, output is drained by
// byte offset, and local cancellation PGID-kills only after pid_starttime
// verification (see internal/jws.RunDetached). JSON goes to stdout; all
// diagnostics go to scrubbed slog on stderr.
func runExecDetached(ctx context.Context, jc *jws.Client, secret *secreturl.SecretURL, kernelID, script string, remoteTimeout time.Duration, asJSON bool) int {
	return runExecDetachedWithIO(ctx, jc, secret, kernelID, script, remoteTimeout, asJSON, os.Stdout, os.Stderr, nil)
}

func runExecDetachedWithIO(ctx context.Context, jc *jws.Client, secret *secreturl.SecretURL, kernelID, script string, remoteTimeout time.Duration, asJSON bool, stdout, stderr io.Writer, execFn jws.ShellExecFunc) int {
	prog := newProgressReporter(stderr, secret, "kgrun exec")
	res, err := jc.RunDetached(ctx, kernelID, script, jws.DetachedOptions{
		RemoteTimeout:     remoteTimeout,
		HeartbeatInterval: prog.heartbeatInterval,
		OnChunk:           prog.writeChunk,
		OnHeartbeat: func(elapsed time.Duration, bytes int64) {
			prog.logf("status=running elapsed=%s bytes=%d", elapsed.Truncate(time.Millisecond), bytes)
		},
		Exec: execFn,
	})
	if err != nil {
		if res != nil {
			stderrLog.Error("kgrun exec detach failed",
				"err", secret.ScrubError(err),
				"job_id", secret.Scrub(res.JobID),
				"remote_dir", secret.Scrub(res.RemoteDir),
			)
		} else {
			stderrLog.Error("kgrun exec detach failed", "err", secret.ScrubError(err))
		}
	}
	if res != nil {
		if asJSON {
			if werr := writeJSONTo(stdout, res); werr != nil {
				stderrLog.Error("kgrun exec detach json", "err", secret.ScrubError(werr))
				return 1
			}
		} else if res.Output != "" {
			_, _ = io.WriteString(stdout, res.Output)
		}
	}
	if err != nil {
		return 1
	}
	if res != nil && res.TimedOut {
		return 124
	}
	if res == nil {
		return 1
	}
	return res.ExitCode
}
