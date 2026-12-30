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
	res, err := jc.RunDetached(ctx, kernelID, script, jws.DetachedOptions{RemoteTimeout: remoteTimeout})
	if err != nil {
		stderrLog.Error("kgrun exec detach failed", "err", secret.ScrubError(err))
	}
	if res != nil {
		if asJSON {
			if werr := writeJSON(res); werr != nil {
				stderrLog.Error("kgrun exec detach json", "err", secret.ScrubError(werr))
				return 1
			}
		} else if res.Output != "" {
			_, _ = io.WriteString(os.Stdout, res.Output)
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
