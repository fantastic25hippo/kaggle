package qualify

import (
	"context"
	"fmt"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

const remoteBootJSONCommand = "cat /tmp/kgrun/state/boot.json 2>/dev/null || true"

type qualifyShellExec func(ctx context.Context, kernelID, script string, timeout time.Duration) (string, error)

func jwsQualifyExec(c *jws.Client, label string) qualifyShellExec {
	return func(ctx context.Context, kernelID, script string, timeout time.Duration) (string, error) {
		if c == nil {
			return "", fmt.Errorf("nil jws client")
		}
		res, err := c.ExecShell(ctx, kernelID, script, timeout)
		if err != nil {
			return "", err
		}
		if res == nil {
			return "", fmt.Errorf("nil jws exec result")
		}
		if res.ExitCode != 0 {
			return res.Stdout, fmt.Errorf("%s shell command exited %d", label, res.ExitCode)
		}
		return res.Stdout, nil
	}
}

// fetchRemoteBootJSON reads the remote supervisor boot.json, retrying once on
// transient JWS failure or empty output so live verify never silently keeps a placeholder state.
func fetchRemoteBootJSON(ctx context.Context, jwsClient *jws.Client, kernelID string) (string, error) {
	return fetchRemoteBootJSONWith(ctx, jwsQualifyExec(jwsClient, "boot.json"), kernelID)
}

func fetchRemoteBootJSONWith(ctx context.Context, exec qualifyShellExec, kernelID string) (string, error) {
	if exec == nil {
		return "", fmt.Errorf("nil boot shell exec")
	}
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		out, err := exec(ctx, kernelID, remoteBootJSONCommand, 15*time.Second)
		if err == nil {
			if raw := strings.TrimSpace(out); raw != "" {
				return raw, nil
			}
			lastErr = fmt.Errorf("empty remote boot.json")
			continue
		}
		lastErr = err
	}
	return "", lastErr
}
