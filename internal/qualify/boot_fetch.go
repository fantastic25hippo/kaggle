package qualify

import (
	"context"
	"crypto/rand"
	"encoding/hex"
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

func bootLogNonce() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func bootLogScript(nonce string) string {
	pfx := "__KGRUN_BOOTLOG_" + nonce + "_"
	return fmt.Sprintf(`printf '%[1]sBOOT_BEGIN\n'
cat /tmp/kgrun/state/boot.json 2>/dev/null || true
printf '\n%[1]sBOOT_END\n%[1]sLOG_BEGIN\n'
tail -c 65536 /tmp/kgrun/state/engine.stdout.log 2>/dev/null || true
printf '\n%[1]sLOG_END\n'
`, pfx)
}

func extractBootLogSection(raw, beginMarker, endMarker string) string {
	start := strings.Index(raw, beginMarker)
	if start < 0 {
		return ""
	}
	rest := raw[start+len(beginMarker):]
	if nl := strings.IndexByte(rest, '\n'); nl >= 0 {
		rest = rest[nl+1:]
	}
	if end := strings.Index(rest, endMarker); end >= 0 {
		return rest[:end]
	}
	return rest
}

// fetchRemoteBootAndLog batches remote boot.json and engine.stdout.log tail
// into 1 nonce-delimited JWS call, retrying once on transient failure or empty boot.json.
func fetchRemoteBootAndLog(ctx context.Context, jwsClient *jws.Client, kernelID string) (string, string, error) {
	return fetchRemoteBootAndLogWith(ctx, jwsQualifyExec(jwsClient, "boot.json"), kernelID)
}

func fetchRemoteBootAndLogWith(ctx context.Context, exec qualifyShellExec, kernelID string) (string, string, error) {
	if exec == nil {
		return "", "", fmt.Errorf("nil boot shell exec")
	}
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		nonce := bootLogNonce()
		pfx := "__KGRUN_BOOTLOG_" + nonce + "_"
		out, err := exec(ctx, kernelID, bootLogScript(nonce), 15*time.Second)
		if err == nil {
			bootRaw := strings.TrimSpace(extractBootLogSection(out, pfx+"BOOT_BEGIN", pfx+"BOOT_END"))
			logTail := extractBootLogSection(out, pfx+"LOG_BEGIN", pfx+"LOG_END")
			if bootRaw != "" {
				return bootRaw, logTail, nil
			}
			lastErr = fmt.Errorf("empty remote boot.json")
			continue
		}
		lastErr = err
	}
	return "", "", lastErr
}
