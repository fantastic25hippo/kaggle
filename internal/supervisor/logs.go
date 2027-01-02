package supervisor

import (
	"cmp"
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"io"
	"path"
	"strconv"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

const (
	DefaultLogTailLines       = 200
	DefaultMaxLogBytes        = 256 << 10
	defaultLogPollInterval    = time.Second
	defaultLogPollTimeout     = 15 * time.Second
	defaultLogMaxPollRetries  = 5
	defaultLogRetryBackoff    = 500 * time.Millisecond
	defaultLogRetryMaxBackoff = 8 * time.Second
)

type transientPollError struct{ err error }

func (e *transientPollError) Error() string { return e.err.Error() }
func (e *transientPollError) Unwrap() error { return e.err }

func logRetryBackoffDelay(base, maxDelay time.Duration, attempt int) time.Duration {
	if attempt < 1 {
		attempt = 1
	}
	capDelay := max(maxDelay, base)
	shift := min(attempt-1, 10)
	d := base << shift
	if d <= 0 || d > capDelay {
		return capDelay
	}
	return d
}

// LogOptions configures FetchEngineLogs over Kaggle Jupyter WebSocket.
type LogOptions struct {
	RemoteDir      string
	Stream         string // "stderr", "stdout", or "both"
	TailLines      int
	TailSet        bool
	MaxBytes       int
	Follow         bool
	PollInterval   time.Duration
	PollTimeout    time.Duration
	MaxPollRetries int
	RetryBackoff   time.Duration
	Exec           jws.ShellExecFunc
	Scrub          func(string) string
}

type remoteLogTarget struct {
	label      string
	remotePath string
	offset     int64
	pending    string
}

// FetchEngineLogs reads and optionally follows remote engine logs over JWS
// using bounded byte-offset polling, refusing remote symlinks and scrubbing
// every output line before writing to out.
func FetchEngineLogs(ctx context.Context, client *jws.Client, kernelID string, opts LogOptions, out io.Writer) error {
	execFn := opts.Exec
	if execFn == nil {
		if client == nil {
			return errors.New("nil jws client")
		}
		execFn = client.ExecShell
	}
	if strings.TrimSpace(kernelID) == "" {
		return errors.New("empty kernel id")
	}
	if out == nil {
		return errors.New("nil output writer")
	}
	stream := cmp.Or(strings.ToLower(strings.TrimSpace(opts.Stream)), "stderr")
	if stream != "stderr" && stream != "stdout" && stream != "both" {
		return fmt.Errorf("invalid --stream %q (expected stderr, stdout, or both)", opts.Stream)
	}
	tailLines := opts.TailLines
	if !opts.TailSet && tailLines == 0 {
		tailLines = DefaultLogTailLines
	}
	if tailLines < 0 {
		return errors.New("tail lines must be >= 0")
	}
	maxBytes := opts.MaxBytes
	if maxBytes <= 0 {
		maxBytes = DefaultMaxLogBytes
	}
	pollInterval := opts.PollInterval
	if pollInterval <= 0 {
		pollInterval = defaultLogPollInterval
	}
	pollTimeout := opts.PollTimeout
	if pollTimeout <= 0 {
		pollTimeout = defaultLogPollTimeout
	}
	maxPollRetries := opts.MaxPollRetries
	if maxPollRetries <= 0 {
		maxPollRetries = defaultLogMaxPollRetries
	}
	retryBackoff := opts.RetryBackoff
	if retryBackoff <= 0 {
		retryBackoff = defaultLogRetryBackoff
	}
	scrub := opts.Scrub
	if scrub == nil {
		scrub = func(s string) string { return s }
	}
	baseDir := cmp.Or(strings.TrimSpace(opts.RemoteDir), DefaultRemoteDir)
	if err := jws.ValidateRemoteDir(baseDir); err != nil {
		return err
	}
	targets := buildRemoteLogTargets(baseDir, stream)
	prefix := len(targets) > 1

	foundAny := false
	var firstMissingErr error
	for _, tgt := range targets {
		sz, data, missing, err := fetchRemoteTail(ctx, execFn, kernelID, tgt.remotePath, maxBytes, pollTimeout)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		if missing {
			if firstMissingErr == nil {
				firstMissingErr = fmt.Errorf("remote engine log not found: %s", tgt.remotePath)
			}
			continue
		}
		foundAny = true
		tgt.offset = sz
		if tailLines > 0 && len(data) > 0 {
			if err := WriteTailLines(out, data, tailLines, targetPrefix(prefix, tgt.label), scrub); err != nil {
				return err
			}
		}
	}
	if !foundAny {
		return cmp.Or(firstMissingErr, errors.New("remote engine log not found"))
	}
	if !opts.Follow {
		return nil
	}

	wait := pollInterval
	consecutiveErrs := 0
	for {
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil
		case <-timer.C:
		}
		wait = pollInterval
		for _, tgt := range targets {
			err := pollRemoteTarget(ctx, execFn, kernelID, tgt, maxBytes, pollTimeout, targetPrefix(prefix, tgt.label), scrub, out)
			if err == nil {
				consecutiveErrs = 0
				continue
			}
			if ctx.Err() != nil {
				return nil
			}
			var tErr *transientPollError
			if !errors.As(err, &tErr) {
				return err
			}
			consecutiveErrs++
			if consecutiveErrs > maxPollRetries {
				return tErr.err
			}
			wait = logRetryBackoffDelay(retryBackoff, defaultLogRetryMaxBackoff, consecutiveErrs)
			break
		}
	}
}

func buildRemoteLogTargets(baseDir, stream string) []*remoteLogTarget {
	stderrPath := path.Join(baseDir, "state", "engine.stderr.log")
	stdoutPath := path.Join(baseDir, "state", "engine.stdout.log")
	switch stream {
	case "stdout":
		return []*remoteLogTarget{{label: "stdout", remotePath: stdoutPath}}
	case "both":
		return []*remoteLogTarget{
			{label: "stderr", remotePath: stderrPath},
			{label: "stdout", remotePath: stdoutPath},
		}
	default:
		return []*remoteLogTarget{{label: "stderr", remotePath: stderrPath}}
	}
}

func targetPrefix(enabled bool, label string) string {
	if !enabled {
		return ""
	}
	return "[" + label + "] "
}

func fetchRemoteTail(ctx context.Context, execFn jws.ShellExecFunc, kernelID, remotePath string, maxBytes int, timeout time.Duration) (int64, []byte, bool, error) {
	script := fmt.Sprintf(
		"f=%s; if [ -L \"$f\" ]; then echo 'KGRUN_ERR:symlink'; exit 0; fi; "+
			"if [ ! -e \"$f\" ]; then echo 'KGRUN_ERR:missing'; exit 0; fi; "+
			"if [ ! -f \"$f\" ]; then echo 'KGRUN_ERR:nonregular'; exit 0; fi; "+
			"sz=$(wc -c < \"$f\" | tr -d ' '); printf 'KGRUN_SIZE:%%s\\n' \"$sz\"; "+
			"printf 'KGRUN_DATA:'; tail -c %d \"$f\" | base64 -w 0 | tr '+/' '-_'; printf '\\n'",
		shellquote.Quote(remotePath), maxBytes,
	)
	res, err := execFn(ctx, kernelID, script, timeout)
	if err != nil {
		return 0, nil, false, err
	}
	if res == nil {
		return 0, nil, false, errors.New("nil jws exec result")
	}
	if res.ExitCode != 0 {
		return 0, nil, false, fmt.Errorf("remote log tail exited %d: %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	size, encoded, errCode, err := parseRemoteLogEnvelope(res.Stdout)
	if err != nil {
		return 0, nil, false, err
	}
	switch errCode {
	case "symlink":
		return 0, nil, false, fmt.Errorf("refusing remote symlink log target: %s", remotePath)
	case "nonregular":
		return 0, nil, false, fmt.Errorf("refusing non-regular remote log target: %s", remotePath)
	case "missing":
		return 0, nil, true, nil
	}
	if encoded == "" {
		return size, nil, false, nil
	}
	raw, err := base64.URLEncoding.DecodeString(encoded)
	if err != nil {
		return 0, nil, false, fmt.Errorf("decode remote log tail: %w", err)
	}
	return size, raw, false, nil
}

func pollRemoteTarget(ctx context.Context, execFn jws.ShellExecFunc, kernelID string, tgt *remoteLogTarget, chunkBytes int, timeout time.Duration, prefix string, scrub func(string) string, out io.Writer) error {
	sizeScript := fmt.Sprintf(
		"f=%s; if [ -L \"$f\" ]; then echo 'KGRUN_ERR:symlink'; exit 0; fi; "+
			"if [ ! -e \"$f\" ]; then echo 'KGRUN_ERR:missing'; exit 0; fi; "+
			"if [ ! -f \"$f\" ]; then echo 'KGRUN_ERR:nonregular'; exit 0; fi; "+
			"printf 'KGRUN_SIZE:%%s\\n' \"$(wc -c < \"$f\" | tr -d ' ')\"",
		shellquote.Quote(tgt.remotePath),
	)
	res, err := execFn(ctx, kernelID, sizeScript, timeout)
	if err != nil {
		return &transientPollError{err: err}
	}
	if res == nil {
		return &transientPollError{err: errors.New("nil jws exec result")}
	}
	if res.ExitCode != 0 {
		return fmt.Errorf("remote log poll exited %d: %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	size, _, errCode, err := parseRemoteLogEnvelope(res.Stdout)
	if err != nil {
		return err
	}
	switch errCode {
	case "symlink":
		return fmt.Errorf("refusing remote symlink log target: %s", tgt.remotePath)
	case "nonregular":
		return fmt.Errorf("refusing non-regular remote log target: %s", tgt.remotePath)
	case "missing":
		return nil
	}
	if size < tgt.offset {
		tgt.offset = 0
		tgt.pending = ""
	}
	if size == tgt.offset {
		return nil
	}
	// Bounded byte-offset drain per poll cycle (reusing jws/stream.go pattern).
	chunkScript := fmt.Sprintf(
		"f=%s; if [ -L \"$f\" ]; then echo 'KGRUN_ERR:symlink'; exit 0; fi; "+
			"printf 'KGRUN_DATA:'; tail -c +%d \"$f\" | head -c %d | base64 -w 0 | tr '+/' '-_'; printf '\\n'",
		shellquote.Quote(tgt.remotePath), tgt.offset+1, chunkBytes,
	)
	cres, err := execFn(ctx, kernelID, chunkScript, timeout)
	if err != nil {
		return &transientPollError{err: err}
	}
	if cres == nil {
		return &transientPollError{err: errors.New("nil jws chunk result")}
	}
	if cres.ExitCode != 0 {
		return fmt.Errorf("remote log chunk exited %d: %s", cres.ExitCode, strings.TrimSpace(cres.Stderr))
	}
	_, encoded, cerrCode, err := parseRemoteLogEnvelope(cres.Stdout)
	if err != nil {
		return err
	}
	if cerrCode == "symlink" {
		return fmt.Errorf("refusing remote symlink log target: %s", tgt.remotePath)
	}
	if encoded == "" {
		return nil
	}
	chunk, err := base64.URLEncoding.DecodeString(encoded)
	if err != nil {
		return fmt.Errorf("decode remote log chunk at offset %d: %w", tgt.offset, err)
	}
	tgt.offset += int64(len(chunk))
	tgt.pending += string(chunk)
	for {
		idx := strings.IndexByte(tgt.pending, '\n')
		if idx < 0 {
			break
		}
		line := strings.TrimSuffix(tgt.pending[:idx], "\r")
		tgt.pending = tgt.pending[idx+1:]
		if _, err := fmt.Fprintln(out, prefix+scrub(line)); err != nil {
			return err
		}
	}
	return nil
}

func parseRemoteLogEnvelope(stdout string) (size int64, encoded string, errCode string, err error) {
	size = -1
	hasData := false
	for _, rawLine := range strings.Split(stdout, "\n") {
		line := strings.TrimSpace(rawLine)
		switch {
		case strings.HasPrefix(line, "KGRUN_ERR:"):
			return 0, "", strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_ERR:")), nil
		case strings.HasPrefix(line, "KGRUN_SIZE:"):
			v, perr := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_SIZE:")), 10, 64)
			if perr != nil || v < 0 {
				return 0, "", "", fmt.Errorf("invalid remote log size marker %q", line)
			}
			size = v
		case strings.HasPrefix(line, "KGRUN_DATA:"):
			encoded = strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_DATA:"))
			hasData = true
		}
	}
	if size < 0 && !hasData {
		return 0, "", "", errors.New("remote log response missing KGRUN_SIZE/KGRUN_DATA markers")
	}
	return size, encoded, "", nil
}

// WriteTailLines writes the last tailLines lines of data to out, trimming
// trailing CRs, applying prefix+scrub per line. It is the single shared
// log-tail writer for remote engine logs and local proxy/daemon logs.
func WriteTailLines(out io.Writer, data []byte, tailLines int, prefix string, scrub func(string) string) error {
	if scrub == nil {
		scrub = func(s string) string { return s }
	}
	if tailLines <= 0 || len(data) == 0 {
		return nil
	}
	text := strings.TrimSuffix(string(data), "\n")
	lines := strings.Split(text, "\n")
	if len(lines) > tailLines {
		lines = lines[len(lines)-tailLines:]
	}
	for _, line := range lines {
		line = strings.TrimSuffix(line, "\r")
		if _, err := fmt.Fprintln(out, prefix+scrub(line)); err != nil {
			return err
		}
	}
	return nil
}
