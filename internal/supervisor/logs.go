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
	DefaultLogTailLines    = 200
	DefaultMaxLogBytes     = 256 << 10
	defaultLogPollInterval = time.Second
	defaultLogPollTimeout  = 15 * time.Second
)

// LogOptions configures FetchEngineLogs over Kaggle Jupyter WebSocket.
type LogOptions struct {
	RemoteDir    string
	Stream       string // "stderr", "stdout", or "both"
	TailLines    int
	TailSet      bool
	MaxBytes     int
	Follow       bool
	PollInterval time.Duration
	PollTimeout  time.Duration
	Exec         jws.ShellExecFunc
	Scrub        func(string) string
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

	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
		}
		if ctx.Err() != nil {
			return nil
		}
		if err := pollRemoteTargets(ctx, execFn, kernelID, targets, maxBytes, pollTimeout, prefix, scrub, out); err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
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
	return pollRemoteTargets(ctx, execFn, kernelID, []*remoteLogTarget{tgt}, chunkBytes, timeout, prefix != "", scrub, out)
}

func buildRemoteLogPollScript(targets []*remoteLogTarget, chunkBytes int) string {
	parts := make([]string, 0, len(targets))
	for _, tgt := range targets {
		parts = append(parts, fmt.Sprintf(
			"printf 'KGRUN_STREAM:%%s\\n' %s; "+
				"f=%s; off=%d; "+
				"if [ -L \"$f\" ]; then printf 'KGRUN_ERR:symlink\\n'; "+
				"elif [ ! -e \"$f\" ]; then printf 'KGRUN_ERR:missing\\n'; "+
				"elif [ ! -f \"$f\" ]; then printf 'KGRUN_ERR:nonregular\\n'; "+
				"else sz=$(wc -c < \"$f\" | tr -d ' '); printf 'KGRUN_SIZE:%%s\\n' \"$sz\"; "+
				"if [ \"$sz\" -lt \"$off\" ]; then off=0; fi; "+
				"if [ \"$sz\" -gt \"$off\" ]; then printf 'KGRUN_DATA:'; "+
				"tail -c +\"$((off + 1))\" \"$f\" | head -c %d | base64 -w 0 | tr '+/' '-_'; "+
				"printf '\\n'; fi; fi",
			shellquote.Quote(tgt.label), shellquote.Quote(tgt.remotePath), tgt.offset, chunkBytes,
		))
	}
	return strings.Join(parts, "\n")
}

type remoteLogEnvelope struct {
	size    int64
	encoded string
	errCode string
	hasData bool
}

func pollRemoteTargets(ctx context.Context, execFn jws.ShellExecFunc, kernelID string, targets []*remoteLogTarget, chunkBytes int, timeout time.Duration, prefixEnabled bool, scrub func(string) string, out io.Writer) error {
	script := buildRemoteLogPollScript(targets, chunkBytes)
	res, err := execFn(ctx, kernelID, script, timeout)
	if err != nil {
		return err
	}
	if res == nil {
		return errors.New("nil jws exec result")
	}
	if res.ExitCode != 0 {
		return fmt.Errorf("remote log poll exited %d: %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	envelopes, err := parseBatchedRemoteLogEnvelopes(res.Stdout, targets)
	if err != nil {
		return err
	}
	for _, tgt := range targets {
		env := envelopes[tgt.label]
		switch env.errCode {
		case "symlink":
			return fmt.Errorf("refusing remote symlink log target: %s", tgt.remotePath)
		case "nonregular":
			return fmt.Errorf("refusing non-regular remote log target: %s", tgt.remotePath)
		case "missing":
			continue
		}
		if env.size >= 0 && env.size < tgt.offset {
			tgt.offset = 0
			tgt.pending = ""
		}
		if env.encoded == "" {
			continue
		}
		chunk, err := base64.URLEncoding.DecodeString(env.encoded)
		if err != nil {
			return fmt.Errorf("decode remote log chunk at offset %d: %w", tgt.offset, err)
		}
		tgt.offset += int64(len(chunk))
		tgt.pending += string(chunk)
		prefix := targetPrefix(prefixEnabled, tgt.label)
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
	}
	return nil
}

func parseBatchedRemoteLogEnvelopes(stdout string, targets []*remoteLogTarget) (map[string]*remoteLogEnvelope, error) {
	byLabel := make(map[string]*remoteLogEnvelope, len(targets))
	ensure := func(label string) *remoteLogEnvelope {
		env := byLabel[label]
		if env == nil {
			env = &remoteLogEnvelope{size: -1}
			byLabel[label] = env
		}
		return env
	}
	var currentLabel string
	for _, rawLine := range strings.Split(stdout, "\n") {
		line := strings.TrimSpace(rawLine)
		switch {
		case strings.HasPrefix(line, "KGRUN_STREAM:"):
			currentLabel = strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_STREAM:"))
			ensure(currentLabel)
		case strings.HasPrefix(line, "KGRUN_ERR:"):
			if currentLabel == "" && len(targets) == 1 {
				currentLabel = targets[0].label
			}
			if currentLabel != "" {
				ensure(currentLabel).errCode = strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_ERR:"))
			}
		case strings.HasPrefix(line, "KGRUN_SIZE:"):
			v, perr := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_SIZE:")), 10, 64)
			if perr != nil || v < 0 {
				return nil, fmt.Errorf("invalid remote log size marker %q", line)
			}
			if currentLabel == "" && len(targets) == 1 {
				currentLabel = targets[0].label
			}
			if currentLabel != "" {
				ensure(currentLabel).size = v
			}
		case strings.HasPrefix(line, "KGRUN_DATA:"):
			if currentLabel == "" && len(targets) == 1 {
				currentLabel = targets[0].label
			}
			if currentLabel != "" {
				env := ensure(currentLabel)
				env.encoded = strings.TrimSpace(strings.TrimPrefix(line, "KGRUN_DATA:"))
				env.hasData = true
			}
		}
	}
	for _, tgt := range targets {
		env := byLabel[tgt.label]
		if env == nil {
			return nil, fmt.Errorf("remote log response missing KGRUN_SIZE/KGRUN_DATA markers for stream %q", tgt.label)
		}
		if env.errCode == "" && env.size < 0 && !env.hasData {
			return nil, errors.New("remote log response missing KGRUN_SIZE/KGRUN_DATA markers")
		}
	}
	return byLabel, nil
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
