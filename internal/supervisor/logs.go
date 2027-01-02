package supervisor

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"path"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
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
	scrubber   *jws.LineScrubber
	writeErr   error
}

// FetchEngineLogs reads and optionally follows remote engine logs over JWS
// using the shared combined poll+chunk tailer, refusing remote symlinks and
// scrubbing every output line before writing to out.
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
	for _, tgt := range targets {
		pfx := targetPrefix(prefix, tgt.label)
		tgt.scrubber = jws.NewLineScrubber(scrub, func(s string) {
			if tgt.writeErr != nil {
				return
			}
			if strings.HasSuffix(s, "\n") {
				line := strings.TrimSuffix(strings.TrimSuffix(s, "\n"), "\r")
				_, tgt.writeErr = fmt.Fprintln(out, pfx+line)
				return
			}
			_, tgt.writeErr = io.WriteString(out, pfx+s)
		})
	}

	foundAny := false
	var firstMissingErr error
	for _, tgt := range targets {
		res, err := jws.PollRemoteFile(ctx, execFn, kernelID, jws.TailPollRequest{
			Path:          tgt.remotePath,
			TailLastBytes: maxBytes,
		}, pollTimeout)
		if err != nil {
			if ctx.Err() != nil {
				return nil
			}
			return err
		}
		if res.Missing {
			if firstMissingErr == nil {
				firstMissingErr = fmt.Errorf("remote engine log not found: %s", tgt.remotePath)
			}
			continue
		}
		foundAny = true
		tgt.offset = res.Size
		if tailLines > 0 && len(res.Chunk) > 0 {
			if err := WriteTailLines(out, res.Chunk, tailLines, targetPrefix(prefix, tgt.label), scrub); err != nil {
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
		for _, tgt := range targets {
			if err := pollRemoteTarget(ctx, execFn, kernelID, tgt, maxBytes, pollTimeout); err != nil {
				if ctx.Err() != nil {
					return nil
				}
				return err
			}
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

func pollRemoteTarget(ctx context.Context, execFn jws.ShellExecFunc, kernelID string, tgt *remoteLogTarget, chunkBytes int, timeout time.Duration) error {
	res, err := jws.PollRemoteFile(ctx, execFn, kernelID, jws.TailPollRequest{
		Path:          tgt.remotePath,
		Offset:        tgt.offset,
		ChunkBytes:    chunkBytes,
		ResetOnShrink: true,
	}, timeout)
	if err != nil {
		return err
	}
	if res.Missing {
		return nil
	}
	if res.Shrank {
		tgt.offset = 0
		tgt.scrubber.Reset()
	}
	if len(res.Chunk) == 0 {
		return nil
	}
	tgt.offset += int64(len(res.Chunk))
	tgt.scrubber.Write(res.Chunk)
	return tgt.writeErr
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
