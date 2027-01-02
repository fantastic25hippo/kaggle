package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"regexp"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

const (
	defaultLocalLogPoll = 200 * time.Millisecond
)

var (
	logsStdout = os.Stdout
	// Bearer/token patterns tolerate optional quotes around the key, the
	// separator, and the value so JSON-quoted secrets ("api_key": "...",
	// api_key="...", token: "...") are redacted with quotes preserved.
	// Groups: bearer 1=prefix incl. bearer, 2=value lead quote, 3=value,
	// 4=value trail quote; token 1=key lead quote, 2=key, 3=sep, 4=value
	// lead quote, 5=value, 6=value trail quote.
	logsBearerRe      = regexp.MustCompile(`(?i)\b((?:authorization["']?\s*[:=]\s*["']?)?bearer\s+)(["']?)([^\s"',;]+)(["']?)`)
	logsTokenRe       = regexp.MustCompile(`(?i)(["']?)\b(api[_-]?key|proxy[_-]?token|access[_-]?token|auth[_-]?token|refresh[_-]?token|hf[_-]?token|token)(["']?\s*[:=]\s*)(["']?)([^\s"',;&]+)(["']?)`)
	logsKnownSecretRe = regexp.MustCompile(`\b(hf_[A-Za-z0-9]{8,}|ghp_[A-Za-z0-9_]+|github_pat_[A-Za-z0-9_]+|sk-[A-Za-z0-9_-]{12,}|ya29\.[A-Za-z0-9._-]+)\b`)
)

func scrubLogLine(sec *secreturl.SecretURL, line string) string {
	if sec != nil {
		line = sec.Scrub(line)
	}
	line = secreturl.ScrubJWEPath(line)
	line = logsBearerRe.ReplaceAllString(line, "${1}${2}"+secreturl.Redacted+"${4}")
	line = logsTokenRe.ReplaceAllString(line, "${1}${2}${3}${4}"+secreturl.Redacted+"${6}")
	line = logsKnownSecretRe.ReplaceAllString(line, secreturl.Redacted)
	return line
}

type logsFlags struct {
	source, stream, logPath, remoteDir *string
	tailLines, maxBytes                *int
	follow, readStdin                  *bool
	pollInterval                       *time.Duration
}

func buildLogsFlagSet() (*flag.FlagSet, logsFlags) {
	fs := flag.NewFlagSet("logs", flag.ContinueOnError)
	return fs, logsFlags{
		source:       fs.String("source", "engine", "log source: engine, daemon, or proxy"),
		tailLines:    fs.Int("tail", supervisor.DefaultLogTailLines, "number of trailing lines to show"),
		follow:       fs.Bool("follow", false, "stream new log lines until interrupted"),
		stream:       fs.String("stream", "stderr", "remote engine stream: stderr, stdout, or both"),
		maxBytes:     fs.Int("max-bytes", supervisor.DefaultMaxLogBytes, "maximum bytes per fetch"),
		logPath:      fs.String("log", defaultRuntimeFile("kgrun.log"), "local proxy/daemon log path"),
		remoteDir:    fs.String("remote-dir", supervisor.DefaultRemoteDir, "remote kgrun state base directory"),
		pollInterval: fs.Duration("poll-interval", 0, "poll interval for --follow"),
		readStdin:    fs.Bool("read-stdin", false, "read Kaggle URL from stdin"),
	}
}

func runLogs(fullArgs, args []string) int {
	ctx, stop := signal.NotifyContext(context.Background(), syscall.SIGINT, syscall.SIGTERM)
	defer stop()
	var out io.Writer = logsStdout
	if logsStdout == os.Stdout {
		out = cliStdout
	}
	return runLogsWithContext(ctx, fullArgs, args, out)
}

func runLogsWithContext(ctx context.Context, fullArgs, args []string, out io.Writer) int {
	fs, f := buildLogsFlagSet()
	helped, err := parseKgrunFlagsTo(out, fs, args, "kgrun logs [flags]", "Fetch or follow remote engine or local proxy logs")
	if helped {
		return 0
	}
	if err != nil || fs.NArg() > 0 {
		return die(2, "usage: kgrun logs [--source engine|daemon|proxy] [--tail 200] [--follow] [--stream stderr|stdout|both] [--max-bytes 262144] [--read-stdin]")
	}
	source, tailLines, follow, stream := f.source, f.tailLines, f.follow, f.stream
	maxBytes, logPath, remoteDir, pollInterval, readStdin := f.maxBytes, f.logPath, f.remoteDir, f.pollInterval, f.readStdin
	if *tailLines < 0 || *maxBytes <= 0 {
		return die(2, "invalid --tail or --max-bytes")
	}
	src := strings.ToLower(strings.TrimSpace(*source))
	if src != "engine" && src != "daemon" && src != "proxy" {
		return die(2, fmt.Sprintf("unsupported --source %q (expected engine, daemon, or proxy)", *source))
	}
	st := strings.ToLower(strings.TrimSpace(*stream))
	if st != "stderr" && st != "stdout" && st != "both" {
		return die(2, fmt.Sprintf("unsupported --stream %q (expected stderr, stdout, or both)", *stream))
	}
	if src == "daemon" || src == "proxy" {
		var sec *secreturl.SecretURL
		if urlPath := secreturl.RuntimeURLPath(); urlPath != "" {
			if loaded, err := secreturl.LoadFile(urlPath); err == nil {
				sec = loaded
			}
		}
		interval := *pollInterval
		if interval <= 0 {
			interval = defaultLocalLogPoll
		}
		if err := readLocalProxyLog(ctx, *logPath, *tailLines, *maxBytes, *follow, interval, sec, out); err != nil {
			return die(1, err)
		}
		return 0
	}
	sec, err := secreturl.Resolve(secreturl.ResolveOptions{Args: fullArgs, ReadStdin: *readStdin, Stdin: os.Stdin})
	if err != nil {
		return die(1, fmt.Sprintf("no active Kaggle session URL (%v); set %s or run kgrun save-url", err, secreturl.EnvVar))
	}
	hc := sec.HTTPClient(nil, 20*time.Second)
	jc := jws.New(sec, hc)
	kid, err := jc.EnsureKernel(ctx)
	if err != nil {
		if ctx.Err() != nil {
			return 0
		}
		return die(1, sec.ScrubError(err))
	}
	opts := supervisor.LogOptions{
		RemoteDir:    *remoteDir,
		Stream:       st,
		TailLines:    *tailLines,
		TailSet:      true,
		MaxBytes:     *maxBytes,
		Follow:       *follow,
		PollInterval: *pollInterval,
		Scrub:        func(line string) string { return scrubLogLine(sec, line) },
	}
	if err := supervisor.FetchEngineLogs(ctx, jc, kid, opts, out); err != nil {
		if ctx.Err() != nil {
			return 0
		}
		return die(1, sec.ScrubError(err))
	}
	return 0
}

func openLocalLogNoFollow(path string) (*os.File, error) {
	if isInDefaultFallbackDir(path) {
		if err := verifySafeRuntimeDir(filepath.Dir(path)); err != nil {
			return nil, err
		}
	}
	lfi, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if lfi.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("refusing symlink log target: %s", path)
	}
	if !lfi.Mode().IsRegular() {
		return nil, fmt.Errorf("refusing non-regular log target: %s", path)
	}
	f, err := openNoFollow(path, os.O_RDONLY|syscall.O_CLOEXEC, 0)
	if err != nil {
		return nil, err
	}
	ffi, err := f.Stat()
	if err != nil || !ffi.Mode().IsRegular() {
		_ = f.Close()
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("refusing non-regular log target: %s", path)
	}
	return f, nil
}

func readLocalProxyLog(ctx context.Context, path string, tailLines, maxBytes int, follow bool, pollInterval time.Duration, sec *secreturl.SecretURL, out io.Writer) error {
	f, err := openLocalLogNoFollow(path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("local proxy log not found: %s", path)
		}
		return err
	}
	fi, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return err
	}
	size := fi.Size()
	if tailLines > 0 && size > 0 {
		start := max(int64(0), size-int64(maxBytes))
		if _, err := f.Seek(start, io.SeekStart); err != nil {
			_ = f.Close()
			return err
		}
		data, err := io.ReadAll(io.LimitReader(f, int64(maxBytes)))
		if err != nil {
			_ = f.Close()
			return err
		}
		if err := supervisor.WriteTailLines(out, data, tailLines, "", func(line string) string { return scrubLogLine(sec, line) }); err != nil {
			_ = f.Close()
			return err
		}
	}
	_ = f.Close()
	if !follow {
		return nil
	}
	return followLocalProxyLog(ctx, path, size, maxBytes, pollInterval, sec, out)
}

func followLocalProxyLog(ctx context.Context, path string, offset int64, maxBytes int, pollInterval time.Duration, sec *secreturl.SecretURL, out io.Writer) error {
	ticker := time.NewTicker(pollInterval)
	defer ticker.Stop()
	var pending string
	for {
		select {
		case <-ctx.Done():
			return nil
		case <-ticker.C:
		}
		f, err := openLocalLogNoFollow(path)
		if err != nil {
			if errors.Is(err, os.ErrNotExist) {
				continue
			}
			return err
		}
		fi, err := f.Stat()
		if err != nil {
			_ = f.Close()
			return err
		}
		curSize := fi.Size()
		if curSize < offset {
			offset = 0
			pending = ""
		}
		if curSize > offset {
			toRead := min(int64(maxBytes), curSize-offset)
			if _, err := f.Seek(offset, io.SeekStart); err != nil {
				_ = f.Close()
				return err
			}
			buf := make([]byte, toRead)
			n, rerr := io.ReadFull(f, buf)
			if rerr != nil && !errors.Is(rerr, io.EOF) && !errors.Is(rerr, io.ErrUnexpectedEOF) {
				_ = f.Close()
				return rerr
			}
			if n > 0 {
				offset += int64(n)
				pending += string(buf[:n])
				for {
					idx := strings.IndexByte(pending, '\n')
					if idx < 0 {
						break
					}
					line := strings.TrimSuffix(pending[:idx], "\r")
					pending = pending[idx+1:]
					if _, werr := fmt.Fprintln(out, scrubLogLine(sec, line)); werr != nil {
						_ = f.Close()
						return werr
					}
				}
			}
		}
		_ = f.Close()
	}
}
