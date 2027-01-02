package jws

import (
	"context"
	"encoding/base64"
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"time"
)

// Detached execution (PR-2): the remote command runs under setsid behind a
// mandatory `timeout --foreground --kill-after=10s <dur>` (--foreground keeps
// the child in the setsid leader's process group so a PGID TERM reaches the
// whole job; plain timeout would orphan it in its own PGID), with
// stdout+stderr appended to
// a remote log file and the exit code published atomically
// (job.rc.tmp -> mv -> job.rc). The local side polls by byte offset using
// one fresh ExecShell call (hence one fresh WebSocket dial) per poll/chunk,
// drains the log with padded base64.URLEncoding chunks, and performs a
// final drain once job.rc appears. On local cancellation it runs a bounded
// context.WithoutCancel cleanup that verifies pid_starttime from
// /proc/<pid>/stat before any PGID kill, so a reused PID is never killed.

const (
	defaultDetachedPollInterval      = time.Second
	defaultDetachedHeartbeatInterval = 15 * time.Second
	defaultDetachedChunkBytes        = 256 << 10
	defaultDetachedPollTimeout       = 30 * time.Second
	defaultDetachedCleanup           = 5 * time.Second
	defaultDetachedTermGrace         = time.Second
	defaultDetachedMaxOutput         = 64 << 20
	defaultDetachedMaxPollRetries    = 5
	defaultDetachedRetryBaseBackoff  = 500 * time.Millisecond
	defaultDetachedRetryMaxBackoff   = 8 * time.Second

	detachedRCMarker   = "KGRUN_RC:"
	detachedSizeMarker = "KGRUN_SIZE:"
)

type detachedDecodeError struct{ err error }

func (e *detachedDecodeError) Error() string { return e.err.Error() }
func (e *detachedDecodeError) Unwrap() error { return e.err }

func detachedBackoffDelay(base, maxDelay time.Duration, attempt int) time.Duration {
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

func sleepWithContext(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

var errDetachedNoVerifiedKill = errors.New("refusing PGID kill: pid_starttime unverified")

// detachedChunkHoldbackBytes bounds how much of a single over-long log line
// the streaming scrubber holds back un-emitted. Complete lines are always
// scrubbed and emitted whole; only a line longer than this is force-emitted,
// and only through its last whitespace at or before the cut. If no
// whitespace precedes the cut (one whitespace-free mega-token), buffering
// continues until the next whitespace/newline/EOF instead of hard-cutting
// mid-token, so a secret in such a token can never straddle an emit
// boundary and leak at Flush.
const detachedChunkHoldbackBytes = 32 << 10

// chunkLineScrubber buffers streamed log bytes by newline and scrubs only
// complete lines (plus a bounded holdback tail for over-long lines, flushed
// at EOF). Scrubbing per ChunkBytes chunk is unsafe: a secret straddling a
// chunk boundary (e.g. "/k/9999" in one chunk, "/<JWE>/proxy" in the next)
// matches neither the exact-secret replacer nor the /k/<id>/<jwe> regex in
// either half and would leak to stderr via OnChunk. Per-line scrubbing is
// equivalent to whole-output scrubbing because no secret pattern (URL path,
// JWE segment, or /k/ regex segment) can contain a newline.
type chunkLineScrubber struct {
	scrub   func(string) string
	emit    func(string)
	pending string
}

func (s *chunkLineScrubber) Write(chunk []byte) {
	if s == nil || len(chunk) == 0 {
		return
	}
	s.pending += string(chunk)
	for {
		i := strings.IndexByte(s.pending, '\n')
		if i < 0 {
			break
		}
		s.emit(s.scrub(s.pending[:i+1]))
		s.pending = s.pending[i+1:]
	}
	for len(s.pending) > detachedChunkHoldbackBytes {
		cut := len(s.pending) - detachedChunkHoldbackBytes
		ws := strings.LastIndexAny(s.pending[:cut], " \t\r")
		if ws < 0 {
			break
		}
		cut = ws + 1
		s.emit(s.scrub(s.pending[:cut]))
		s.pending = s.pending[cut:]
	}
}

// Flush emits the scrubbed holdback remainder (final line without newline).
func (s *chunkLineScrubber) Flush() {
	if s == nil || s.pending == "" {
		return
	}
	s.emit(s.scrub(s.pending))
	s.pending = ""
}

// ShellExecFunc runs one remote shell script in the kernel. The default is
// Client.ExecShell, which dials a fresh WebSocket per call. Tests inject a
// fake through DetachedOptions.Exec.
type ShellExecFunc func(ctx context.Context, kernelID, script string, timeout time.Duration) (*ExecResult, error)

type DetachedOptions struct {
	// RemoteTimeout is mandatory (> 0): enforced remotely via
	// `timeout --kill-after=10s <dur>`.
	RemoteTimeout time.Duration
	// RemoteDir defaults to /tmp/kgrun/jobs/<JobID>.
	RemoteDir string
	// JobID defaults to a random hex id; must match [A-Za-z0-9._-]+.
	JobID string
	// PollInterval between offset polls (default 1s).
	PollInterval time.Duration
	// ChunkBytes per drain chunk (default 256KiB).
	ChunkBytes int
	// PollTimeout bounds each individual remote exec call (default 30s).
	PollTimeout time.Duration
	// CleanupTimeout bounds the WithoutCancel kill cleanup (default 5s,
	// must be <= 5s).
	CleanupTimeout time.Duration
	// TermGrace waits after TERM before KILL (default 1s).
	TermGrace time.Duration
	// MaxOutputBytes caps accumulated drained output (default 64MiB).
	MaxOutputBytes int64
	// HeartbeatInterval controls how often OnHeartbeat fires while no new
	// log bytes arrive (default 15s).
	HeartbeatInterval time.Duration
	// MaxPollRetries caps consecutive transient poll/chunk exec retries
	// before failing (default 5).
	MaxPollRetries int
	// RetryBackoff is the initial exponential backoff delay between transient
	// poll/chunk retries (default 500ms, capped at 8s).
	RetryBackoff time.Duration
	// OnChunk, if non-nil, receives each scrubbed log chunk as polls drain it.
	OnChunk func(chunk string)
	// OnHeartbeat, if non-nil, fires during silent poll intervals with
	// elapsed job time and total drained bytes.
	OnHeartbeat func(elapsed time.Duration, bytes int64)
	// Exec overrides the per-call shell exec (default Client.ExecShell).
	Exec ShellExecFunc
}

type DetachedResult struct {
	JobID     string `json:"job_id"`
	RemoteDir string `json:"remote_dir"`
	KernelID  string `json:"kernel_id"`
	Output    string `json:"output"`
	Bytes     int64  `json:"bytes"`
	ExitCode  int    `json:"exit_code"`
	TimedOut  bool   `json:"timed_out"`
}

type detachedJob struct {
	id             string
	dir            string
	pid            int
	expectedStart  uint64
	haveStart      bool
	cleanupTimeout time.Duration
	termGrace      time.Duration
}

var detachedJobIDRe = regexp.MustCompile(`^[A-Za-z0-9._-]+$`)

func normalizeDetachedOptions(opts DetachedOptions) (DetachedOptions, error) {
	if opts.RemoteTimeout <= 0 {
		return opts, errors.New("--remote-timeout (RemoteTimeout) is required and must be > 0")
	}
	if opts.JobID == "" {
		opts.JobID = randHex(8)
	}
	if !detachedJobIDRe.MatchString(opts.JobID) || strings.Contains(opts.JobID, "..") {
		return opts, fmt.Errorf("invalid detached job id %q", opts.JobID)
	}
	if opts.RemoteDir == "" {
		opts.RemoteDir = "/tmp/kgrun/jobs/" + opts.JobID
	} else if err := ValidateRemoteDir(opts.RemoteDir); err != nil {
		return opts, err
	}
	if opts.PollInterval <= 0 {
		opts.PollInterval = defaultDetachedPollInterval
	}
	if opts.ChunkBytes <= 0 {
		opts.ChunkBytes = defaultDetachedChunkBytes
	}
	if opts.PollTimeout <= 0 {
		opts.PollTimeout = defaultDetachedPollTimeout
	}
	if opts.CleanupTimeout <= 0 {
		opts.CleanupTimeout = defaultDetachedCleanup
	}
	if opts.CleanupTimeout > 5*time.Second {
		return opts, errors.New("detached CleanupTimeout must be <= 5s")
	}
	if opts.TermGrace <= 0 {
		opts.TermGrace = defaultDetachedTermGrace
	}
	if opts.MaxOutputBytes <= 0 {
		opts.MaxOutputBytes = defaultDetachedMaxOutput
	}
	if opts.HeartbeatInterval <= 0 {
		opts.HeartbeatInterval = defaultDetachedHeartbeatInterval
	}
	if opts.MaxPollRetries <= 0 {
		opts.MaxPollRetries = defaultDetachedMaxPollRetries
	}
	if opts.RetryBackoff <= 0 {
		opts.RetryBackoff = defaultDetachedRetryBaseBackoff
	}
	return opts, nil
}

// ValidateRemoteDir rejects empty/whitespace-only, relative, control-char,
// and ".."-segment remote directories. It is the single strict validator
// shared by jws detached jobs and the supervisor staging paths.
func ValidateRemoteDir(dir string) error {
	if strings.TrimSpace(dir) == "" {
		return fmt.Errorf("invalid detached RemoteDir %q: must not be whitespace-only", dir)
	}
	if !strings.HasPrefix(dir, "/") {
		return fmt.Errorf("invalid detached RemoteDir %q: must be an absolute path", dir)
	}
	for i := 0; i < len(dir); i++ {
		if dir[i] < 0x20 || dir[i] == 0x7f {
			return fmt.Errorf("invalid detached RemoteDir %q: contains control character", dir)
		}
	}
	for _, seg := range strings.Split(dir, "/") {
		if seg == ".." {
			return fmt.Errorf("invalid detached RemoteDir %q: must not contain '..' segment", dir)
		}
	}
	return nil
}

func remoteTimeoutString(d time.Duration) string {
	secs := (d + time.Second - 1) / time.Second
	if secs < 1 {
		secs = 1
	}
	return strconv.FormatInt(int64(secs), 10) + "s"
}

// RunDetached launches script detached on the remote host and streams its
// combined log back by byte offset until job.rc appears (then drains to
// EOF). On context cancellation it verifies the recorded pid_starttime and
// only then TERM/KILLs the process group, bounded by CleanupTimeout.
func (c *Client) RunDetached(ctx context.Context, kernelID, script string, opts DetachedOptions) (*DetachedResult, error) {
	if c == nil || c.Base == nil {
		return nil, errors.New("nil SecretURL")
	}
	if strings.TrimSpace(kernelID) == "" {
		return nil, errors.New("empty kernel id")
	}
	if strings.TrimSpace(script) == "" {
		return nil, errors.New("empty detached script")
	}
	var err error
	if opts, err = normalizeDetachedOptions(opts); err != nil {
		return nil, c.Base.ScrubError(err)
	}
	exec := opts.Exec
	if exec == nil {
		exec = c.ExecShell
	}
	job := &detachedJob{
		id: opts.JobID, dir: opts.RemoteDir,
		cleanupTimeout: opts.CleanupTimeout, termGrace: opts.TermGrace,
	}
	res := &DetachedResult{JobID: job.id, RemoteDir: job.dir, KernelID: kernelID}
	var output strings.Builder
	var streamer *chunkLineScrubber
	if opts.OnChunk != nil {
		streamer = &chunkLineScrubber{scrub: c.Base.Scrub, emit: opts.OnChunk}
	}

	run := func(callCtx context.Context, remoteScript string, timeout time.Duration) (string, error) {
		r, err := exec(callCtx, kernelID, remoteScript, timeout)
		if err != nil {
			return "", c.Base.ScrubError(err)
		}
		if r == nil {
			return "", errors.New("nil detached exec result")
		}
		return r.Stdout, nil
	}

	// Launch: fresh per-call WS dial via ExecShell, emitting pid and starttime atomically.
	launchOut, err := run(ctx, detachedLaunchScript(job, script, opts.RemoteTimeout), opts.PollTimeout)
	if err != nil {
		return nil, err
	}
	pid, start, haveStart, ok := parseLaunchOutput(launchOut)
	if !ok {
		return nil, errors.New("detached launch did not report a pid")
	}
	job.pid, job.expectedStart, job.haveStart = pid, start, haveStart

	fail := func(cause error) (*DetachedResult, error) {
		streamer.Flush()
		res.Output = c.Base.Scrub(output.String())
		res.Bytes = int64(len(output.String()))
		if ctx.Err() != nil {
			if kerr := c.killDetachedJob(ctx, kernelID, job, run, opts); kerr != nil {
				return res, c.Base.ScrubError(fmt.Errorf("%v (cleanup: %v)", cause, kerr))
			}
		}
		return res, c.Base.ScrubError(cause)
	}

	var offset int64
	consecutiveErrs := 0
	started := time.Now()
	lastActivity := started
	for {
		if ctx.Err() != nil {
			return fail(ctx.Err())
		}
		pollOut, err := run(ctx, detachedPollScript(job.dir), opts.PollTimeout)
		if err != nil {
			if ctx.Err() != nil {
				return fail(ctx.Err())
			}
			consecutiveErrs++
			if consecutiveErrs > opts.MaxPollRetries {
				return fail(err)
			}
			if serr := sleepWithContext(ctx, detachedBackoffDelay(opts.RetryBackoff, defaultDetachedRetryMaxBackoff, consecutiveErrs)); serr != nil {
				return fail(serr)
			}
			continue
		}
		consecutiveErrs = 0
		rc, rcFound, size, err := parsePollOutput(pollOut)
		if err != nil {
			return fail(err)
		}
		if size < offset {
			return fail(fmt.Errorf("detached log size %d shrank below offset %d", size, offset))
		}
		for offset < size {
			if ctx.Err() != nil {
				return fail(ctx.Err())
			}
			chunk, err := fetchDetachedChunk(ctx, run, job.dir, offset, opts.ChunkBytes, opts.PollTimeout)
			if err != nil {
				if ctx.Err() != nil {
					return fail(ctx.Err())
				}
				var decErr *detachedDecodeError
				if errors.As(err, &decErr) {
					return fail(decErr.err)
				}
				consecutiveErrs++
				if consecutiveErrs > opts.MaxPollRetries {
					return fail(err)
				}
				if serr := sleepWithContext(ctx, detachedBackoffDelay(opts.RetryBackoff, defaultDetachedRetryMaxBackoff, consecutiveErrs)); serr != nil {
					return fail(serr)
				}
				continue
			}
			consecutiveErrs = 0
			if len(chunk) == 0 {
				return fail(fmt.Errorf("empty detached log chunk at offset %d (size %d)", offset, size))
			}
			if int64(output.Len())+int64(len(chunk)) > opts.MaxOutputBytes {
				return fail(fmt.Errorf("detached output exceeds %d bytes", opts.MaxOutputBytes))
			}
			output.Write(chunk)
			offset += int64(len(chunk))
			lastActivity = time.Now()
			streamer.Write(chunk)
		}
		if rcFound {
			streamer.Flush()
			res.ExitCode = rc
			res.TimedOut = rc == 124 || rc == 137
			res.Output = c.Base.Scrub(output.String())
			res.Bytes = int64(output.Len())
			return res, nil
		}
		if opts.OnHeartbeat != nil && time.Since(lastActivity) >= opts.HeartbeatInterval {
			opts.OnHeartbeat(time.Since(started), offset)
			lastActivity = time.Now()
		}
		if serr := sleepWithContext(ctx, opts.PollInterval); serr != nil {
			return fail(serr)
		}
	}
}

func parsePollOutput(out string) (rc int, rcFound bool, size int64, err error) {
	size = -1
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(line, detachedRCMarker):
			v, verr := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, detachedRCMarker)))
			if verr != nil {
				return 0, false, 0, fmt.Errorf("bad detached rc marker %q", line)
			}
			rc, rcFound = v, true
		case strings.HasPrefix(line, detachedSizeMarker):
			v, verr := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, detachedSizeMarker)), 10, 64)
			if verr != nil {
				return 0, false, 0, fmt.Errorf("bad detached size marker %q", line)
			}
			size = v
		}
	}
	if size < 0 {
		return 0, false, 0, errors.New("detached poll missing KGRUN_SIZE marker")
	}
	return rc, rcFound, size, nil
}

func fetchDetachedChunk(ctx context.Context, run func(context.Context, string, time.Duration) (string, error), dir string, offset int64, chunkBytes int, timeout time.Duration) ([]byte, error) {
	out, err := run(ctx, detachedChunkScript(dir, offset, chunkBytes), timeout)
	if err != nil {
		return nil, err
	}
	enc := strings.TrimSpace(out)
	if enc == "" {
		return nil, nil
	}
	// Padded base64.URLEncoding, matching internal/qualify nsys_fetch.
	decoded, err := base64.URLEncoding.DecodeString(enc)
	if err != nil {
		return nil, &detachedDecodeError{err: fmt.Errorf("decode detached log chunk at offset %d: %w", offset, err)}
	}
	return decoded, nil
}

// killDetachedJob runs the bounded WithoutCancel cleanup in one remote shell
// script: verify job.pid and /proc/<pid>/stat (pgrp == pid, starttime match),
// TERM the PGID, wait TermGrace, re-verify, and KILL the PGID if still alive.
func (c *Client) killDetachedJob(ctx context.Context, kernelID string, job *detachedJob, run func(context.Context, string, time.Duration) (string, error), opts DetachedOptions) error {
	if job.pid <= 0 || !job.haveStart {
		return errDetachedNoVerifiedKill
	}
	cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), job.cleanupTimeout)
	defer cancel()
	out, err := run(cleanupCtx, detachedKillScript(job.dir, job.pid, job.expectedStart, job.termGrace), job.cleanupTimeout)
	if err != nil {
		return fmt.Errorf("detached teardown failed (refusing blind KILL): %w", err)
	}
	return parseDetachedKillOutput(out)
}
