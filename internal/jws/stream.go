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

	detachedRCMarker   = "KGRUN_RC:"
	detachedSizeMarker = "KGRUN_SIZE:"
)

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

// LineScrubber buffers streamed log bytes by newline and scrubs only
// complete lines (plus a bounded holdback tail for over-long lines, flushed
// at EOF). Scrubbing per ChunkBytes chunk is unsafe: a secret straddling a
// chunk boundary (e.g. "/k/9999" in one chunk, "/<JWE>/proxy" in the next)
// matches neither the exact-secret replacer nor the /k/<id>/<jwe> regex in
// either half and would leak to stderr via OnChunk. Per-line scrubbing is
// equivalent to whole-output scrubbing because no secret pattern (URL path,
// JWE segment, or /k/ regex segment) can contain a newline.
type LineScrubber struct {
	scrub   func(string) string
	emit    func(string)
	pending string
}

// NewLineScrubber constructs a line-buffered scrubber that passes each
// complete line (or bounded whitespace-aligned holdback chunk) through scrub
// before invoking emit.
func NewLineScrubber(scrub func(string) string, emit func(string)) *LineScrubber {
	if scrub == nil {
		scrub = func(s string) string { return s }
	}
	if emit == nil {
		emit = func(string) {}
	}
	return &LineScrubber{scrub: scrub, emit: emit}
}

func (s *LineScrubber) Write(chunk []byte) {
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
func (s *LineScrubber) Flush() {
	if s == nil || s.pending == "" {
		return
	}
	s.emit(s.scrub(s.pending))
	s.pending = ""
}

// Reset discards any buffered partial line (e.g. after remote log truncation).
func (s *LineScrubber) Reset() {
	if s == nil {
		return
	}
	s.pending = ""
}

// TailPollRequest configures one combined remote file-tail poll+chunk call.
type TailPollRequest struct {
	// Path is the absolute remote file path to inspect and read.
	Path string
	// RCPath is an optional absolute path to a detached job.rc file.
	RCPath string
	// Offset is the current 0-based byte offset for incremental draining.
	Offset int64
	// ChunkBytes bounds bytes returned per incremental poll (default 256 KiB).
	ChunkBytes int
	// TailLastBytes, when > 0, reads the trailing N bytes (`tail -c N`)
	// instead of draining incrementally from Offset.
	TailLastBytes int
	// ResetOnShrink, when true and remote file size < Offset, resets the
	// remote read offset to 0 in the same call and sets Shrank=true.
	ResetOnShrink bool
}

// TailPollResult holds the parsed result of one combined remote poll+chunk call.
type TailPollResult struct {
	Size    int64
	Chunk   []byte
	Missing bool
	RC      int
	RCFound bool
	Shrank  bool
}

// PollRemoteFile checks remote file guards (rejecting symlinks and non-regular
// files), reads wc -c size, checks optional RCPath, and emits one bounded
// URL-safe base64 chunk in a single ExecShell call.
func PollRemoteFile(ctx context.Context, exec ShellExecFunc, kernelID string, req TailPollRequest, timeout time.Duration) (*TailPollResult, error) {
	if exec == nil {
		return nil, errors.New("nil shell exec function")
	}
	if strings.TrimSpace(kernelID) == "" {
		return nil, errors.New("empty kernel id")
	}
	if err := ValidateRemoteDir(req.Path); err != nil {
		return nil, err
	}
	if req.RCPath != "" {
		if err := ValidateRemoteDir(req.RCPath); err != nil {
			return nil, err
		}
	}
	if req.Offset < 0 {
		return nil, fmt.Errorf("invalid negative offset %d", req.Offset)
	}
	if req.TailLastBytes <= 0 && req.ChunkBytes <= 0 {
		req.ChunkBytes = defaultDetachedChunkBytes
	}
	res, err := exec(ctx, kernelID, tailPollScript(req), timeout)
	if err != nil {
		return nil, err
	}
	if res == nil {
		return nil, errors.New("nil jws exec result")
	}
	if res.ExitCode != 0 {
		return nil, fmt.Errorf("remote log poll exited %d: %s", res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	rc, rcFound, size, encoded, missing, err := parseTailPollOutput(res.Stdout, req.Path)
	if err != nil {
		return nil, err
	}
	var chunk []byte
	if encoded != "" {
		chunk, err = base64.URLEncoding.DecodeString(encoded)
		if err != nil {
			return nil, fmt.Errorf("decode remote log chunk at offset %d: %w", req.Offset, err)
		}
	}
	return &TailPollResult{
		Size:    size,
		Chunk:   chunk,
		Missing: missing,
		RC:      rc,
		RCFound: rcFound,
		Shrank:  !missing && req.TailLastBytes <= 0 && size < req.Offset,
	}, nil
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
	var streamer *LineScrubber
	if opts.OnChunk != nil {
		streamer = NewLineScrubber(c.Base.Scrub, opts.OnChunk)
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
	started := time.Now()
	lastActivity := started
	logPath := job.dir + "/job.log"
	rcPath := job.dir + "/job.rc"
	for {
		if ctx.Err() != nil {
			return fail(ctx.Err())
		}
		poll, err := PollRemoteFile(ctx, exec, kernelID, TailPollRequest{
			Path:       logPath,
			RCPath:     rcPath,
			Offset:     offset,
			ChunkBytes: opts.ChunkBytes,
		}, opts.PollTimeout)
		if err != nil {
			return fail(err)
		}
		if poll.Missing && offset > 0 {
			return fail(fmt.Errorf("detached log size 0 shrank below offset %d", offset))
		}
		if poll.Shrank {
			return fail(fmt.Errorf("detached log size %d shrank below offset %d", poll.Size, offset))
		}
		if !poll.Missing && poll.Size > offset {
			if len(poll.Chunk) == 0 {
				return fail(fmt.Errorf("empty detached log chunk at offset %d (size %d)", offset, poll.Size))
			}
			if int64(output.Len())+int64(len(poll.Chunk)) > opts.MaxOutputBytes {
				return fail(fmt.Errorf("detached output exceeds %d bytes", opts.MaxOutputBytes))
			}
			output.Write(poll.Chunk)
			offset += int64(len(poll.Chunk))
			lastActivity = time.Now()
			streamer.Write(poll.Chunk)
			if offset < poll.Size {
				continue
			}
		}
		if poll.RCFound {
			streamer.Flush()
			res.ExitCode = poll.RC
			res.TimedOut = poll.RC == 124 || poll.RC == 137
			res.Output = c.Base.Scrub(output.String())
			res.Bytes = int64(output.Len())
			return res, nil
		}
		if opts.OnHeartbeat != nil && time.Since(lastActivity) >= opts.HeartbeatInterval {
			opts.OnHeartbeat(time.Since(started), offset)
			lastActivity = time.Now()
		}
		select {
		case <-ctx.Done():
			return fail(ctx.Err())
		case <-time.After(opts.PollInterval):
		}
	}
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
