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

	"github.com/fantastic25hippo/kaggle/internal/shellquote"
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
	detachedAlive      = "KGRUN_ALIVE"
)

var errDetachedNoVerifiedKill = errors.New("refusing PGID kill: pid_starttime unverified")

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

	// Launch: fresh per-call WS dial via ExecShell.
	launchOut, err := run(ctx, detachedLaunchScript(job, script, opts.RemoteTimeout), opts.PollTimeout)
	if err != nil {
		return nil, err
	}
	pid, ok := parseLaunchedPID(launchOut)
	if !ok {
		return nil, errors.New("detached launch did not report a pid")
	}
	job.pid = pid
	// Best-effort expected starttime; unknown starttime later refuses kills.
	if start, perr := c.fetchProcStat(ctx, run, pid, opts.PollTimeout); perr == nil {
		job.expectedStart, job.haveStart = start, true
	}

	fail := func(cause error) (*DetachedResult, error) {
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
	for {
		if ctx.Err() != nil {
			return fail(ctx.Err())
		}
		pollOut, err := run(ctx, detachedPollScript(job.dir), opts.PollTimeout)
		if err != nil {
			return fail(err)
		}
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
				return fail(err)
			}
			if len(chunk) == 0 {
				return fail(fmt.Errorf("empty detached log chunk at offset %d (size %d)", offset, size))
			}
			if int64(output.Len())+int64(len(chunk)) > opts.MaxOutputBytes {
				return fail(fmt.Errorf("detached output exceeds %d bytes", opts.MaxOutputBytes))
			}
			output.Write(chunk)
			offset += int64(len(chunk))
			lastActivity = time.Now()
			if opts.OnChunk != nil {
				opts.OnChunk(c.Base.Scrub(string(chunk)))
			}
		}
		if rcFound {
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
		select {
		case <-ctx.Done():
			return fail(ctx.Err())
		case <-time.After(opts.PollInterval):
		}
	}
}

func detachedLaunchScript(job *detachedJob, script string, remoteTimeout time.Duration) string {
	encoded := base64.StdEncoding.EncodeToString([]byte(script))
	dir := shellquote.Quote(job.dir)
	return fmt.Sprintf(`mkdir -p %[1]s
printf %%s '%[2]s' | base64 -d > %[1]s/job.sh
rm -f %[1]s/job.log %[1]s/job.rc %[1]s/job.rc.tmp %[1]s/job.pid
setsid bash -c 'timeout --foreground --kill-after=10s %[3]s bash "$1/job.sh" >> "$1/job.log" 2>&1; echo $? > "$1/job.rc.tmp"; mv "$1/job.rc.tmp" "$1/job.rc"' _ %[1]s >/dev/null 2>&1 &
pid=$!
echo $pid > %[1]s/job.pid
echo $pid
`, dir, encoded, remoteTimeoutString(remoteTimeout))
}

func detachedPollScript(dir string) string {
	q := shellquote.Quote(dir)
	return fmt.Sprintf(`if [ -f %[1]s/job.rc ]; then printf 'KGRUN_RC:%%s\n' "$(cat %[1]s/job.rc)"; fi
if [ -f %[1]s/job.log ]; then printf 'KGRUN_SIZE:%%s\n' "$(wc -c < %[1]s/job.log | tr -d ' ')"; else printf 'KGRUN_SIZE:0\n'; fi
`, q)
}

func detachedChunkScript(dir string, offset int64, chunkBytes int) string {
	return fmt.Sprintf("tail -c +%d %s/job.log | head -c %d | base64 -w 0 | tr '+/' '-_'",
		offset+1, shellquote.Quote(dir), chunkBytes)
}

func parseLaunchedPID(out string) (int, bool) {
	lines := strings.Split(out, "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if n, err := strconv.Atoi(strings.TrimSpace(lines[i])); err == nil && n > 0 {
			return n, true
		}
	}
	return 0, false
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
		return nil, fmt.Errorf("decode detached log chunk at offset %d: %w", offset, err)
	}
	return decoded, nil
}

// parseProcStat extracts pgrp (field 5) and starttime (field 22) from a
// /proc/<pid>/stat line, tolerating spaces/parens inside the comm field.
func parseProcStat(stat string) (pgrp int, startTime uint64, err error) {
	idx := strings.LastIndex(stat, ")")
	if idx < 0 {
		return 0, 0, errors.New("bad /proc stat: no comm terminator")
	}
	fields := strings.Fields(stat[idx+1:])
	// fields[0]=state(3) fields[1]=ppid(4) fields[2]=pgrp(5) fields[19]=starttime(22)
	if len(fields) < 20 {
		return 0, 0, fmt.Errorf("bad /proc stat: %d fields after comm", len(fields))
	}
	pgrp, err = strconv.Atoi(fields[2])
	if err != nil {
		return 0, 0, fmt.Errorf("bad /proc stat pgrp: %w", err)
	}
	startTime, err = strconv.ParseUint(fields[19], 10, 64)
	if err != nil {
		return 0, 0, fmt.Errorf("bad /proc stat starttime: %w", err)
	}
	return pgrp, startTime, nil
}

func (c *Client) fetchProcStat(ctx context.Context, run func(context.Context, string, time.Duration) (string, error), pid int, timeout time.Duration) (uint64, error) {
	out, err := run(ctx, fmt.Sprintf("cat /proc/%d/stat", pid), timeout)
	if err != nil {
		return 0, err
	}
	_, start, err := parseProcStat(out)
	return start, err
}

// killDetachedJob runs the bounded WithoutCancel cleanup: re-read pid and
// /proc/<pid>/stat, verify pid_starttime still matches the launch-time
// value and pgrp == pid (setsid leader), then TERM the PGID, wait TermGrace,
// re-verify, and KILL the PGID if the process is still alive.
func (c *Client) killDetachedJob(ctx context.Context, kernelID string, job *detachedJob, run func(context.Context, string, time.Duration) (string, error), opts DetachedOptions) error {
	cleanupCtx, cancel := context.WithTimeout(context.WithoutCancel(ctx), job.cleanupTimeout)
	defer cancel()
	verify := func() (int, uint64, error) {
		out, err := run(cleanupCtx, fmt.Sprintf("cat %s/job.pid", shellquote.Quote(job.dir)), time.Second)
		if err != nil {
			return 0, 0, err
		}
		pid, ok := parseLaunchedPID(out)
		if !ok || pid != job.pid {
			return 0, 0, fmt.Errorf("pidfile pid does not match launched pid %d", job.pid)
		}
		statOut, err := run(cleanupCtx, fmt.Sprintf("cat /proc/%d/stat", pid), time.Second)
		if err != nil {
			return 0, 0, err
		}
		pgrp, start, err := parseProcStat(statOut)
		if err != nil {
			return 0, 0, err
		}
		if !job.haveStart || start != job.expectedStart {
			return 0, 0, errDetachedNoVerifiedKill
		}
		if pgrp != pid {
			return 0, 0, fmt.Errorf("%w: pgrp %d != pid %d", errDetachedNoVerifiedKill, pgrp, pid)
		}
		return pgrp, start, nil
	}
	pgrp, _, err := verify()
	if err != nil {
		return err
	}
	if _, err := run(cleanupCtx, fmt.Sprintf("kill -TERM -%d", pgrp), time.Second); err != nil {
		return err
	}
	deadline := time.Now().Add(job.termGrace)
	for time.Now().Before(deadline) {
		out, err := run(cleanupCtx, fmt.Sprintf("test -e /proc/%d/stat && echo %s", job.pid, detachedAlive), time.Second)
		if err != nil {
			// Transport error: liveness is unknown. Fail closed with a
			// wrapped error (surfaced by RunDetached) and send no KILL.
			return fmt.Errorf("alive probe after TERM failed (refusing blind KILL): %w", err)
		}
		if !strings.Contains(out, detachedAlive) {
			return nil // probe succeeded and the process is gone
		}
		time.Sleep(25 * time.Millisecond)
	}
	if cleanupCtx.Err() != nil {
		return cleanupCtx.Err()
	}
	if _, _, err := verify(); err != nil {
		return err // died or reused during grace: do not KILL
	}
	_, err = run(cleanupCtx, fmt.Sprintf("kill -KILL -%d", pgrp), time.Second)
	return err
}
