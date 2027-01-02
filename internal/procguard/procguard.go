// Package procguard provides fail-closed Linux /proc process-identity
// verification and process/process-group termination using pure stdlib Go.
package procguard

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// DefaultProcRoot is the default Linux procfs mount point.
const DefaultProcRoot = "/proc"

// DefaultTermGrace is the default grace window between SIGTERM and SIGKILL.
const DefaultTermGrace = time.Second

// Stat holds parsed fields from /proc/<pid>/stat.
type Stat struct {
	State     byte
	PGRP      int
	Starttime string
}

// Spec describes the expected identity of a process to verify or terminate.
type Spec struct {
	PID            int
	PGID           int
	Starttime      string
	CmdlineMatch   string
	RequireCmdline bool
	ProcessGroup   bool
	PIDFile        string
}

// CheckStatus is the result of verifying a process against a Spec.
type CheckStatus int

const (
	// StatusMatch means the process is live (non-zombie) and matches all guards.
	StatusMatch CheckStatus = iota
	// StatusGone means the PID is invalid, absent from /proc, or already a zombie.
	StatusGone
	// StatusMismatch means a live process exists at PID but failed identity checks.
	StatusMismatch
)

// TerminateResult is the outcome of a guarded Terminate call.
type TerminateResult string

const (
	ResultGone     TerminateResult = "GONE"
	ResultTermed   TerminateResult = "TERMED"
	ResultKilled   TerminateResult = "KILLED"
	ResultMismatch TerminateResult = "UNVERIFIED"
)

func resolveProcRoot(procRoot string) string {
	if procRoot == "" {
		return DefaultProcRoot
	}
	return procRoot
}

// ReadStat reads and parses state, pgrp, and starttime from <procRoot>/<pid>/stat.
// It handles comm values containing spaces or parentheses by splitting after the last ')'.
func ReadStat(procRoot string, pid int) (Stat, error) {
	if pid <= 0 {
		return Stat{}, os.ErrNotExist
	}
	p := filepath.Join(resolveProcRoot(procRoot), strconv.Itoa(pid), "stat")
	raw, err := os.ReadFile(p)
	if err != nil {
		return Stat{}, err
	}
	return ParseStat(string(raw))
}

// ParseStat parses a raw /proc/<pid>/stat line into a Stat struct.
func ParseStat(raw string) (Stat, error) {
	idx := strings.LastIndexByte(raw, ')')
	if idx < 0 || idx+1 >= len(raw) {
		return Stat{}, fmt.Errorf("procguard: malformed stat line")
	}
	fields := strings.Fields(raw[idx+1:])
	// After ") ", fields[0]=state (field 3), fields[2]=pgrp (field 5), fields[19]=starttime (field 22).
	if len(fields) < 20 || len(fields[0]) == 0 {
		return Stat{}, fmt.Errorf("procguard: truncated stat fields (%d)", len(fields))
	}
	pgrp, err := strconv.Atoi(fields[2])
	if err != nil {
		return Stat{}, fmt.Errorf("procguard: invalid pgrp %q: %w", fields[2], err)
	}
	if fields[19] == "" {
		return Stat{}, fmt.Errorf("procguard: empty starttime")
	}
	return Stat{
		State:     fields[0][0],
		PGRP:      pgrp,
		Starttime: fields[19],
	}, nil
}

// ReadCmdline reads <procRoot>/<pid>/cmdline and replaces NUL bytes with spaces.
func ReadCmdline(procRoot string, pid int) (string, error) {
	if pid <= 0 {
		return "", os.ErrNotExist
	}
	p := filepath.Join(resolveProcRoot(procRoot), strconv.Itoa(pid), "cmdline")
	raw, err := os.ReadFile(p)
	if err != nil {
		return "", err
	}
	return strings.ReplaceAll(string(raw), "\x00", " "), nil
}

// Verify checks whether the process described by spec is live (non-zombie)
// and matches all configured identity guards. Any missing/empty required guard
// fails closed with StatusMismatch.
func Verify(procRoot string, spec Spec) CheckStatus {
	if spec.PID <= 0 {
		return StatusGone
	}
	if spec.PIDFile != "" {
		raw, err := os.ReadFile(spec.PIDFile)
		if err != nil {
			return StatusMismatch
		}
		if strings.TrimSpace(string(raw)) != strconv.Itoa(spec.PID) {
			return StatusMismatch
		}
	}
	st, err := ReadStat(procRoot, spec.PID)
	if err != nil {
		return StatusGone
	}
	if st.State == 'Z' {
		return StatusGone
	}
	if spec.Starttime == "" || st.Starttime != spec.Starttime {
		return StatusMismatch
	}
	if spec.ProcessGroup {
		if spec.PGID <= 0 || st.PGRP != spec.PGID {
			return StatusMismatch
		}
	}
	if spec.RequireCmdline || spec.CmdlineMatch != "" {
		if spec.CmdlineMatch == "" {
			return StatusMismatch
		}
		cmd, err := ReadCmdline(procRoot, spec.PID)
		if err != nil || !strings.Contains(cmd, spec.CmdlineMatch) {
			return StatusMismatch
		}
	}
	return StatusMatch
}

// KillFunc sends a signal to pid (negative for process group).
type KillFunc func(pid int, sig syscall.Signal) error

// Terminate verifies the target process with Verify and, if matched, sends
// SIGTERM (to -PGID when spec.ProcessGroup is set, falling back to PID),
// waits up to termGrace polling /proc/<pid>/stat every 50ms, re-verifies
// identity before sending SIGKILL, and returns the outcome.
func Terminate(procRoot string, spec Spec, termGrace time.Duration, killFn KillFunc) TerminateResult {
	if killFn == nil {
		killFn = syscall.Kill
	}
	if termGrace <= 0 {
		termGrace = DefaultTermGrace
	}
	switch Verify(procRoot, spec) {
	case StatusGone:
		return ResultGone
	case StatusMismatch:
		return ResultMismatch
	}

	sendSig := func(sig syscall.Signal) {
		if spec.ProcessGroup && spec.PGID > 0 {
			if err := killFn(-spec.PGID, sig); err != nil && !errors.Is(err, syscall.ESRCH) {
				_ = killFn(spec.PID, sig)
			}
			return
		}
		_ = killFn(spec.PID, sig)
	}

	sendSig(syscall.SIGTERM)

	deadline := time.Now().Add(termGrace)
	for {
		st, err := ReadStat(procRoot, spec.PID)
		if err != nil || st.State == 'Z' {
			return ResultTermed
		}
		if !time.Now().Before(deadline) {
			break
		}
		rem := time.Until(deadline)
		if rem > 50*time.Millisecond {
			rem = 50 * time.Millisecond
		}
		time.Sleep(rem)
	}

	// Re-verify before SIGKILL to guard against PID reuse during the grace window.
	switch Verify(procRoot, spec) {
	case StatusGone:
		return ResultTermed
	case StatusMismatch:
		return ResultMismatch
	}

	sendSig(syscall.SIGKILL)
	time.Sleep(50 * time.Millisecond)
	return ResultKilled
}
