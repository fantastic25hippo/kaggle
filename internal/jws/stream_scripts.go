package jws

import (
	"encoding/base64"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"
)

const (
	detachedPIDMarker  = "KGRUN_PID:"
	detachedStatMarker = "KGRUN_STAT:"
	detachedKillMarker = "KGRUN_KILL:"
)

func detachedLaunchScript(job *detachedJob, script string, remoteTimeout time.Duration) string {
	encoded := base64.StdEncoding.EncodeToString([]byte(script))
	dir := shellQuotePath(job.dir)
	return fmt.Sprintf(`mkdir -p %[1]s
printf %%s '%[2]s' | base64 -d > %[1]s/job.sh
rm -f %[1]s/job.log %[1]s/job.rc %[1]s/job.rc.tmp %[1]s/job.pid
setsid bash -c 'timeout --foreground --kill-after=10s %[3]s bash %[1]s/job.sh >> %[1]s/job.log 2>&1; echo $? > %[1]s/job.rc.tmp; mv %[1]s/job.rc.tmp %[1]s/job.rc' >/dev/null 2>&1 &
pid=$!
echo $pid > %[1]s/job.pid
printf 'KGRUN_PID:%%s\n' "$pid"
if [ -r "/proc/$pid/stat" ]; then
  printf 'KGRUN_STAT:%%s\n' "$(cat "/proc/$pid/stat" 2>/dev/null || true)"
fi
`, dir, encoded, remoteTimeoutString(remoteTimeout))
}

func detachedPollScript(dir string) string {
	q := shellQuotePath(dir)
	return fmt.Sprintf(`if [ -f %[1]s/job.rc ]; then printf 'KGRUN_RC:%%s\n' "$(cat %[1]s/job.rc)"; fi
if [ -f %[1]s/job.log ]; then printf 'KGRUN_SIZE:%%s\n' "$(wc -c < %[1]s/job.log | tr -d ' ')"; else printf 'KGRUN_SIZE:0\n'; fi
`, q)
}

func detachedChunkScript(dir string, offset int64, chunkBytes int) string {
	return fmt.Sprintf("tail -c +%d %s/job.log | head -c %d | base64 -w 0 | tr '+/' '-_'",
		offset+1, shellQuotePath(dir), chunkBytes)
}

// detachedKillScript collapses pidfile + /proc/<pid>/stat verification,
// PGID TERM, VM-local TermGrace polling, re-verification, and conditional
// PGID KILL into 1 atomic remote bash script.
func detachedKillScript(job *detachedJob) string {
	steps := int((job.termGrace + 24*time.Millisecond) / (25 * time.Millisecond))
	if steps < 1 {
		steps = 1
	}
	return fmt.Sprintf(`verify_proc() {
  pidfile_pid=$(cat %[1]s/job.pid 2>/dev/null | tr -d '[:space:]')
  if [ "$pidfile_pid" != "%[2]d" ]; then
    printf 'KGRUN_KILL:PID_MISMATCH\n'
    return 1
  fi
  if [ ! -r "/proc/%[2]d/stat" ]; then
    printf 'KGRUN_KILL:GONE\n'
    return 2
  fi
  stat_line=$(cat "/proc/%[2]d/stat" 2>/dev/null || true)
  if [ -z "$stat_line" ]; then
    printf 'KGRUN_KILL:GONE\n'
    return 2
  fi
  rest=${stat_line##*) }
  read -r -a f <<< "$rest"
  pgrp="${f[2]}"
  st="${f[19]}"
  if [ "$st" != "%[3]d" ]; then
    printf 'KGRUN_KILL:START_MISMATCH\n'
    return 3
  fi
  if [ "$pgrp" != "%[2]d" ]; then
    printf 'KGRUN_KILL:PGRP_MISMATCH:%%s\n' "$pgrp"
    return 4
  fi
  return 0
}
verify_proc || exit 0
kill -TERM -%[2]d 2>/dev/null || true
printf 'KGRUN_KILL:TERMED\n'
i=0
while [ "$i" -lt %[4]d ]; do
  if [ ! -e "/proc/%[2]d/stat" ]; then
    printf 'KGRUN_KILL:EXITED\n'
    exit 0
  fi
  sleep 0.025
  i=$((i + 1))
done
verify_proc || exit 0
kill -KILL -%[2]d 2>/dev/null || true
printf 'KGRUN_KILL:KILLED\n'
`, shellQuotePath(job.dir), job.pid, job.expectedStart, steps)
}

// shellQuotePath single-quotes a validated remote path (no embedded quotes
// possible: RemoteDir is operator config, job ids are charset-validated).
func shellQuotePath(p string) string {
	return "'" + strings.ReplaceAll(p, "'", `'\''`) + "'"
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

func parseLaunchOutput(out string) (pid int, start uint64, haveStart bool, ok bool) {
	for _, line := range strings.Split(out, "\n") {
		trimmed := strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(trimmed, detachedPIDMarker):
			if n, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(trimmed, detachedPIDMarker))); err == nil && n > 0 {
				pid, ok = n, true
			}
		case strings.HasPrefix(trimmed, detachedStatMarker):
			raw := strings.TrimSpace(strings.TrimPrefix(trimmed, detachedStatMarker))
			if _, st, err := parseProcStat(raw); err == nil {
				start, haveStart = st, true
			}
		}
	}
	if !ok {
		pid, ok = parseLaunchedPID(out)
	}
	return pid, start, haveStart, ok
}

func parseKillOutput(out string, pid int) error {
	var termed, sawMarker bool
	var lastStatus string
	for _, line := range strings.Split(out, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, detachedKillMarker) {
			continue
		}
		sawMarker = true
		status := strings.TrimPrefix(trimmed, detachedKillMarker)
		if status == "TERMED" {
			termed = true
			continue
		}
		lastStatus = status
	}
	switch {
	case lastStatus == "EXITED" || lastStatus == "KILLED":
		return nil
	case lastStatus == "GONE":
		if termed {
			return nil
		}
		return fmt.Errorf("%w: /proc/%d/stat not readable", errDetachedNoVerifiedKill, pid)
	case lastStatus == "PID_MISMATCH":
		return fmt.Errorf("pidfile pid does not match launched pid %d", pid)
	case lastStatus == "START_MISMATCH":
		return errDetachedNoVerifiedKill
	case strings.HasPrefix(lastStatus, "PGRP_MISMATCH:"):
		pgrp := strings.TrimPrefix(lastStatus, "PGRP_MISMATCH:")
		return fmt.Errorf("%w: pgrp %s != pid %d", errDetachedNoVerifiedKill, pgrp, pid)
	case !sawMarker:
		return errors.New("detached cleanup missing KGRUN_KILL status marker")
	default:
		return fmt.Errorf("unexpected detached cleanup status %q", lastStatus)
	}
}
