package jws

import (
	"encoding/base64"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

const (
	detachedPIDMarker   = "KGRUN_PID:"
	detachedStartMarker = "KGRUN_START:"
	detachedKillMarker  = "KGRUN_KILL:"
	tailErrMarker       = "KGRUN_ERR:"
	tailDataMarker      = "KGRUN_DATA:"
)

func detachedLaunchScript(job *detachedJob, script string, remoteTimeout time.Duration) string {
	encoded := base64.StdEncoding.EncodeToString([]byte(script))
	dir := shellquote.Quote(job.dir)
	return fmt.Sprintf(`mkdir -p %[1]s
printf %%s '%[2]s' | base64 -d > %[1]s/job.sh
rm -f %[1]s/job.log %[1]s/job.rc %[1]s/job.rc.tmp %[1]s/job.pid
setsid bash -c 'trap : TERM; timeout --foreground --kill-after=10s %[3]s bash "$1/job.sh" >> "$1/job.log" 2>&1; echo $? > "$1/job.rc.tmp"; mv "$1/job.rc.tmp" "$1/job.rc"' _ %[1]s >/dev/null 2>&1 &
pid=$!
echo $pid > %[1]s/job.pid
st=$(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null | awk '{print $20}')
printf 'KGRUN_PID:%%s\n' "$pid"
if [ -n "$st" ]; then printf 'KGRUN_START:%%s\n' "$st"; fi
`, dir, encoded, remoteTimeoutString(remoteTimeout))
}

// tailPollScript builds a single combined remote script that checks optional
// job.rc, verifies file guards (symlink/missing/non-regular), reads byte size,
// and emits one bounded URL-safe base64 chunk in one ExecShell call.
func tailPollScript(req TailPollRequest) string {
	var b strings.Builder
	if req.RCPath != "" {
		rcq := shellquote.Quote(req.RCPath)
		fmt.Fprintf(&b, "if [ -f %[1]s ]; then printf 'KGRUN_RC:%%s\\n' \"$(cat %[1]s)\"; fi\n", rcq)
	}
	fmt.Fprintf(&b, "f=%s\n", shellquote.Quote(req.Path))
	b.WriteString("if [ -L \"$f\" ]; then echo 'KGRUN_ERR:symlink'; exit 0; fi\n")
	b.WriteString("if [ ! -e \"$f\" ]; then echo 'KGRUN_ERR:missing'; exit 0; fi\n")
	b.WriteString("if [ ! -f \"$f\" ]; then echo 'KGRUN_ERR:nonregular'; exit 0; fi\n")
	b.WriteString("sz=$(wc -c < \"$f\" | tr -d ' ')\n")
	b.WriteString("printf 'KGRUN_SIZE:%s\\n' \"$sz\"\n")
	switch {
	case req.TailLastBytes > 0:
		fmt.Fprintf(&b, "printf 'KGRUN_DATA:'; tail -c %d \"$f\" | base64 -w 0 | tr '+/' '-_'; printf '\\n'\n", req.TailLastBytes)
	case req.ResetOnShrink:
		fmt.Fprintf(&b, "off=%d\nif [ \"$sz\" -lt \"$off\" ]; then off=0; fi\nif [ \"$sz\" -gt \"$off\" ]; then printf 'KGRUN_DATA:'; tail -c +$((off + 1)) \"$f\" | head -c %d | base64 -w 0 | tr '+/' '-_'; printf '\\n'; fi\n", req.Offset, req.ChunkBytes)
	default:
		fmt.Fprintf(&b, "if [ \"$sz\" -gt %d ]; then printf 'KGRUN_DATA:'; tail -c +%d \"$f\" | head -c %d | base64 -w 0 | tr '+/' '-_'; printf '\\n'; fi\n", req.Offset, req.Offset+1, req.ChunkBytes)
	}
	return b.String()
}

func parseTailPollOutput(out, remotePath string) (rc int, rcFound bool, size int64, encoded string, missing bool, err error) {
	size = -1
	var errCode string
	for _, rawLine := range strings.Split(out, "\n") {
		line := strings.TrimSpace(rawLine)
		switch {
		case strings.HasPrefix(line, detachedRCMarker):
			v, verr := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, detachedRCMarker)))
			if verr != nil {
				return 0, false, 0, "", false, fmt.Errorf("bad detached rc marker %q", line)
			}
			rc, rcFound = v, true
		case strings.HasPrefix(line, tailErrMarker):
			errCode = strings.TrimSpace(strings.TrimPrefix(line, tailErrMarker))
		case strings.HasPrefix(line, detachedSizeMarker):
			v, verr := strconv.ParseInt(strings.TrimSpace(strings.TrimPrefix(line, detachedSizeMarker)), 10, 64)
			if verr != nil || v < 0 {
				return 0, false, 0, "", false, fmt.Errorf("bad remote log size marker %q", line)
			}
			size = v
		case strings.HasPrefix(line, tailDataMarker):
			encoded = strings.TrimSpace(strings.TrimPrefix(line, tailDataMarker))
		}
	}
	switch errCode {
	case "symlink":
		return 0, false, 0, "", false, fmt.Errorf("refusing remote symlink log target: %s", remotePath)
	case "nonregular":
		return 0, false, 0, "", false, fmt.Errorf("refusing non-regular remote log target: %s", remotePath)
	case "missing":
		return rc, rcFound, 0, "", true, nil
	case "":
	default:
		return 0, false, 0, "", false, fmt.Errorf("remote log error %q: %s", errCode, remotePath)
	}
	if size < 0 {
		return 0, false, 0, "", false, fmt.Errorf("remote log poll missing %s marker", detachedSizeMarker)
	}
	return rc, rcFound, size, encoded, false, nil
}

func parseLaunchOutput(out string) (pid int, start uint64, haveStart, ok bool) {
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		switch {
		case strings.HasPrefix(line, detachedPIDMarker):
			if n, err := strconv.Atoi(strings.TrimSpace(strings.TrimPrefix(line, detachedPIDMarker))); err == nil && n > 0 {
				pid, ok = n, true
			}
		case strings.HasPrefix(line, detachedStartMarker):
			if v, err := strconv.ParseUint(strings.TrimSpace(strings.TrimPrefix(line, detachedStartMarker)), 10, 64); err == nil {
				start, haveStart = v, true
			}
		}
	}
	if !ok {
		pid, ok = parseLaunchedPID(out)
	}
	return pid, start, haveStart, ok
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

func detachedKillScript(dir string, pid int, wantStart uint64, termGrace time.Duration) string {
	ticks := max((int(termGrace/time.Millisecond)+49)/50, 1)
	return fmt.Sprintf(`pid=%d
want_st=%d
pidfile=%s/job.pid
verify_proc() {
  [ -r "$pidfile" ] || return 3
  pf=$(tr -d '[:space:]' < "$pidfile" 2>/dev/null || true)
  [ "$pf" = "$pid" ] || return 3
  [ -r "/proc/$pid/stat" ] || return 2
  tail=$(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null || true)
  [ -n "$tail" ] || return 2
  st_state=$(printf '%%s\n' "$tail" | awk '{print $1}')
  [ "$st_state" != "Z" ] || return 2
  cur_pgrp=$(printf '%%s\n' "$tail" | awk '{print $3}')
  cur_st=$(printf '%%s\n' "$tail" | awk '{print $20}')
  [ "$cur_st" = "$want_st" ] && [ "$cur_pgrp" = "$pid" ] || return 3
  return 0
}
verify_proc; rc=$?
if [ "$rc" -eq 2 ]; then printf 'KGRUN_KILL:GONE\n'; exit 0; fi
if [ "$rc" -ne 0 ]; then printf 'KGRUN_KILL:UNVERIFIED\n'; exit 0; fi
kill -TERM -"$pid" 2>/dev/null || true
i=0
while [ "$i" -lt %d ]; do
  tail=$(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null || true)
  if [ -z "$tail" ] || [ "$(printf '%%s\n' "$tail" | awk '{print $1}')" = "Z" ]; then
    printf 'KGRUN_KILL:TERMED\n'
    exit 0
  fi
  sleep 0.05
  i=$((i + 1))
done
verify_proc; rc=$?
if [ "$rc" -eq 2 ]; then printf 'KGRUN_KILL:TERMED\n'; exit 0; fi
if [ "$rc" -ne 0 ]; then printf 'KGRUN_KILL:UNVERIFIED\n'; exit 0; fi
kill -KILL -"$pid" 2>/dev/null || true
printf 'KGRUN_KILL:KILLED\n'
`, pid, wantStart, shellquote.Quote(dir), ticks)
}

func parseDetachedKillOutput(out string) error {
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, detachedKillMarker) {
			continue
		}
		switch strings.TrimSpace(strings.TrimPrefix(line, detachedKillMarker)) {
		case "GONE", "TERMED", "KILLED":
			return nil
		case "UNVERIFIED":
			return errDetachedNoVerifiedKill
		}
	}
	return fmt.Errorf("%w: missing kill status marker", errDetachedNoVerifiedKill)
}
