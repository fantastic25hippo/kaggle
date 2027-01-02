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
vmbin=$(ls /tmp/kgrun/bin/kgrun-vm-* 2>/dev/null | head -n1)
if [ -n "$vmbin" ] && [ -x "$vmbin" ]; then
  st=$("$vmbin" proc-guard starttime "$pid" 2>/dev/null || true)
else
  st=$(sed 's/.*) //' "/proc/$pid/stat" 2>/dev/null | awk '{print $20}')
fi
printf 'KGRUN_PID:%%s\n' "$pid"
if [ -n "$st" ]; then printf 'KGRUN_START:%%s\n' "$st"; fi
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
	graceMS := max(int(termGrace/time.Millisecond), 50)
	ticks := max((graceMS+49)/50, 1)
	return fmt.Sprintf(`pid=%d
want_st=%d
pidfile=%s/job.pid
vmbin=$(ls /tmp/kgrun/bin/kgrun-vm-* 2>/dev/null | head -n1)
if [ -n "$vmbin" ] && [ -x "$vmbin" ]; then
  exec "$vmbin" proc-guard kill --pid "$pid" --pgid "$pid" --starttime "$want_st" --pidfile "$pidfile" --group --term-grace %dms
fi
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
`, pid, wantStart, shellquote.Quote(dir), graceMS, ticks)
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
