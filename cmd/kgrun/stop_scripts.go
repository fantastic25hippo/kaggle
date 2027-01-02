package main

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

// stopBootReadPython extracts boot.json fields safely (base64-encoding strings
// so special chars in cmdline_match are never shell-evaluated). Kept strictly
// <= 25 lines for TestRepoHygiene.
const stopBootReadPython = `import base64, json
try:
 d = json.load(open("/tmp/kgrun/state/boot.json"))
except Exception:
 d = {}
s = lambda k: str(d.get(k, "") or "")
b = lambda v: base64.b64encode(v.encode()).decode()
print(f'{int(d.get("pid") or 0)}|{int(d.get("pgid") or 0)}|{b(s("pid_starttime"))}|{b(s("cmdline_match"))}|{int(d.get("dmon_pid") or 0)}|{b(s("dmon_starttime"))}|{b(s("dmon_cmdline_match"))}')`

func stopSectionPrefix(nonce string) string {
	return "__KGRUN_STOP_" + nonce + "_"
}

func statusSectionPrefix(nonce string) string {
	return "__KGRUN_STATUS_" + nonce + "_"
}

// stopAtomicScript collapses boot.json read, pid_starttime + cmdline_match
// verification, engine + dmon kill, dmon.pid cleanup, and local VM-side
// nvidia-smi VRAM polling into 1 atomic remote script. Verification is
// fail-closed (mirroring detachedKillScript): a live pid with empty or
// mismatched pid_starttime/cmdline_match, or a process-group kill whose
// recorded pgid does not match /proc/<pid>/stat pgrp, refuses (STOP_EC 3)
// instead of killing blind.
func stopAtomicScript(opts stopOptions, nonce string) string {
	pfx := stopSectionPrefix(nonce)
	pyEOF := "__KGRUN_BOOTPY_" + nonce + "__"
	steps := int((opts.vramTimeout + stopVRAMPollInterval - 1) / stopVRAMPollInterval)
	if steps < 1 {
		steps = 1
	}
	allowEmpty := 0
	if opts.allowEmptyVRAM {
		allowEmpty = 1
	}
	return fmt.Sprintf(`pid=0; pgid=0; want_st=""; want_cmd=""; dpid=0; dst=""; dcmd=""
if [ -r /tmp/kgrun/state/boot.json ]; then
  boot_fields=$(python3 - <<'%[1]s' 2>/dev/null || true
%[2]s
%[1]s
)
  if [ -n "$boot_fields" ]; then
    IFS='|' read -r pid pgid st_b64 cmd_b64 dpid dst_b64 dcmd_b64 <<EOF
$boot_fields
EOF
    want_st=$(printf '%%s' "$st_b64" | base64 -d 2>/dev/null || true)
    want_cmd=$(printf '%%s' "$cmd_b64" | base64 -d 2>/dev/null || true)
    dst=$(printf '%%s' "$dst_b64" | base64 -d 2>/dev/null || true)
    dcmd=$(printf '%%s' "$dcmd_b64" | base64 -d 2>/dev/null || true)
  fi
fi
check_and_kill() {
  kpid="$1"; kpgid="$2"; kwant_st="$3"; kwant_cmd="$4"; kis_grp="$5"
  [ -n "$kpid" ] && [ "$kpid" -gt 0 ] 2>/dev/null || return 2
  [ -r "/proc/$kpid/stat" ] || return 2
  [ -n "$kwant_st" ] || return 3
  [ -n "$kwant_cmd" ] || return 3
  cur_st=$(sed 's/.*) //' "/proc/$kpid/stat" 2>/dev/null | awk '{print $20}')
  cur_pgrp=$(sed 's/.*) //' "/proc/$kpid/stat" 2>/dev/null | awk '{print $3}')
  cur_cmd=$(tr '\0' ' ' < "/proc/$kpid/cmdline" 2>/dev/null || true)
  [ "$cur_st" = "$kwant_st" ] || return 3
  if [ "$kis_grp" = "1" ]; then
    [ -n "$kpgid" ] && [ "$kpgid" -gt 0 ] 2>/dev/null || return 3
    [ "$cur_pgrp" = "$kpgid" ] || return 3
  fi
  printf '%%s' "$cur_cmd" | grep -qF -- "$kwant_cmd" || return 3
  if [ "$kis_grp" = "1" ] && [ -n "$kpgid" ] && [ "$kpgid" -gt 0 ] 2>/dev/null; then
    kill -TERM -"$kpgid" 2>/dev/null || kill -TERM "$kpid" 2>/dev/null || true
  else
    kill -TERM "$kpid" 2>/dev/null || true
  fi
  return 0
}
pid_absent=0
if [ "$pid" -le 0 ] 2>/dev/null && [ "$dpid" -le 0 ] 2>/dev/null; then
  pid_absent=1
  ec_e=2
  ec_d=2
else
  check_and_kill "$pid" "$pgid" "$want_st" "$want_cmd" 1; ec_e=$?
  check_and_kill "$dpid" 0 "$dst" "$dcmd" 0; ec_d=$?
  if [ "$ec_e" = "0" ] || [ "$ec_d" = "0" ]; then
    w=0
    while [ "$w" -lt 20 ]; do
      alive=0
      if [ "$ec_e" = "0" ] && kill -0 "$pid" 2>/dev/null; then alive=1; fi
      if [ "$ec_d" = "0" ] && kill -0 "$dpid" 2>/dev/null; then alive=1; fi
      if [ "$alive" = "0" ]; then break; fi
      w=$((w + 1))
      sleep 0.05
    done
    if [ "$ec_e" = "0" ] && kill -0 "$pid" 2>/dev/null; then
      kill -KILL -"$pgid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
    if [ "$ec_d" = "0" ] && kill -0 "$dpid" 2>/dev/null; then
      kill -KILL "$dpid" 2>/dev/null || true
    fi
  fi
  rm -f /tmp/kgrun/state/dmon.pid 2>/dev/null || true
  if [ "$ec_e" = "2" ] && [ "$ec_d" = "2" ]; then pid_absent=1; fi
fi
printf 'STOP_EC:%%d:%%d\n' "$ec_e" "$ec_d"
vram_ok() {
  raw="$1"
  cnt=0
  while IFS= read -r line; do
    val=$(printf '%%s' "$line" | tr -d '[:space:]')
    case "$val" in
      ''|*[!0-9]*) continue ;;
    esac
    cnt=$((cnt + 1))
    if [ "$val" -gt %[3]d ]; then return 1; fi
  done <<EOF
$raw
EOF
  if [ "$cnt" -gt 0 ]; then return 0; fi
  [ "%[4]d" = "1" ]
}
vram_out=""
if [ "$pid_absent" = "1" ]; then
  vram_out=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true)
else
  i=0
  while [ "$i" -lt %[5]d ]; do
    vram_out=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null || true)
    if vram_ok "$vram_out"; then break; fi
    i=$((i + 1))
    if [ "$i" -lt %[5]d ]; then sleep 0.05; fi
  done
fi
printf '%[6]sVRAM_BEGIN\n%%s\n%[6]sVRAM_END\n' "$vram_out"
hrc=0
hcode=$(curl -sS --max-time 2 -o /dev/null -w '%%{http_code}' http://127.0.0.1:8080/health 2>/dev/null) || hrc=$?
printf '%[6]sHEALTH:%%s:%%s\n' "$hrc" "$hcode"
`, pyEOF, stopBootReadPython, opts.baselineMiB, allowEmpty, steps, pfx)
}

func parseStopAtomicHealth(stdout, nonce string) (known, down bool) {
	pfx := stopSectionPrefix(nonce) + "HEALTH:"
	for _, line := range strings.Split(stdout, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, pfx) {
			continue
		}
		parts := strings.Split(strings.TrimPrefix(trimmed, pfx), ":")
		if len(parts) != 2 {
			continue
		}
		rc, code := strings.TrimSpace(parts[0]), strings.TrimSpace(parts[1])
		switch {
		case rc == "7":
			// curl CURLE_COULDNT_CONNECT (connection refused): loopback engine is down.
			return true, true
		case rc == "0" && len(code) == 3:
			return true, code != "200"
		default:
			// Timeout (rc=28), missing curl (rc=127), or unexpected error: fail closed
			// and let caller verify remotely via checkHealthDown.
			return false, false
		}
	}
	return false, false
}

func parseStopAtomicOutput(stdout, nonce string, opts stopOptions) (killedEngine, killedDmon, refusedMismatch, pidAbsent bool, vram []int, vramOK bool) {
	sawEC := false
	for _, line := range strings.Split(stdout, "\n") {
		trimmed := strings.TrimSpace(line)
		if !strings.HasPrefix(trimmed, "STOP_EC:") {
			continue
		}
		parts := strings.Split(strings.TrimPrefix(trimmed, "STOP_EC:"), ":")
		if len(parts) != 2 {
			continue
		}
		sawEC = true
		killedEngine = killedEngine || parts[0] == "0"
		killedDmon = killedDmon || parts[1] == "0"
		refusedMismatch = refusedMismatch || parts[0] == "3" || parts[1] == "3"
		if parts[0] == "2" && parts[1] == "2" {
			pidAbsent = true
		}
	}
	if !sawEC {
		pidAbsent = true
	}
	pfx := stopSectionPrefix(nonce)
	vramBlock := jws.ExtractDelimitedBlock(stdout, pfx+"VRAM_BEGIN", pfx+"VRAM_END")
	vram = parseVRAMLines(vramBlock)
	allLow := len(vram) > 0
	for _, m := range vram {
		if m > opts.baselineMiB {
			allLow = false
			break
		}
	}
	vramOK = allLow || (opts.allowEmptyVRAM && len(vram) == 0)
	return killedEngine, killedDmon, refusedMismatch, pidAbsent, vram, vramOK
}

func statusAtomicScript(nonce string) string {
	pfx := statusSectionPrefix(nonce)
	return fmt.Sprintf(`printf '%[1]sBOOT_BEGIN\n'
cat /tmp/kgrun/state/boot.json 2>/dev/null || true
printf '\n%[1]sBOOT_END\n%[1]sGPU_BEGIN\n'
cat /tmp/kgrun/state/gpu.json 2>/dev/null || true
printf '\n%[1]sGPU_END\n'
`, pfx)
}

func parseStatusAtomicOutput(stdout, nonce string) (boot, gpu json.RawMessage) {
	pfx := statusSectionPrefix(nonce)
	if raw := strings.TrimSpace(jws.ExtractDelimitedBlock(stdout, pfx+"BOOT_BEGIN", pfx+"BOOT_END")); raw != "" && json.Valid([]byte(raw)) {
		boot = json.RawMessage(raw)
	}
	if raw := strings.TrimSpace(jws.ExtractDelimitedBlock(stdout, pfx+"GPU_BEGIN", pfx+"GPU_END")); raw != "" && json.Valid([]byte(raw)) {
		gpu = json.RawMessage(raw)
	}
	return boot, gpu
}

func fetchRemoteStatus(ctx context.Context, jc *jws.Client, kid string, timeout time.Duration) (boot, gpu json.RawMessage) {
	nonce := jws.ScriptNonce()
	res, err := jc.ExecShell(ctx, kid, statusAtomicScript(nonce), timeout)
	if err != nil || res == nil {
		return nil, nil
	}
	return parseStatusAtomicOutput(res.Stdout, nonce)
}
