package qualify

import (
	"fmt"
	"strconv"
	"strings"
)

const vramSamplerStartScript = `mkdir -p /tmp/kgrun/state
rm -f /tmp/kgrun/state/vram_peak.log /tmp/kgrun/state/vram_peak.pid
nohup bash -c 'while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | paste -sd, - >> /tmp/kgrun/state/vram_peak.log; sleep 1; done' >/dev/null 2>&1 </dev/null &
echo $! > /tmp/kgrun/state/vram_peak.pid`

const vramSamplerStopScript = `pidf=/tmp/kgrun/state/vram_peak.pid
if [ -f "$pidf" ]; then
  pid="$(cat "$pidf" 2>/dev/null || true)"
  if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null && tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q 'vram_peak.log'; then
    kill "$pid" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$pidf"
fi`

const vramSamplerReadScript = `cat /tmp/kgrun/state/vram_peak.log 2>/dev/null || true`

// ParsePeakVRAMPerGPU returns per-GPU maximum MiB from sampler lines
// (comma-separated `nvidia-smi --query-gpu=memory.used` samples).
func ParsePeakVRAMPerGPU(raw string) ([]int, error) {
	var peaks []int
	samples := 0
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		parts := strings.Split(line, ",")
		vals := make([]int, 0, len(parts))
		valid := true
		for _, p := range parts {
			n, err := strconv.Atoi(strings.TrimSpace(p))
			if err != nil || n < 0 {
				valid = false
				break
			}
			vals = append(vals, n)
		}
		if !valid || len(vals) == 0 {
			continue
		}
		if len(peaks) == 0 {
			peaks = make([]int, len(vals))
		} else if len(vals) != len(peaks) {
			continue
		}
		for i, v := range vals {
			if v > peaks[i] {
				peaks[i] = v
			}
		}
		samples++
	}
	if samples == 0 {
		return nil, fmt.Errorf("no valid per-GPU VRAM samples")
	}
	return peaks, nil
}
