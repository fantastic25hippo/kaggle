package qualify

import (
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// Cgroup/VRAM teardown ported from verify_e2e.py read_cgroup /
// cgroup_oom_ok / gpu_teardown_check (split from telemetry.go).

// CgroupOOMOK mirrors cgroup_oom_ok.
func CgroupOOMOK(cgroup map[string]any, allowNoGPU bool) bool {
	if truthy(cgroup["available"]) {
		f := Fnum(cgroup["oom_kill"])
		return f != nil && *f == 0
	}
	return allowNoGPU
}

func truthy(v any) bool {
	if b, ok := v.(bool); ok {
		return b
	}
	return v != nil
}

// GPUState mirrors the GpuMonitor fields gpu_teardown_check reads.
type GPUState struct {
	Available bool
	PeakMiB   map[int]float64
	Samples   int
}

// GPUTeardownCheck mirrors gpu_teardown_check. post maps GPU index to
// used MiB (the python rows' used_mib; totals are not needed here).
func GPUTeardownCheck(gpu GPUState, post map[int]float64, allowNoGPU bool) map[string]any {
	peakStr := map[string]any{}
	for k, v := range gpu.PeakMiB {
		peakStr[strconv.Itoa(k)] = v
	}
	if !gpu.Available || len(post) == 0 {
		errTxt := "no GPU telemetry"
		if !gpu.Available {
			errTxt = "nvidia-smi unavailable"
		}
		return map[string]any{
			"available": gpu.Available, "peak_mib": peakStr, "samples": gpu.Samples,
			"post_teardown_mib": map[string]any{}, "hard_bar_mib": LocalBarMiB,
			"within_hard_bar": false, "at_target_0_0": false,
			"pass": allowNoGPU && !gpu.Available, "error": errTxt,
		}
	}
	postStr := map[string]any{}
	peak := map[string]any{}
	within := true
	atTarget := true
	for idx, used := range post {
		postStr[strconv.Itoa(idx)] = used
		p := math.Max(gpu.PeakMiB[idx], used)
		peak[strconv.Itoa(idx)] = p
		if used > LocalBarMiB {
			within = false
		}
		if used != 0 {
			atTarget = false
		}
	}
	if len(post) == 0 {
		within = false
		atTarget = false
	}
	return map[string]any{
		"available": true, "peak_mib": peak, "samples": gpu.Samples,
		"post_teardown_mib": postStr, "hard_bar_mib": LocalBarMiB,
		"within_hard_bar": within, "at_target_0_0": atTarget, "pass": within,
	}
}

// ReadCgroup mirrors read_cgroup for a cgroup-v2 dir ("" = /sys/fs/cgroup).
func ReadCgroup(dir string) map[string]any {
	base := dir
	if base == "" {
		base = "/sys/fs/cgroup"
	}
	out := map[string]any{
		"available": false, "memory_current": nil, "memory_peak": nil,
		"memory_max": nil, "events": map[string]any{}, "oom_kill": nil, "path": base,
	}
	readInt := func(name string) any {
		raw, err := os.ReadFile(filepath.Join(base, name))
		if err != nil {
			return nil
		}
		txt := strings.TrimSpace(string(raw))
		if txt == "max" {
			return nil
		}
		n, err := strconv.ParseInt(txt, 10, 64)
		if err != nil {
			return nil
		}
		return n
	}
	for key, fname := range map[string]string{"memory_current": "memory.current", "memory_peak": "memory.peak", "memory_max": "memory.max"} {
		v := readInt(fname)
		out[key] = v
		if v != nil {
			out["available"] = true
		}
	}
	if raw, err := os.ReadFile(filepath.Join(base, "memory.stat")); err == nil {
		stats := map[string]any{}
		sc := strings.Split(string(raw), "\n")
		for _, line := range sc {
			parts := strings.Fields(line)
			if len(parts) == 2 {
				if n, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
					stats[parts[0]] = n
				}
			}
		}
		for _, k := range []string{"anon", "file"} {
			if v, ok := stats[k]; ok {
				out[k] = v
			}
		}
		out["memory_stat"] = stats
		if len(stats) > 0 {
			out["available"] = true
		}
	}
	if raw, err := os.ReadFile(filepath.Join(base, "memory.events")); err == nil {
		events := map[string]any{}
		for _, line := range strings.Split(string(raw), "\n") {
			parts := strings.Fields(line)
			if len(parts) == 2 {
				if n, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
					events[parts[0]] = n
				}
			}
		}
		out["events"] = events
		if v, ok := events["oom_kill"]; ok {
			out["oom_kill"] = v
		} else {
			out["oom_kill"] = int64(0)
		}
		out["available"] = true
	}
	return out
}

// ParseProcIORchar mirrors parse_proc_io_rchar.
func ParseProcIORchar(text string) *int64 {
	for _, line := range strings.Split(text, "\n") {
		if strings.HasPrefix(line, "rchar:") {
			parts := strings.SplitN(line, ":", 2)
			if len(parts) != 2 {
				return nil
			}
			n, err := strconv.ParseInt(strings.TrimSpace(parts[1]), 10, 64)
			if err != nil {
				return nil
			}
			return &n
		}
	}
	return nil
}

// ReadProcRchar mirrors _read_proc_rchar.
func ReadProcRchar(pid int64) *int64 {
	if pid == 0 {
		return nil
	}
	raw, err := os.ReadFile(filepath.Join("/proc", strconv.FormatInt(pid, 10), "io"))
	if err != nil {
		return nil
	}
	return ParseProcIORchar(string(raw))
}

// OpenGGUFFDsFromTargets mirrors open_gguf_fds_from_targets.
func OpenGGUFFDsFromTargets(targets []string) []string {
	out := []string{}
	for _, t := range targets {
		if strings.Contains(t, ".gguf") {
			out = append(out, t)
		}
	}
	return out
}

// ReadProcFDTargets mirrors read_proc_fd_targets (nil on any error).
func ReadProcFDTargets(pid int64) []string {
	if pid == 0 {
		return nil
	}
	fdDir := filepath.Join("/proc", strconv.FormatInt(pid, 10), "fd")
	entries, err := os.ReadDir(fdDir)
	if err != nil {
		return nil
	}
	out := make([]string, 0, len(entries))
	for _, e := range entries {
		target, err := os.Readlink(filepath.Join(fdDir, e.Name()))
		if err != nil {
			return nil
		}
		out = append(out, target)
	}
	return out
}

// GGUFfdIsClosed mirrors gguf_fd_is_closed (false when targets unreadable).
func GGUFfdIsClosed(pid int64) bool {
	targets := ReadProcFDTargets(pid)
	if targets == nil {
		return false
	}
	return len(OpenGGUFFDsFromTargets(targets)) == 0
}
