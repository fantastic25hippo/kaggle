package main

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// cgroup + /proc readers ported from verify_e2e.py read_cgroup and
// the /proc/<pid>/{io,fd} teardown probes (paths injectable).

// ---- cgroup (port of read_cgroup, paths injectable) ----

type cgroupResult struct {
	Available     bool             `json:"available"`
	Path          string           `json:"path"`
	MemoryCurrent *int64           `json:"memory_current"`
	MemoryPeak    *int64           `json:"memory_peak"`
	MemoryMax     *int64           `json:"memory_max"`
	Anon          *int64           `json:"anon"`
	File          *int64           `json:"file"`
	MemoryStat    map[string]int64 `json:"memory_stat,omitempty"`
	Events        map[string]int64 `json:"events"`
	OOMKill       *int64           `json:"oom_kill"`
}

func resolveCgroupDir(root, procSelfCgroup string) string {
	if fileExists(filepath.Join(root, "memory.current")) || fileExists(filepath.Join(root, "memory.events")) {
		return root
	}
	if data, err := os.ReadFile(procSelfCgroup); err == nil { //nolint:gosec // reads /proc/self/cgroup or test fixture path
		for _, line := range strings.Split(string(data), "\n") {
			parts := strings.SplitN(line, ":", 3)
			if len(parts) == 3 && parts[0] == "0" {
				cur := filepath.Join(root, strings.TrimPrefix(strings.TrimSpace(parts[2]), "/"))
				for {
					if fileExists(filepath.Join(cur, "memory.current")) || fileExists(filepath.Join(cur, "memory.events")) {
						return cur
					}
					parent := filepath.Dir(cur)
					if cur == root || parent == cur {
						break
					}
					cur = parent
				}
			}
		}
	}
	return root
}

func fileExists(p string) bool {
	_, err := os.Stat(p) //nolint:gosec // probes cgroupfs file path
	return err == nil
}

func readCgroupFile(p string) *int64 {
	data, err := os.ReadFile(p) //nolint:gosec // reads cgroupfs memory counter file
	if err != nil {
		return nil
	}
	txt := strings.TrimSpace(string(data))
	if txt == "max" {
		return nil
	}
	n, err := strconv.ParseInt(txt, 10, 64)
	if err != nil {
		return nil
	}
	return &n
}

func readCgroup(root, procSelfCgroup string) cgroupResult {
	base := resolveCgroupDir(root, procSelfCgroup)
	out := cgroupResult{Path: base, Events: map[string]int64{}}
	out.MemoryCurrent = readCgroupFile(filepath.Join(base, "memory.current"))
	out.MemoryPeak = readCgroupFile(filepath.Join(base, "memory.peak"))
	out.MemoryMax = readCgroupFile(filepath.Join(base, "memory.max"))
	if out.MemoryCurrent != nil || out.MemoryPeak != nil || out.MemoryMax != nil {
		out.Available = true
	}
	if stats := readKVFile(filepath.Join(base, "memory.stat")); stats != nil {
		out.MemoryStat = stats
		if v, ok := stats["anon"]; ok {
			vv := v
			out.Anon = &vv
		}
		if v, ok := stats["file"]; ok {
			vv := v
			out.File = &vv
		}
		if len(stats) > 0 {
			out.Available = true
		}
	}
	if events := readKVFile(filepath.Join(base, "memory.events")); events != nil {
		out.Events = events
		if v, ok := events["oom_kill"]; ok {
			vv := v
			out.OOMKill = &vv
		} else {
			z := int64(0)
			out.OOMKill = &z
		}
		out.Available = true
	}
	return out
}

func readKVFile(p string) map[string]int64 {
	data, err := os.ReadFile(p) //nolint:gosec // reads cgroupfs key-value stats file
	if err != nil {
		return nil
	}
	out := map[string]int64{}
	for _, line := range strings.Split(string(data), "\n") {
		f := strings.Fields(line)
		if len(f) == 2 {
			if n, err := strconv.ParseInt(f[1], 10, 64); err == nil && n >= 0 {
				// /proc/<pid>/io uses "rchar: 12345"; cgroup uses "anon 1024".
				out[strings.TrimSuffix(f[0], ":")] = n
			}
		}
	}
	return out
}

// ---- /proc/<pid>/{io,fd} ----

type procIOResult struct {
	Rchar               int64 `json:"rchar"`
	Wchar               int64 `json:"wchar"`
	Syscr               int64 `json:"syscr"`
	Syscw               int64 `json:"syscw"`
	ReadBytes           int64 `json:"read_bytes"`
	WriteBytes          int64 `json:"write_bytes"`
	CancelledWriteBytes int64 `json:"cancelled_write_bytes"`
}

func readProcIO(procRoot string, pid int) procIOResult {
	var out procIOResult
	if pid <= 0 {
		return out
	}
	kv := readKVFile(filepath.Join(procRoot, strconv.Itoa(pid), "io"))
	if kv == nil {
		return out
	}
	out.Rchar = kv["rchar"]
	out.Wchar = kv["wchar"]
	out.Syscr = kv["syscr"]
	out.Syscw = kv["syscw"]
	out.ReadBytes = kv["read_bytes"]
	out.WriteBytes = kv["write_bytes"]
	out.CancelledWriteBytes = kv["cancelled_write_bytes"]
	return out
}

func ggufFdsOpen(procRoot string, pid int) (int, error) {
	if pid <= 0 {
		return 0, fmt.Errorf("invalid pid %d", pid)
	}
	fds, err := os.ReadDir(filepath.Join(procRoot, strconv.Itoa(pid), "fd"))
	if err != nil {
		return 0, err
	}
	count := 0
	for _, fd := range fds {
		target, err := os.Readlink(filepath.Join(procRoot, strconv.Itoa(pid), "fd", fd.Name()))
		if err == nil && strings.Contains(target, ".gguf") {
			count++
		}
	}
	return count, nil
}
