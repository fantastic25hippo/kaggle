package collect

import (
	"encoding/json"
	"slices"
	"strconv"
	"strings"
)

// inlineProbePython is kept strictly <= 40 lines for TestRepoHygiene.
const inlineProbePython = `import ctypes, ctypes.util, json, os, resource, time
res = {"p2p_matrix": [], "rlimit_memlock_bytes": resource.getrlimit(resource.RLIMIT_MEMLOCK)[0], "cuda_pinned_max_mib": 0}
rt = None
for lib in (ctypes.util.find_library("cudart"), "libcudart.so", "libcudart.so.12", "libcudart.so.11.0"):
    try:
        if lib: rt = ctypes.CDLL(lib); break
    except OSError: pass
if rt is not None:
    try:
        n = ctypes.c_int(0)
        if rt.cudaGetDeviceCount(ctypes.byref(n)) == 0 and n.value > 0:
            can = lambda i, j: (c := ctypes.c_int(0), rt.cudaDeviceCanAccessPeer(ctypes.byref(c), i, j) == 0 and bool(c.value))[1]
            res["p2p_matrix"] = [[i == j or can(i, j) for j in range(n.value)] for i in range(n.value)]
    except Exception: pass
    try:
        for mib in (4096, 2048, 1024, 512, 256, 64):
            ptr = ctypes.c_void_p()
            if rt.cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(mib << 20), 0) == 0 and ptr.value:
                rt.cudaFreeHost(ptr); res["cuda_pinned_max_mib"] = mib; break
    except Exception: pass
if os.path.isdir("/kaggle/input"):
    target = next((os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input") for f in fs if os.path.getsize(os.path.join(r, f)) >= 16 << 20), None)
    if target:
        with open(target, "rb") as fh:
            t0 = time.monotonic(); data = fh.read(16 << 20)
            res["input_seq_read_mib_s"] = round((len(data) / 1048576.0) / max(time.monotonic() - t0, 1e-6), 2)
            for label, sz, cnt in [("input_rand_4k_mib_s", 4096, 64), ("input_rand_256k_mib_s", 262144, 16)]:
                t0 = time.monotonic()
                for i in range(cnt):
                    fh.seek((i * 1048576) % ((16 << 20) - sz)); fh.read(sz)
                res[label] = round((sz * cnt / 1048576.0) / max(time.monotonic() - t0, 1e-6), 2)
print(json.dumps(res))`

type probeOutput struct {
	P2PMatrix          [][]bool `json:"p2p_matrix"`
	RLimitMemlockBytes int64    `json:"rlimit_memlock_bytes"`
	CUDAPinnedMaxMiB   int      `json:"cuda_pinned_max_mib"`
	InputSeqReadMiBS   float64  `json:"input_seq_read_mib_s"`
	InputRand4KMiBS    float64  `json:"input_rand_4k_mib_s"`
	InputRand256KMiBS  float64  `json:"input_rand_256k_mib_s"`
}

func ParseProbeOutput(raw string) (*probeOutput, error) {
	lines := strings.Split(strings.TrimSpace(raw), "\n")
	for i := len(lines) - 1; i >= 0; i-- {
		if line := strings.TrimSpace(lines[i]); strings.HasPrefix(line, "{") && strings.HasSuffix(line, "}") {
			var out probeOutput
			err := json.Unmarshal([]byte(line), &out)
			return &out, err
		}
	}
	return &probeOutput{}, nil
}

// ParseCgroupMemory parses cgroup v2/v1, meminfo, vmstat, cpu, df, and proc_stat snapshots into HostInfo.
func ParseCgroupMemory(raw string, h *HostInfo) {
	if h.CgroupMemoryStat == nil {
		h.CgroupMemoryStat = &CgroupMemStat{}
	}
	if h.CgroupMemoryEvents == nil {
		h.CgroupMemoryEvents = map[string]int64{}
	}
	i64Maps := map[string]map[string]*int64{
		"cgroup_stat": {"file": &h.CgroupMemoryStat.File, "cache": &h.CgroupMemoryStat.File, "anon": &h.CgroupMemoryStat.Anon, "rss": &h.CgroupMemoryStat.Anon, "shmem": &h.CgroupMemoryStat.Shmem},
		"vmstat":      {"pgfault": &h.PgFault, "pgmajfault": &h.PgMajFault},
	}
	iMaps := map[string]map[string]*int{
		"meminfo": {"MemTotal:": &h.MemTotalMiB, "MemAvailable:": &h.MemAvailMiB},
		"df":      {"/dev/shm": &h.DevShmMiB, "/tmp": &h.TmpFreeMiB, "/kaggle/working": &h.WorkingFreeMiB},
	}
	section := ""
	for _, line := range strings.Split(raw, "\n") {
		if line = strings.TrimSpace(line); line == "" {
			continue
		}
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			section = strings.Trim(line, "[]")
			continue
		}
		parts := strings.Fields(line)
		var v int64
		var err error
		hasKV := len(parts) >= 2
		if hasKV {
			v, err = strconv.ParseInt(parts[1], 10, 64)
			hasKV = err == nil
		}
		switch section {
		case "cgroup_max":
			if line == "max" {
				h.CgroupMemoryMaxMiB = nil
			} else if b, e := strconv.ParseInt(line, 10, 64); e == nil && b > 0 && b < (1<<50) {
				mib := int(b / (1024 * 1024))
				h.CgroupMemoryMaxMiB = &mib
			}
		case "cgroup_current":
			if b, e := strconv.ParseInt(line, 10, 64); e == nil && b >= 0 {
				h.CgroupMemoryCurrentMiB = int(b / (1024 * 1024))
			}
		case "cgroup_stat", "vmstat":
			if hasKV && len(parts) == 2 && i64Maps[section][parts[0]] != nil {
				*i64Maps[section][parts[0]] = v
			}
		case "cgroup_events":
			if hasKV && len(parts) == 2 {
				h.CgroupMemoryEvents[parts[0]] = v
			}
		case "meminfo", "df":
			if hasKV && iMaps[section][parts[0]] != nil {
				div := int64(1)
				if section == "meminfo" {
					div = 1024
				}
				*iMaps[section][parts[0]] = int(v / div)
			}
		case "cpu_model":
			if h.CPUModel == "" {
				h.CPUModel = line
			}
		case "cpu_cores":
			if n, e := strconv.Atoi(line); e == nil && n > 0 {
				h.CPUCores = n
			}
		case "proc_stat":
			if strings.HasPrefix(line, "cpu ") && len(parts) >= 9 {
				var f [8]float64
				var total float64
				for i := range f {
					f[i], _ = strconv.ParseFloat(parts[i+1], 64)
					total += f[i]
				}
				if total > 0 {
					h.CPUPct = CPUPct{Usr: round2(100 * (f[0] + f[1]) / total), Sys: round2(100 * (f[2] + f[5] + f[6]) / total), IOWait: round2(100 * f[4] / total), Steal: round2(100 * f[7] / total)}
				}
			}
		}
	}
}

func parseTopoLinks(topoMatrix string) []string {
	var links []string
	stop, valid := []string{"X", "CPU", "NUMA"}, []string{"PHB", "PXB", "PIX", "SYS", "NODE"}
	for _, line := range strings.Split(topoMatrix, "\n") {
		if line = strings.TrimSpace(line); !strings.HasPrefix(line, "GPU") {
			continue
		}
		fields := strings.Fields(line)
		for i, tok := range fields[1:] {
			if slices.Contains(stop, tok) || strings.HasPrefix(tok, "Affinity") {
				break
			}
			if slices.Contains(valid, tok) || strings.HasPrefix(tok, "NV") {
				links = append(links, fields[0]+"-"+strconv.Itoa(i)+":"+tok)
			}
		}
	}
	return links
}
