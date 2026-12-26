package collect

import (
	"encoding/json"
	"strconv"
	"strings"
)

// inlineProbePython is kept strictly <= 40 lines for TestRepoHygiene.
const inlineProbePython = `import ctypes, json, os, resource, time
res = {"p2p_matrix": [], "rlimit_memlock_bytes": resource.getrlimit(resource.RLIMIT_MEMLOCK)[0], "cuda_pinned_max_mib": 0}
try:
    import torch
    n = torch.cuda.device_count()
    res["p2p_matrix"] = [[bool(i == j or torch.cuda.can_device_access_peer(i, j)) for j in range(n)] for i in range(n)]
except Exception:
    pass
try:
    rt = ctypes.CDLL("libcudart.so")
    for mib in (4096, 2048, 1024, 512, 256, 64):
        ptr = ctypes.c_void_p()
        if rt.cudaHostAlloc(ctypes.byref(ptr), ctypes.c_size_t(mib << 20), 0) == 0 and ptr.value:
            rt.cudaFreeHost(ptr)
            res["cuda_pinned_max_mib"] = mib
            break
except Exception:
    pass
if os.path.isdir("/kaggle/input"):
    target = next((os.path.join(r, f) for r, _, fs in os.walk("/kaggle/input") for f in fs if os.path.getsize(os.path.join(r, f)) >= 16 << 20), None)
    if target:
        with open(target, "rb") as fh:
            t0 = time.monotonic()
            data = fh.read(16 << 20)
            res["input_seq_read_mib_s"] = round((len(data) / 1048576.0) / max(time.monotonic() - t0, 1e-6), 2)
            for label, sz, cnt in [("input_rand_4k_mib_s", 4096, 64), ("input_rand_256k_mib_s", 262144, 16)]:
                t0 = time.monotonic()
                for i in range(cnt):
                    fh.seek((i * 1048576) % ((16 << 20) - sz))
                    fh.read(sz)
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
		line := strings.TrimSpace(lines[i])
		if strings.HasPrefix(line, "{") && strings.HasSuffix(line, "}") {
			var out probeOutput
			if err := json.Unmarshal([]byte(line), &out); err != nil {
				return nil, err
			}
			return &out, nil
		}
	}
	return &probeOutput{}, nil
}

// ParseCgroupMemory parses either cgroup v2 (`memory.max`, `memory.current`, `memory.stat`, `memory.events`)
// or cgroup v1 (`memory.limit_in_bytes`, `memory.usage_in_bytes`) key/value snapshots into HostInfo fields.
func ParseCgroupMemory(raw string, h *HostInfo) {
	if h.CgroupMemoryStat == nil {
		h.CgroupMemoryStat = &CgroupMemStat{}
	}
	if h.CgroupMemoryEvents == nil {
		h.CgroupMemoryEvents = map[string]int64{}
	}
	section := ""
	for _, line := range strings.Split(raw, "\n") {
		line = strings.TrimSpace(line)
		if line == "" {
			continue
		}
		if strings.HasPrefix(line, "[") && strings.HasSuffix(line, "]") {
			section = strings.Trim(line, "[]")
			continue
		}
		switch section {
		case "cgroup_max":
			if line == "max" {
				h.CgroupMemoryMaxMiB = nil
			} else if b, err := strconv.ParseInt(line, 10, 64); err == nil && b > 0 && b < (1<<50) {
				mib := int(b / (1024 * 1024))
				h.CgroupMemoryMaxMiB = &mib
			}
		case "cgroup_current":
			if b, err := strconv.ParseInt(line, 10, 64); err == nil && b >= 0 {
				h.CgroupMemoryCurrentMiB = int(b / (1024 * 1024))
			}
		case "cgroup_stat":
			parts := strings.Fields(line)
			if len(parts) == 2 {
				if v, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
					switch parts[0] {
					case "file", "cache":
						h.CgroupMemoryStat.File = v
					case "anon", "rss":
						h.CgroupMemoryStat.Anon = v
					case "shmem":
						h.CgroupMemoryStat.Shmem = v
					}
				}
			}
		case "cgroup_events":
			parts := strings.Fields(line)
			if len(parts) == 2 {
				if v, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
					h.CgroupMemoryEvents[parts[0]] = v
				}
			}
		case "meminfo":
			parts := strings.Fields(line)
			if len(parts) >= 2 {
				if kb, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
					switch parts[0] {
					case "MemTotal:":
						h.MemTotalMiB = int(kb / 1024)
					case "MemAvailable:":
						h.MemAvailMiB = int(kb / 1024)
					}
				}
			}
		case "vmstat":
			parts := strings.Fields(line)
			if len(parts) == 2 {
				if v, err := strconv.ParseInt(parts[1], 10, 64); err == nil {
					switch parts[0] {
					case "pgfault":
						h.PgFault = v
					case "pgmajfault":
						h.PgMajFault = v
					}
				}
			}
		case "cpu_model":
			if h.CPUModel == "" {
				h.CPUModel = line
			}
		case "cpu_cores":
			if n, err := strconv.Atoi(line); err == nil && n > 0 {
				h.CPUCores = n
			}
		case "df":
			parts := strings.Fields(line)
			if len(parts) >= 2 {
				if mib, err := strconv.Atoi(parts[1]); err == nil {
					switch parts[0] {
					case "/dev/shm":
						h.DevShmMiB = mib
					case "/tmp":
						h.TmpFreeMiB = mib
					case "/kaggle/working":
						h.WorkingFreeMiB = mib
					}
				}
			}
		case "proc_stat":
			if strings.HasPrefix(line, "cpu ") {
				fields := strings.Fields(line)
				if len(fields) >= 9 {
					usr, _ := strconv.ParseFloat(fields[1], 64)
					nice, _ := strconv.ParseFloat(fields[2], 64)
					sys, _ := strconv.ParseFloat(fields[3], 64)
					idle, _ := strconv.ParseFloat(fields[4], 64)
					iowait, _ := strconv.ParseFloat(fields[5], 64)
					irq, _ := strconv.ParseFloat(fields[6], 64)
					softirq, _ := strconv.ParseFloat(fields[7], 64)
					steal, _ := strconv.ParseFloat(fields[8], 64)
					total := usr + nice + sys + idle + iowait + irq + softirq + steal
					if total > 0 {
						h.CPUPct = CPUPct{
							Usr:    round2(100 * (usr + nice) / total),
							Sys:    round2(100 * (sys + irq + softirq) / total),
							IOWait: round2(100 * iowait / total),
							Steal:  round2(100 * steal / total),
						}
					}
				}
			}
		}
	}
}

func parseTopoLinks(topoMatrix string) []string {
	var links []string
	for _, line := range strings.Split(topoMatrix, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, "GPU") {
			continue
		}
		fields := strings.Fields(line)
		for i := 1; i < len(fields); i++ {
			tok := fields[i]
			if tok == "X" || tok == "CPU" || tok == "NUMA" || strings.HasPrefix(tok, "Affinity") {
				break
			}
			if tok == "PHB" || tok == "PXB" || tok == "PIX" || tok == "SYS" || tok == "NODE" || strings.HasPrefix(tok, "NV") {
				links = append(links, fields[0]+"-"+strconv.Itoa(i-1)+":"+tok)
			}
		}
	}
	return links
}
