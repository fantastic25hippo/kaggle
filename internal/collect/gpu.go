package collect

import (
	"context"
	"encoding/csv"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/jws"
)

// NvidiaSMIQueryFields uses driver 580.178.04+ field names strictly:
// `clocks.current.memory`, `clocks_event_reasons.*`, and `ecc.mode.current`.
const NvidiaSMIQueryFields = "index,name,driver_version,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,ecc.mode.current,power.limit,clocks.max.sm,clocks.max.memory,clocks.current.sm,clocks.current.memory,temperature.gpu,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown"

type CgroupMemStat struct {
	File  int64 `json:"file"`
	Anon  int64 `json:"anon"`
	Shmem int64 `json:"shmem"`
}

type CPUPct struct {
	Usr    float64 `json:"usr"`
	Sys    float64 `json:"sys"`
	IOWait float64 `json:"iowait"`
	Steal  float64 `json:"steal"`
}

type HostInfo struct {
	CPUCores               int              `json:"cpu_cores"`
	CPUModel               string           `json:"cpu_model"`
	MemTotalMiB            int              `json:"mem_total_mib"`
	MemAvailMiB            int              `json:"mem_avail_mib"`
	CgroupMemoryMaxMiB     *int             `json:"cgroup_memory_max_mib"`
	CgroupMemoryCurrentMiB int              `json:"cgroup_memory_current_mib"`
	CgroupMemoryStat       *CgroupMemStat   `json:"cgroup_memory_stat"`
	CgroupMemoryEvents     map[string]int64 `json:"cgroup_memory_events"`
	RLimitMemlockBytes     int64            `json:"rlimit_memlock_bytes"`
	CUDAPinnedMaxMiB       int              `json:"cuda_pinned_max_mib"`
	DevShmMiB              int              `json:"dev_shm_mib"`
	TmpFreeMiB             int              `json:"tmp_free_mib"`
	WorkingFreeMiB         int              `json:"working_free_mib"`
	PgFault                int64            `json:"pgfault"`
	PgMajFault             int64            `json:"pgmajfault"`
	CPUPct                 CPUPct           `json:"cpu_pct"`
	InputSeqReadMiBS       float64          `json:"input_seq_read_mib_s"`
	InputRand4KMiBS        float64          `json:"input_rand_4k_mib_s"`
	InputRand256KMiBS      float64          `json:"input_rand_256k_mib_s"`
}

type TopologyInfo struct {
	TopoMatrix string   `json:"topo_matrix"`
	TopoLinks  []string `json:"topo_links"`
	P2PMatrix  [][]bool `json:"p2p_matrix"`
}

type GPUInfo struct {
	Index               int     `json:"index"`
	Name                string  `json:"name"`
	Driver              string  `json:"driver"`
	CUDA                string  `json:"cuda"`
	PCIBusID            string  `json:"pci_bus_id"`
	PCIeGen             int     `json:"pcie_gen"`
	PCIeWidth           int     `json:"pcie_width"`
	ECCModeCurrent      string  `json:"ecc_mode_current"`
	PowerLimitW         float64 `json:"power_limit_w"`
	ClocksMaxSMMHz      int     `json:"clocks_max_sm_mhz"`
	ClocksMaxMemMHz     int     `json:"clocks_max_mem_mhz"`
	ClocksCurrentSMMHz  int     `json:"clocks_current_sm_mhz"`
	ClocksCurrentMemMHz int     `json:"clocks_current_mem_mhz"`
	TempC               int     `json:"temp_c"`
	ThrottleReasons     string  `json:"throttle_reasons_active"`
	ThrottleSWPowerCap  string  `json:"throttle_sw_power_cap"`
	ThrottleHWThermal   string  `json:"throttle_hw_thermal"`
}

type GPUArtifact struct {
	SchemaVersion int          `json:"schema_version"`
	RunID         string       `json:"run_id"`
	TSUTC         string       `json:"ts_utc"`
	PlanSHA256    string       `json:"plan_sha256"`
	Host          HostInfo     `json:"host"`
	Topology      TopologyInfo `json:"topology"`
	GPUs          []GPUInfo    `json:"gpus"`
	DmonActive    DmonSummary  `json:"dmon_active"`
	DmonOverall   DmonSummary  `json:"dmon_overall"`
}

type GPUCollectOptions struct {
	RunID             string
	PlanSHA256        string
	Timeout           time.Duration
	DmonLogPath       string
	ActiveSMThreshold float64
}

// LiveP2P returns true when every distinct GPU pair reports direct CUDA peer access.
func (g *GPUArtifact) LiveP2P() bool {
	if g == nil || len(g.Topology.P2PMatrix) < 2 {
		return false
	}
	for i, row := range g.Topology.P2PMatrix {
		for j, ok := range row {
			if i != j && !ok {
				return false
			}
		}
	}
	return true
}

// ParseNvidiaSMIQuery parses CSV output produced with NvidiaSMIQueryFields.
func ParseNvidiaSMIQuery(raw string) ([]GPUInfo, error) {
	r := csv.NewReader(strings.NewReader(strings.TrimSpace(raw)))
	rows, err := r.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("parse nvidia-smi CSV: %w", err)
	}
	gpus := make([]GPUInfo, 0, len(rows))
	for _, row := range rows {
		if len(row) < 16 {
			continue
		}
		get := func(i int) string { return strings.TrimSpace(row[i]) }
		idx, _ := strconv.Atoi(get(0))
		gen, _ := strconv.Atoi(get(4))
		width, _ := strconv.Atoi(get(5))
		pwr, _ := strconv.ParseFloat(get(7), 64)
		maxSM, _ := strconv.Atoi(get(8))
		maxMem, _ := strconv.Atoi(get(9))
		curSM, _ := strconv.Atoi(get(10))
		curMem, _ := strconv.Atoi(get(11))
		temp, _ := strconv.Atoi(get(12))
		gpus = append(gpus, GPUInfo{
			Index:               idx,
			Name:                get(1),
			Driver:              get(2),
			PCIBusID:            get(3),
			PCIeGen:             gen,
			PCIeWidth:           width,
			ECCModeCurrent:      get(6),
			PowerLimitW:         pwr,
			ClocksMaxSMMHz:      maxSM,
			ClocksMaxMemMHz:     maxMem,
			ClocksCurrentSMMHz:  curSM,
			ClocksCurrentMemMHz: curMem,
			TempC:               temp,
			ThrottleReasons:     get(13),
			ThrottleSWPowerCap:  get(14),
			ThrottleHWThermal:   get(15),
		})
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("no GPU rows in nvidia-smi output")
	}
	return gpus, nil
}

// CollectGPU gathers host, cgroup, topology, live P2P, nvidia-smi, and optional dmon telemetry via JWS.
func CollectGPU(ctx context.Context, client *jws.Client, kernelID string, opts GPUCollectOptions) (*GPUArtifact, error) {
	if client == nil {
		return nil, fmt.Errorf("nil jws client")
	}
	timeout := opts.Timeout
	if timeout <= 0 {
		timeout = 30 * time.Second
	}
	art := &GPUArtifact{
		SchemaVersion: config.SchemaVersion,
		RunID:         opts.RunID,
		TSUTC:         time.Now().UTC().Format(time.RFC3339),
		PlanSHA256:    opts.PlanSHA256,
		Host: HostInfo{
			CgroupMemoryStat:   &CgroupMemStat{},
			CgroupMemoryEvents: map[string]int64{},
		},
	}

	smiCmd := "nvidia-smi --query-gpu=" + NvidiaSMIQueryFields + " --format=csv,noheader,nounits"
	if res, err := client.ExecShell(ctx, kernelID, smiCmd, timeout); err == nil && res != nil && strings.TrimSpace(res.Stdout) != "" {
		if gpus, perr := ParseNvidiaSMIQuery(res.Stdout); perr == nil {
			art.GPUs = gpus
		}
	}

	hostScript := `set +e
echo "[cpu_cores]"; nproc
echo "[cpu_model]"; grep -m1 "model name" /proc/cpuinfo | cut -d: -f2-
echo "[meminfo]"; grep -E "^(MemTotal|MemAvailable):" /proc/meminfo
echo "[vmstat]"; grep -E "^(pgfault|pgmajfault) " /proc/vmstat
echo "[proc_stat]"; head -n1 /proc/stat
echo "[cgroup_max]"; cat /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null | head -n1
echo "[cgroup_current]"; cat /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory/memory.usage_in_bytes 2>/dev/null | head -n1
echo "[cgroup_stat]"; cat /sys/fs/cgroup/memory.stat /sys/fs/cgroup/memory/memory.stat 2>/dev/null
echo "[cgroup_events]"; cat /sys/fs/cgroup/memory.events 2>/dev/null
echo "[df]"
for mp in /dev/shm /tmp /kaggle/working; do
  avail=$(df -Pm "$mp" 2>/dev/null | awk 'NR==2{print $4}')
  [ -n "$avail" ] && echo "$mp $avail"
done`
	if res, err := client.ExecShell(ctx, kernelID, hostScript, timeout); err == nil && res != nil {
		ParseCgroupMemory(res.Stdout, &art.Host)
	}

	if res, err := client.ExecShell(ctx, kernelID, "nvidia-smi topo -m 2>/dev/null || true", timeout); err == nil && res != nil {
		art.Topology.TopoMatrix = strings.TrimSpace(res.Stdout)
		art.Topology.TopoLinks = parseTopoLinks(art.Topology.TopoMatrix)
	}

	if res, err := client.ExecPython(ctx, kernelID, inlineProbePython, timeout); err == nil && res != nil {
		if po, perr := ParseProbeOutput(res.Stdout); perr == nil && po != nil {
			art.Topology.P2PMatrix = po.P2PMatrix
			art.Host.RLimitMemlockBytes = po.RLimitMemlockBytes
			art.Host.CUDAPinnedMaxMiB = po.CUDAPinnedMaxMiB
			if po.InputSeqReadMiBS > 0 {
				art.Host.InputSeqReadMiBS = po.InputSeqReadMiBS
			}
			if po.InputRand4KMiBS > 0 {
				art.Host.InputRand4KMiBS = po.InputRand4KMiBS
			}
			if po.InputRand256KMiBS > 0 {
				art.Host.InputRand256KMiBS = po.InputRand256KMiBS
			}
		}
	}

	if opts.DmonLogPath != "" {
		cmd := fmt.Sprintf("cat '%s' 2>/dev/null || true", strings.ReplaceAll(opts.DmonLogPath, "'", "'\\''"))
		if res, err := client.ExecShell(ctx, kernelID, cmd, timeout); err == nil && res != nil && strings.TrimSpace(res.Stdout) != "" {
			if act, ov, perr := ParseDmon(res.Stdout, opts.ActiveSMThreshold); perr == nil {
				art.DmonActive = act
				art.DmonOverall = ov
			}
		}
	}

	return art, nil
}
