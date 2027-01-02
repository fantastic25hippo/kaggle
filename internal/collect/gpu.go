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
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

// NvidiaSMIQueryFields uses driver 580.178.04+ field names strictly:
// `clocks.current.memory`, `clocks_event_reasons.*`, and `ecc.mode.current`.
const (
	NvidiaSMIQueryFields  = "index,name,driver_version,pci.bus_id,pcie.link.gen.current,pcie.link.width.current,ecc.mode.current,power.limit,clocks.max.sm,clocks.max.memory,clocks.current.sm,clocks.current.memory,temperature.gpu,clocks_event_reasons.active,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_thermal_slowdown"
	NvidiaSMIWindowFields = "clocks.current.sm,clocks.current.memory,power.draw,clocks_event_reasons.sw_power_cap"
)

type SMIWindowSummary struct {
	Samples        int     `json:"samples"`
	SMClockAvgMHz  float64 `json:"sm_clock_avg_mhz"`
	MemClockAvgMHz float64 `json:"mem_clock_avg_mhz"`
	PowerAvgW      float64 `json:"power_avg_w"`
	SWPowerCapPct  float64 `json:"sw_power_cap_pct"`
}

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
	SchemaVersion int               `json:"schema_version"`
	RunID         string            `json:"run_id"`
	TSUTC         string            `json:"ts_utc"`
	PlanSHA256    string            `json:"plan_sha256"`
	Host          HostInfo          `json:"host"`
	Topology      TopologyInfo      `json:"topology"`
	GPUs          []GPUInfo         `json:"gpus"`
	StartTempC    []int             `json:"start_temp_c,omitempty"`
	PrefillSMI    *SMIWindowSummary `json:"prefill_smi,omitempty"`
	DecodeSMI     *SMIWindowSummary `json:"decode_smi,omitempty"`
	DmonActive    DmonSummary       `json:"dmon_active"`
	DmonOverall   DmonSummary       `json:"dmon_overall"`
}

type GPUCollectOptions struct {
	RunID             string
	PlanSHA256        string
	Timeout           time.Duration
	DmonLogPath       string
	ActiveSMThreshold float64
	// VMBinPath is the remote staged kgrun-vm path used for `probe-sys`
	// (RLIMIT_MEMLOCK + input disk bench). Empty discovers the staged
	// /tmp/kgrun/bin/kgrun-vm-<sha256> binary on the VM, fail-open.
	VMBinPath string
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
	rows, err := csv.NewReader(strings.NewReader(strings.TrimSpace(raw))).ReadAll()
	if err != nil {
		return nil, fmt.Errorf("parse nvidia-smi CSV: %w", err)
	}
	gpus := make([]GPUInfo, 0, len(rows))
	for _, row := range rows {
		if len(row) < 16 {
			continue
		}
		get := func(i int) string { return strings.TrimSpace(row[i]) }
		atoi := func(i int) int { v, _ := strconv.Atoi(get(i)); return v }
		pwr, _ := strconv.ParseFloat(get(7), 64)
		gpus = append(gpus, GPUInfo{
			Index: atoi(0), Name: get(1), Driver: get(2), PCIBusID: get(3),
			PCIeGen: atoi(4), PCIeWidth: atoi(5), ECCModeCurrent: get(6), PowerLimitW: pwr,
			ClocksMaxSMMHz: atoi(8), ClocksMaxMemMHz: atoi(9), ClocksCurrentSMMHz: atoi(10),
			ClocksCurrentMemMHz: atoi(11), TempC: atoi(12), ThrottleReasons: get(13),
			ThrottleSWPowerCap: get(14), ThrottleHWThermal: get(15),
		})
	}
	if len(gpus) == 0 {
		return nil, fmt.Errorf("no GPU rows in nvidia-smi output")
	}
	return gpus, nil
}

// ParseSMIWindow parses CSV rows from NvidiaSMIWindowFields into window averages and sw_power_cap%.
func ParseSMIWindow(raw string) *SMIWindowSummary {
	var smSum, memSum, pwrSum float64
	var n, capN int
	for _, line := range strings.Split(raw, "\n") {
		cols := strings.Split(strings.TrimSpace(line), ",")
		if len(cols) < 4 {
			continue
		}
		sm, e1 := strconv.ParseFloat(strings.TrimSpace(cols[0]), 64)
		mem, e2 := strconv.ParseFloat(strings.TrimSpace(cols[1]), 64)
		pwr, e3 := strconv.ParseFloat(strings.TrimSpace(cols[2]), 64)
		if e1 != nil || e2 != nil || e3 != nil {
			continue
		}
		smSum += sm
		memSum += mem
		pwrSum += pwr
		n++
		if strings.EqualFold(strings.TrimSpace(cols[3]), "active") {
			capN++
		}
	}
	if n == 0 {
		return nil
	}
	nf := float64(n)
	return &SMIWindowSummary{Samples: n, SMClockAvgMHz: round2(smSum / nf), MemClockAvgMHz: round2(memSum / nf), PowerAvgW: round2(pwrSum / nf), SWPowerCapPct: round2(100 * float64(capN) / nf)}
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
		SchemaVersion: config.SchemaVersion, RunID: opts.RunID, TSUTC: time.Now().UTC().Format(time.RFC3339), PlanSHA256: opts.PlanSHA256,
		Host: HostInfo{CgroupMemoryStat: &CgroupMemStat{}, CgroupMemoryEvents: map[string]int64{}},
	}
	smiCmd := "nvidia-smi --query-gpu=" + NvidiaSMIQueryFields + " --format=csv,noheader,nounits"
	if res, err := client.ExecShell(ctx, kernelID, smiCmd, timeout); err == nil && res != nil && strings.TrimSpace(res.Stdout) != "" {
		if gpus, perr := ParseNvidiaSMIQuery(res.Stdout); perr == nil {
			art.GPUs = gpus
			art.StartTempC = make([]int, len(gpus))
			for i, g := range gpus {
				art.StartTempC[i] = g.TempC
			}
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
	// probe-sys via staged kgrun-vm (RLIMIT_MEMLOCK + input disk bench),
	// merged fail-open: any failure leaves those fields zero and the lean
	// inline CUDA probe below still runs.
	vmBin := opts.VMBinPath
	sysScript := "bin=" + shellquote.Quote(vmBin) + "; if [ -z \"$bin\" ]; then bin=$(ls /tmp/kgrun/bin/kgrun-vm-* 2>/dev/null | head -n1); fi; if [ -n \"$bin\" ] && [ -x \"$bin\" ]; then \"$bin\" probe-sys; fi"
	if res, err := client.ExecShell(ctx, kernelID, sysScript, timeout); err == nil && res != nil {
		if po, perr := ParseProbeOutput(res.Stdout); perr == nil && po != nil {
			mergeProbeSysValues(&art.Host, po)
		}
	}
	if res, err := client.ExecPython(ctx, kernelID, inlineProbePython, timeout); err == nil && res != nil {
		if po, perr := ParseProbeOutput(res.Stdout); perr == nil && po != nil {
			art.Topology.P2PMatrix = po.P2PMatrix
			art.Host.CUDAPinnedMaxMiB = po.CUDAPinnedMaxMiB
			mergeProbeSysValues(&art.Host, po)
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
				art.DmonActive, art.DmonOverall = act, ov
			}
		}
	}
	return art, nil
}
