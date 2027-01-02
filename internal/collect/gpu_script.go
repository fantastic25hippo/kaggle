package collect

import (
	"crypto/rand"
	"encoding/hex"
	"fmt"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

const gpuHostScriptBody = `echo "[cpu_cores]"; nproc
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

func collectNonce() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

func gpuSectionPrefix(nonce string) string {
	return "__KGRUN_GPU_" + nonce + "_"
}

// buildCollectGPUScript collapses all 6 GPU/host/topology/probe-sys/CUDA/dmon
// probes into one atomic remote shell script with nonce-delimited sections.
func buildCollectGPUScript(opts GPUCollectOptions, nonce string) string {
	pfx := gpuSectionPrefix(nonce)
	pyEOF := "__KGRUN_PY_" + nonce + "__"
	var sb strings.Builder
	sb.WriteString("set +e\n")
	fmt.Fprintf(&sb, "printf '\\n%sSMI\\n'\n", pfx)
	sb.WriteString("nvidia-smi --query-gpu=" + NvidiaSMIQueryFields + " --format=csv,noheader,nounits 2>/dev/null || true\n")
	fmt.Fprintf(&sb, "printf '\\n%sHOST\\n'\n", pfx)
	sb.WriteString(gpuHostScriptBody + "\n")
	fmt.Fprintf(&sb, "printf '\\n%sTOPO\\n'\n", pfx)
	sb.WriteString("nvidia-smi topo -m 2>/dev/null || true\n")
	fmt.Fprintf(&sb, "printf '\\n%sPROBESYS\\n'\n", pfx)
	sb.WriteString("bin=" + shellquote.Quote(opts.VMBinPath) + "; if [ -z \"$bin\" ]; then bin=$(ls /tmp/kgrun/bin/kgrun-vm-* 2>/dev/null | head -n1); fi; if [ -n \"$bin\" ] && [ -x \"$bin\" ]; then \"$bin\" probe-sys 2>/dev/null || true; fi\n")
	fmt.Fprintf(&sb, "printf '\\n%sCUDA\\n'\n", pfx)
	fmt.Fprintf(&sb, "python3 - <<'%s' 2>/dev/null || true\n", pyEOF)
	sb.WriteString(inlineProbePython)
	if !strings.HasSuffix(inlineProbePython, "\n") {
		sb.WriteByte('\n')
	}
	sb.WriteString(pyEOF + "\n")
	if opts.DmonLogPath != "" {
		fmt.Fprintf(&sb, "printf '\\n%sDMON\\n'\n", pfx)
		sb.WriteString("cat " + shellquote.Quote(opts.DmonLogPath) + " 2>/dev/null || true\n")
	}
	fmt.Fprintf(&sb, "printf '\\n%sEND\\n'\n", pfx)
	return sb.String()
}

func splitNonceSections(raw, prefix string) map[string]string {
	sections := map[string]string{}
	cur := ""
	var buf strings.Builder
	flush := func() {
		if cur != "" {
			sections[cur] = buf.String()
			buf.Reset()
		}
	}
	for _, line := range strings.Split(raw, "\n") {
		trimmed := strings.TrimSpace(line)
		if strings.HasPrefix(trimmed, prefix) {
			flush()
			name := strings.TrimPrefix(trimmed, prefix)
			if name == "END" {
				cur = ""
			} else {
				cur = name
			}
			continue
		}
		if cur != "" {
			if buf.Len() > 0 {
				buf.WriteByte('\n')
			}
			buf.WriteString(line)
		}
	}
	flush()
	return sections
}

func parseCollectGPUOutput(raw, nonce string, opts GPUCollectOptions, art *GPUArtifact) {
	sec := splitNonceSections(raw, gpuSectionPrefix(nonce))
	if smi := strings.TrimSpace(sec["SMI"]); smi != "" {
		if gpus, err := ParseNvidiaSMIQuery(smi); err == nil {
			art.GPUs = gpus
			art.StartTempC = make([]int, len(gpus))
			for i, g := range gpus {
				art.StartTempC[i] = g.TempC
			}
		}
	}
	if host := sec["HOST"]; strings.TrimSpace(host) != "" {
		ParseCgroupMemory(host, &art.Host)
	}
	if topo := strings.TrimSpace(sec["TOPO"]); topo != "" {
		art.Topology.TopoMatrix = topo
		art.Topology.TopoLinks = parseTopoLinks(topo)
	}
	if sysOut := strings.TrimSpace(sec["PROBESYS"]); sysOut != "" {
		if po, err := ParseProbeOutput(sysOut); err == nil && po != nil {
			mergeProbeSysValues(&art.Host, po)
		}
	}
	if cudaOut := strings.TrimSpace(sec["CUDA"]); cudaOut != "" {
		if po, err := ParseProbeOutput(cudaOut); err == nil && po != nil {
			art.Topology.P2PMatrix = po.P2PMatrix
			art.Host.CUDAPinnedMaxMiB = po.CUDAPinnedMaxMiB
			mergeProbeSysValues(&art.Host, po)
		}
	}
	if opts.DmonLogPath != "" {
		if dmon := strings.TrimSpace(sec["DMON"]); dmon != "" {
			if act, ov, err := ParseDmon(dmon, opts.ActiveSMThreshold); err == nil {
				art.DmonActive, art.DmonOverall = act, ov
			}
		}
	}
}
