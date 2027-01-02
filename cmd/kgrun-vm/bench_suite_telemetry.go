package main

import (
	"math"
	"os"
	"sort"
	"strconv"

	"github.com/fantastic25hippo/kaggle/internal/vmutil"
)

func collectBenchTelemetry(cfg benchConfig, vramMon *gpuMonitor, out *benchResult) {
	if vramMon != nil {
		vramMon.stop()
		if snap := vramMon.snapshot(); len(snap.PeakMiB) > 0 {
			out.PeakVRAMPerGPUMiB = orderedPeakVRAMInts(snap.PeakMiB)
		} else if once := vramMon.query(); len(once) > 0 {
			idxs := make([]int, 0, len(once))
			for idx := range once {
				idxs = append(idxs, idx)
			}
			sort.Ints(idxs)
			peaks := make([]int, 0, len(idxs))
			for _, idx := range idxs {
				peaks = append(peaks, int(math.Round(once[idx].UsedMiB)))
			}
			out.PeakVRAMPerGPUMiB = peaks
		}
	}
	if cfg.DmonLogPath != "" {
		if raw, err := os.ReadFile(cfg.DmonLogPath); err == nil {
			out.DmonLog = string(raw)
		}
	}
	if cfg.CollectNsys {
		tracePath := cfg.NsysTracePath
		if tracePath == "" {
			tracePath = "/tmp/kgrun/state/nsys_gpu_trace.csv"
		}
		apiPath := cfg.NsysAPIPath
		if apiPath == "" {
			apiPath = "/tmp/kgrun/state/nsys_api_sum.csv"
		}
		memPath := cfg.NsysMemPath
		if memPath == "" {
			memPath = "/tmp/kgrun/state/nsys_mem_size.csv"
		}
		steps := cfg.NsysDecodeSteps
		if steps <= 0 {
			steps = 32
		}
		if ns, err := vmutil.SummarizeNsysFiles(tracePath, apiPath, memPath, steps); err == nil && ns != nil {
			out.Nsys = ns
		}
	}
}

func orderedPeakVRAMInts(peakMap map[string]float64) []int {
	type kv struct {
		idx int
		val int
	}
	items := make([]kv, 0, len(peakMap))
	for k, v := range peakMap {
		idx, err := strconv.Atoi(k)
		if err != nil {
			continue
		}
		items = append(items, kv{idx: idx, val: int(math.Round(v))})
	}
	sort.Slice(items, func(i, j int) bool { return items[i].idx < items[j].idx })
	out := make([]int, len(items))
	for i, it := range items {
		out[i] = it.val
	}
	return out
}
