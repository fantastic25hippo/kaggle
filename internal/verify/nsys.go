package verify

import (
	"encoding/csv"
	"fmt"
	"math"
	"sort"
	"strconv"
	"strings"
)

type KernelStat struct {
	Name   string  `json:"name"`
	TimeNS int64   `json:"time_ns"`
	Calls  int     `json:"calls"`
	Pct    float64 `json:"pct"`
}

type NsysSummary struct {
	Available          bool             `json:"available"`
	Mode               string           `json:"mode"`
	ComputeMSByGPU     []float64        `json:"compute_ms_by_gpu"`
	ComputeOverlapPct  float64          `json:"compute_overlap_pct"`
	AllreducePct       float64          `json:"allreduce_pct"`
	IdleBubblePct      float64          `json:"idle_bubble_pct"`
	EventSyncCalls     int              `json:"event_sync_calls"`
	GraphLaunchCalls   int              `json:"graph_launch_calls"`
	MicroGraphsPerStep float64          `json:"micro_graphs_per_step"`
	MemSizeBytes       map[string]int64 `json:"mem_size_bytes"`
	HTODNS             int64            `json:"htod_ns"`
	DTOHNS             int64            `json:"dtoh_ns"`
	DTODNS             int64            `json:"dtod_ns"`
	TopKernels         []KernelStat     `json:"top_kernels"`
}

type interval struct {
	start int64
	end   int64
}

// ParseNsysGPUTraceCSV parses `nsys stats --report cuda_gpu_trace --format csv` output
// (or sqlite-exported equivalent) and computes exact per-GPU compute overlap (∩/∪),
// idle bubble %, allreduce %, HtoD/DtoH/DtoD ns, and top kernels.
func ParseNsysGPUTraceCSV(raw string, decodeSteps int) (*NsysSummary, error) {
	sum := &NsysSummary{
		Available:    true,
		Mode:         "cuda_gpu_trace",
		MemSizeBytes: map[string]int64{},
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, fmt.Errorf("empty nsys cuda_gpu_trace CSV")
	}
	r := csv.NewReader(strings.NewReader(trimmed))
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		return nil, fmt.Errorf("parse nsys cuda_gpu_trace CSV: %w", err)
	}
	if len(rows) < 2 {
		return nil, fmt.Errorf("nsys cuda_gpu_trace CSV has no data rows")
	}

	colIdx := map[string]int{}
	for i, h := range rows[0] {
		colIdx[strings.ToLower(strings.TrimSpace(h))] = i
	}
	startCol := findCol(colIdx, "start (ns)", "start_ns", "start")
	durCol := findCol(colIdx, "duration (ns)", "duration_ns", "duration")
	devCol := findCol(colIdx, "device id", "device_id", "device", "gpu")
	nameCol := findCol(colIdx, "name", "kernel")
	opCol := findCol(colIdx, "memory op", "mem_op", "operation", "type")
	if startCol < 0 || durCol < 0 || nameCol < 0 {
		return nil, fmt.Errorf("nsys cuda_gpu_trace CSV missing required start/duration/name columns")
	}

	byGPU := map[int][]interval{}
	kernAgg := map[string]*KernelStat{}
	var (
		totalKernelNS int64
		allreduceNS   int64
		winStart      int64 = math.MaxInt64
		winEnd        int64 = math.MinInt64
	)

	for _, row := range rows[1:] {
		st, ok1 := parseRowInt64(row, startCol)
		dur, ok2 := parseRowInt64(row, durCol)
		if !ok1 || !ok2 || dur < 0 {
			continue
		}
		end := st + dur
		if st < winStart {
			winStart = st
		}
		if end > winEnd {
			winEnd = end
		}
		dev := 0
		if devCol >= 0 {
			if dv, ok := parseRowInt64(row, devCol); ok {
				dev = int(dv)
			} else if rawDev := strings.TrimSpace(getCol(row, devCol)); strings.HasSuffix(rawDev, ")") {
				if open := strings.LastIndex(rawDev, "("); open >= 0 {
					if dv, err := strconv.Atoi(strings.TrimSpace(rawDev[open+1 : len(rawDev)-1])); err == nil && dv >= 0 {
						dev = dv
					}
				}
			}
		}
		name := strings.TrimSpace(getCol(row, nameCol))
		op := strings.ToLower(strings.TrimSpace(getCol(row, opCol)))
		nameLow := strings.ToLower(name)
		comb := op + " " + nameLow

		switch {
		case strings.Contains(comb, "htod") || strings.Contains(comb, "host-to-device") || strings.Contains(comb, "htod]"):
			sum.HTODNS += dur
			continue
		case strings.Contains(comb, "dtoh") || strings.Contains(comb, "device-to-host") || strings.Contains(comb, "dtoh]"):
			sum.DTOHNS += dur
			continue
		case strings.Contains(comb, "dtod") || strings.Contains(comb, "device-to-device") || strings.Contains(comb, "dtod]"):
			sum.DTODNS += dur
			continue
		}

		byGPU[dev] = append(byGPU[dev], interval{start: st, end: end})
		totalKernelNS += dur
		if strings.Contains(nameLow, "allreduce") || strings.Contains(nameLow, "nccl") || strings.Contains(nameLow, "all_reduce") {
			allreduceNS += dur
		}
		ks, exists := kernAgg[name]
		if !exists {
			ks = &KernelStat{Name: name}
			kernAgg[name] = ks
		}
		ks.TimeNS += dur
		ks.Calls++
	}

	if len(byGPU) == 0 {
		return nil, fmt.Errorf("nsys cuda_gpu_trace CSV had no kernel intervals")
	}

	devIDs := make([]int, 0, len(byGPU))
	for id := range byGPU {
		devIDs = append(devIDs, id)
	}
	sort.Ints(devIDs)

	mergedByGPU := make([][]interval, 0, len(devIDs))
	sum.ComputeMSByGPU = make([]float64, 0, len(devIDs))
	var allIntervals []interval
	for _, id := range devIDs {
		merged := mergeIntervals(byGPU[id])
		mergedByGPU = append(mergedByGPU, merged)
		sum.ComputeMSByGPU = append(sum.ComputeMSByGPU, round2(float64(totalDuration(merged))/1e6))
		allIntervals = append(allIntervals, merged...)
	}

	unionMerged := mergeIntervals(allIntervals)
	unionNS := totalDuration(unionMerged)
	var intersectNS int64
	if len(mergedByGPU) >= 2 {
		intersectNS = totalDuration(intersectIntervals(mergedByGPU[0], mergedByGPU[1]))
	}
	if unionNS > 0 {
		sum.ComputeOverlapPct = round2(100.0 * float64(intersectNS) / float64(unionNS))
	}
	windowSpan := winEnd - winStart
	if windowSpan > 0 && windowSpan >= unionNS {
		sum.IdleBubblePct = round2(100.0 * float64(windowSpan-unionNS) / float64(windowSpan))
	}
	if totalKernelNS > 0 {
		sum.AllreducePct = round2(100.0 * float64(allreduceNS) / float64(totalKernelNS))
	}

	top := make([]KernelStat, 0, len(kernAgg))
	for _, ks := range kernAgg {
		if totalKernelNS > 0 {
			ks.Pct = round2(100.0 * float64(ks.TimeNS) / float64(totalKernelNS))
		}
		top = append(top, *ks)
	}
	sort.Slice(top, func(i, j int) bool {
		if top[i].TimeNS != top[j].TimeNS {
			return top[i].TimeNS > top[j].TimeNS
		}
		return top[i].Name < top[j].Name
	})
	if len(top) > 10 {
		top = top[:10]
	}
	sum.TopKernels = top

	if decodeSteps > 0 && sum.GraphLaunchCalls > 0 {
		sum.MicroGraphsPerStep = round2(float64(sum.GraphLaunchCalls) / float64(decodeSteps))
	}
	return sum, nil
}

// ParseNsysAPISumCSV extracts cudaEventSynchronize and cudaGraphLaunch counts from `cuda_api_sum` CSV.
func ParseNsysAPISumCSV(raw string, s *NsysSummary, decodeSteps int) error {
	if s == nil {
		return fmt.Errorf("nil NsysSummary")
	}
	rows, colIdx, err := parseCSVWithHeader(raw)
	if err != nil {
		return err
	}
	nameCol := findCol(colIdx, "name")
	callsCol := findCol(colIdx, "num calls", "calls", "count")
	if nameCol < 0 || callsCol < 0 {
		return fmt.Errorf("nsys cuda_api_sum CSV missing name/calls columns")
	}
	for _, row := range rows {
		name := strings.TrimSpace(getCol(row, nameCol))
		calls, ok := parseRowInt64(row, callsCol)
		if !ok {
			continue
		}
		switch {
		case strings.Contains(name, "cudaEventSynchronize"):
			s.EventSyncCalls += int(calls)
		case strings.Contains(name, "cudaGraphLaunch"):
			s.GraphLaunchCalls += int(calls)
		}
	}
	if decodeSteps > 0 && s.GraphLaunchCalls > 0 {
		s.MicroGraphsPerStep = round2(float64(s.GraphLaunchCalls) / float64(decodeSteps))
	}
	return nil
}

// ParseNsysMemSizeCSV parses `cuda_gpu_mem_size_sum` CSV into s.MemSizeBytes.
func ParseNsysMemSizeCSV(raw string, s *NsysSummary) error {
	if s == nil {
		return fmt.Errorf("nil NsysSummary")
	}
	if s.MemSizeBytes == nil {
		s.MemSizeBytes = map[string]int64{}
	}
	rows, colIdx, err := parseCSVWithHeader(raw)
	if err != nil {
		return err
	}
	opCol := findCol(colIdx, "operation", "name", "memory op")
	totalCol := findCol(colIdx, "total (mb)", "total (bytes)", "total_bytes", "total", "size")
	if opCol < 0 || totalCol < 0 {
		return fmt.Errorf("nsys cuda_gpu_mem_size_sum CSV missing operation/total columns")
	}
	isMB := false
	for k := range colIdx {
		if colIdx[k] == totalCol && strings.Contains(k, "(mb)") {
			isMB = true
		}
	}
	for _, row := range rows {
		op := strings.TrimSpace(getCol(row, opCol))
		valStr := strings.ReplaceAll(strings.TrimSpace(getCol(row, totalCol)), ",", "")
		if op == "" || valStr == "" {
			continue
		}
		f, err := strconv.ParseFloat(valStr, 64)
		if err != nil {
			continue
		}
		if isMB {
			s.MemSizeBytes[op] = int64(f * 1024 * 1024)
		} else {
			s.MemSizeBytes[op] = int64(f)
		}
	}
	return nil
}

func mergeIntervals(in []interval) []interval {
	if len(in) == 0 {
		return nil
	}
	cp := append([]interval(nil), in...)
	sort.Slice(cp, func(i, j int) bool {
		if cp[i].start != cp[j].start {
			return cp[i].start < cp[j].start
		}
		return cp[i].end < cp[j].end
	})
	out := []interval{cp[0]}
	for _, cur := range cp[1:] {
		last := &out[len(out)-1]
		if cur.start <= last.end {
			if cur.end > last.end {
				last.end = cur.end
			}
		} else {
			out = append(out, cur)
		}
	}
	return out
}

func intersectIntervals(a, b []interval) []interval {
	var out []interval
	i, j := 0, 0
	for i < len(a) && j < len(b) {
		lo := max(a[i].start, b[j].start)
		hi := min(a[i].end, b[j].end)
		if lo < hi {
			out = append(out, interval{start: lo, end: hi})
		}
		if a[i].end < b[j].end {
			i++
		} else {
			j++
		}
	}
	return out
}

func totalDuration(in []interval) int64 {
	var sum int64
	for _, iv := range in {
		if iv.end > iv.start {
			sum += iv.end - iv.start
		}
	}
	return sum
}

func parseCSVWithHeader(raw string) ([][]string, map[string]int, error) {
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return nil, nil, fmt.Errorf("empty CSV input")
	}
	r := csv.NewReader(strings.NewReader(trimmed))
	r.FieldsPerRecord = -1
	rows, err := r.ReadAll()
	if err != nil {
		return nil, nil, err
	}
	if len(rows) < 2 {
		return nil, nil, fmt.Errorf("CSV has no data rows")
	}
	colIdx := map[string]int{}
	for i, h := range rows[0] {
		colIdx[strings.ToLower(strings.TrimSpace(h))] = i
	}
	return rows[1:], colIdx, nil
}

func findCol(colIdx map[string]int, candidates ...string) int {
	for _, c := range candidates {
		if idx, ok := colIdx[c]; ok {
			return idx
		}
	}
	return -1
}

func getCol(row []string, idx int) string {
	if idx < 0 || idx >= len(row) {
		return ""
	}
	return row[idx]
}

func parseRowInt64(row []string, idx int) (int64, bool) {
	s := strings.ReplaceAll(strings.TrimSpace(getCol(row, idx)), ",", "")
	if s == "" {
		return 0, false
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err == nil {
		return v, true
	}
	f, ferr := strconv.ParseFloat(s, 64)
	if ferr != nil {
		return 0, false
	}
	return int64(f), true
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
