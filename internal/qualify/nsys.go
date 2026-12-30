package qualify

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
	if strings.TrimSpace(raw) == "" {
		return nil, fmt.Errorf("empty nsys cuda_gpu_trace CSV")
	}
	match := func(colIdx map[string]int) bool {
		return findCol(colIdx, "start (ns)", "start_ns", "start") >= 0 &&
			findCol(colIdx, "duration (ns)", "duration_ns", "duration") >= 0 &&
			findCol(colIdx, "name", "kernel") >= 0
	}
	rows, colIdx, err := scanNsysCSV(raw, match, "nsys cuda_gpu_trace CSV missing required start/duration/name columns")
	if err != nil {
		return nil, fmt.Errorf("parse nsys cuda_gpu_trace CSV: %w", err)
	}
	startCol := findCol(colIdx, "start (ns)", "start_ns", "start")
	durCol := findCol(colIdx, "duration (ns)", "duration_ns", "duration")
	devCol := findCol(colIdx, "device id", "device_id", "device", "gpu")
	nameCol := findCol(colIdx, "name", "kernel")
	opCol := findCol(colIdx, "memory op", "mem_op", "operation", "type")

	byGPU := map[int][]interval{}
	kernAgg := map[string]*KernelStat{}
	var (
		totalKernelNS int64
		allreduceNS   int64
		winStart      int64 = math.MaxInt64
		winEnd        int64 = math.MinInt64
	)

	for _, row := range rows {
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
	match := func(colIdx map[string]int) bool {
		return findCol(colIdx, "name") >= 0 &&
			findCol(colIdx, "num calls", "calls", "count") >= 0
	}
	rows, colIdx, err := scanNsysCSV(raw, match, "nsys cuda_api_sum CSV missing name/calls columns")
	if err != nil {
		return err
	}
	nameCol := findCol(colIdx, "name")
	callsCol := findCol(colIdx, "num calls", "calls", "count")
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
	totalCandidates := []string{
		"total (bytes)", "total_bytes", "total (b)", "total (kb)",
		"total (mb)", "total (gb)", "total", "size",
	}
	match := func(colIdx map[string]int) bool {
		return findCol(colIdx, "operation", "name", "memory op") >= 0 &&
			findCol(colIdx, totalCandidates...) >= 0
	}
	rows, colIdx, err := scanNsysCSV(raw, match, "nsys cuda_gpu_mem_size_sum CSV missing operation/total columns")
	if err != nil {
		return err
	}
	opCol := findCol(colIdx, "operation", "name", "memory op")
	totalCol, totalName := findColWithName(colIdx, totalCandidates...)
	mult := memSizeMultiplier(totalName)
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
		s.MemSizeBytes[op] = int64(f * mult)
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

func parseCSVLine(line string) ([]string, error) {
	r := csv.NewReader(strings.NewReader(strings.TrimRight(line, "\r")))
	r.FieldsPerRecord = -1
	return r.Read()
}

func buildColIdx(header []string) map[string]int {
	colIdx := make(map[string]int, len(header))
	for i, h := range header {
		colIdx[strings.ToLower(strings.TrimSpace(h))] = i
	}
	return colIdx
}

// scanNsysCSV scans forward line-by-line to skip nsys stats preamble lines
// (SQLite generation, Processing [...], blank/warning lines) until it finds the
// actual CSV header row matching the required columns.
func scanNsysCSV(raw string, match func(map[string]int) bool, missingMsg string) ([][]string, map[string]int, error) {
	lines := strings.Split(strings.ReplaceAll(raw, "\r\n", "\n"), "\n")
	for i, line := range lines {
		if strings.TrimSpace(line) == "" {
			continue
		}
		rec, err := parseCSVLine(line)
		if err != nil {
			continue
		}
		colIdx := buildColIdx(rec)
		if !match(colIdx) {
			continue
		}
		rows, parsedColIdx, err := parseCSVWithHeader(strings.Join(lines[i:], "\n"))
		if err != nil {
			return nil, nil, err
		}
		return rows, parsedColIdx, nil
	}
	return nil, nil, fmt.Errorf("%s", missingMsg)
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
	return rows[1:], buildColIdx(rows[0]), nil
}

func findCol(colIdx map[string]int, candidates ...string) int {
	idx, _ := findColWithName(colIdx, candidates...)
	return idx
}

func findColWithName(colIdx map[string]int, candidates ...string) (int, string) {
	for _, c := range candidates {
		if idx, ok := colIdx[c]; ok {
			return idx, c
		}
	}
	return -1, ""
}

func memSizeMultiplier(col string) float64 {
	switch {
	case strings.Contains(col, "(gb)"):
		return 1024 * 1024 * 1024
	case strings.Contains(col, "(mb)"):
		return 1024 * 1024
	case strings.Contains(col, "(kb)"):
		return 1024
	default:
		return 1
	}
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
