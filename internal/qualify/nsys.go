package qualify

import (
	"cmp"
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"slices"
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
	byGPU := map[int][]interval{}
	kernAgg := map[string]*KernelStat{}
	var (
		totalKernelNS int64
		allreduceNS   int64
		winStart      int64 = math.MaxInt64
		winEnd        int64 = math.MinInt64
	)

	err := streamNsysCSV(raw, match, "nsys cuda_gpu_trace CSV missing required start/duration/name columns", func(colIdx map[string]int) func([]string) {
		startCol := findCol(colIdx, "start (ns)", "start_ns", "start")
		durCol := findCol(colIdx, "duration (ns)", "duration_ns", "duration")
		devCol := findCol(colIdx, "device id", "device_id", "device", "gpu")
		nameCol := findCol(colIdx, "name", "kernel")
		opCol := findCol(colIdx, "memory op", "mem_op", "operation", "type")

		return func(row []string) {
			st, ok1 := parseRowInt64(row, startCol)
			dur, ok2 := parseRowInt64(row, durCol)
			if !ok1 || !ok2 || dur < 0 {
				return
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
			op := strings.TrimSpace(getCol(row, opCol))

			switch {
			case hasFoldAny(op, name, "htod", "host-to-device"):
				sum.HTODNS += dur
				return
			case hasFoldAny(op, name, "dtoh", "device-to-host"):
				sum.DTOHNS += dur
				return
			case hasFoldAny(op, name, "dtod", "device-to-device"):
				sum.DTODNS += dur
				return
			}

			byGPU[dev] = append(byGPU[dev], interval{start: st, end: end})
			totalKernelNS += dur
			if containsFoldASCII(name, "allreduce") || containsFoldASCII(name, "nccl") || containsFoldASCII(name, "all_reduce") {
				allreduceNS += dur
			}
			ks, exists := kernAgg[name]
			if !exists {
				cloned := strings.Clone(name)
				ks = &KernelStat{Name: cloned}
				kernAgg[cloned] = ks
			}
			ks.TimeNS += dur
			ks.Calls++
		}
	})
	if err != nil {
		return nil, fmt.Errorf("parse nsys cuda_gpu_trace CSV: %w", err)
	}

	if len(byGPU) == 0 {
		return nil, fmt.Errorf("nsys cuda_gpu_trace CSV had no kernel intervals")
	}

	devIDs := make([]int, 0, len(byGPU))
	for id := range byGPU {
		devIDs = append(devIDs, id)
	}
	slices.Sort(devIDs)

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
	slices.SortFunc(top, func(a, b KernelStat) int {
		if c := cmp.Compare(b.TimeNS, a.TimeNS); c != 0 {
			return c
		}
		return cmp.Compare(a.Name, b.Name)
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
	err := streamNsysCSV(raw, match, "nsys cuda_api_sum CSV missing name/calls columns", func(colIdx map[string]int) func([]string) {
		nameCol := findCol(colIdx, "name")
		callsCol := findCol(colIdx, "num calls", "calls", "count")
		return func(row []string) {
			name := strings.TrimSpace(getCol(row, nameCol))
			calls, ok := parseRowInt64(row, callsCol)
			if !ok {
				return
			}
			switch {
			case strings.Contains(name, "cudaEventSynchronize"):
				s.EventSyncCalls += int(calls)
			case strings.Contains(name, "cudaGraphLaunch"):
				s.GraphLaunchCalls += int(calls)
			}
		}
	})
	if err != nil {
		return err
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
	err := streamNsysCSV(raw, match, "nsys cuda_gpu_mem_size_sum CSV missing operation/total columns", func(colIdx map[string]int) func([]string) {
		opCol := findCol(colIdx, "operation", "name", "memory op")
		totalCol, totalName := findColWithName(colIdx, totalCandidates...)
		mult := memSizeMultiplier(totalName)
		return func(row []string) {
			op := strings.TrimSpace(getCol(row, opCol))
			valStr := strings.TrimSpace(getCol(row, totalCol))
			if strings.IndexByte(valStr, ',') >= 0 {
				valStr = strings.ReplaceAll(valStr, ",", "")
			}
			if op == "" || valStr == "" {
				return
			}
			f, err := strconv.ParseFloat(valStr, 64)
			if err != nil {
				return
			}
			val := int64(f * mult)
			if _, exists := s.MemSizeBytes[op]; exists {
				s.MemSizeBytes[op] = val
			} else {
				s.MemSizeBytes[strings.Clone(op)] = val
			}
		}
	})
	if err != nil {
		return err
	}
	return nil
}

func mergeIntervals(in []interval) []interval {
	if len(in) == 0 {
		return nil
	}
	cp := append([]interval(nil), in...)
	slices.SortFunc(cp, func(a, b interval) int {
		if c := cmp.Compare(a.start, b.start); c != 0 {
			return c
		}
		return cmp.Compare(a.end, b.end)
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

// streamNsysCSV skips nsys stats preamble lines by byte offset until it finds
// the matching header row, then streams data rows in place with ReuseRecord.
func streamNsysCSV(raw string, match func(map[string]int) bool, missingMsg string, onHeader func(map[string]int) func([]string)) error {
	for pos := 0; pos < len(raw); {
		line := raw[pos:]
		if nl := strings.IndexByte(line, '\n'); nl >= 0 {
			line = line[:nl]
			pos += nl + 1
		} else {
			pos = len(raw)
		}
		line = strings.TrimRight(line, "\r")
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

		if pos >= len(raw) || strings.TrimSpace(raw[pos:]) == "" {
			return fmt.Errorf("CSV has no data rows")
		}
		onRow := onHeader(colIdx)
		r := csv.NewReader(strings.NewReader(raw[pos:]))
		r.FieldsPerRecord = -1
		r.ReuseRecord = true
		hasRows := false
		for {
			row, err := r.Read()
			if err == io.EOF {
				break
			}
			if err != nil {
				return err
			}
			hasRows = true
			onRow(row)
		}
		if !hasRows {
			return fmt.Errorf("CSV has no data rows")
		}
		return nil
	}
	return fmt.Errorf("%s", missingMsg)
}

func hasFoldAny(op, name, a, b string) bool {
	if op != "" && (containsFoldASCII(op, a) || containsFoldASCII(op, b)) {
		return true
	}
	return containsFoldASCII(name, a) || containsFoldASCII(name, b)
}

// containsFoldASCII reports whether s contains lowerSub (lowercase ASCII).
func containsFoldASCII(s, lowerSub string) bool {
	n := len(lowerSub)
	if n == 0 || len(s) < n {
		return n == 0
	}
	first := lowerSub[0]
	firstUpper := first
	if first >= 'a' && first <= 'z' {
		firstUpper = first - ('a' - 'A')
	}
	for i := 0; i <= len(s)-n; i++ {
		if s[i] != first && s[i] != firstUpper {
			continue
		}
		matched := true
		for j := 1; j < n; j++ {
			sc := s[i+j]
			if sc >= 'A' && sc <= 'Z' {
				sc += 'a' - 'A'
			}
			if sc != lowerSub[j] {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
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
	s := strings.TrimSpace(getCol(row, idx))
	if s == "" {
		return 0, false
	}
	if strings.IndexByte(s, ',') >= 0 {
		s = strings.ReplaceAll(s, ",", "")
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
