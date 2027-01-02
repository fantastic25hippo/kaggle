package main

import (
	"bufio"
	"context"
	"io"
	"os"
	"os/exec"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

// gpuMonitor tracks per-GPU peak MiB and sweep sample count. When no
// custom queryFn is injected, start() streams from a single persistent
// `nvidia-smi ... -lms 50` child process instead of spawning a new
// subprocess every 50 ms. queryFn and streamStart are injectable for
// unit tests.
type gpuRow struct {
	UsedMiB  float64 `json:"used_mib"`
	TotalMiB float64 `json:"total_mib"`
}

var gpuMonitorSMIArgs = []string{
	"nvidia-smi",
	"--query-gpu=index,memory.used,memory.total",
	"--format=csv,noheader,nounits",
	"-lms", "50",
}

type gpuStream struct {
	stdout    io.ReadCloser
	interrupt func() error
	kill      func() error
	wait      func() error
}

type gpuStreamStarter func() (*gpuStream, error)

func defaultGPUStreamStarter() (*gpuStream, error) {
	cmd := exec.Command(gpuMonitorSMIArgs[0], gpuMonitorSMIArgs[1:]...)
	pr, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	if err := cmd.Start(); err != nil {
		return nil, err
	}
	return &gpuStream{
		stdout:    pr,
		interrupt: func() error { return cmd.Process.Signal(os.Interrupt) },
		kill:      func() error { return cmd.Process.Kill() },
		wait:      cmd.Wait,
	}, nil
}

type gpuMonitor struct {
	available   bool
	queryFn     func() map[int]gpuRow
	streamStart gpuStreamStarter
	stopTimeout time.Duration

	mu      sync.Mutex
	peakMiB map[int]float64
	samples int
	stopCh  chan struct{}
	doneCh  chan struct{}
	stream  *gpuStream
}

type gpuMonitorResult struct {
	Available bool               `json:"available"`
	PeakMiB   map[string]float64 `json:"peak_mib"`
	Samples   int                `json:"samples"`
}

// parseSMILine parses one 3-column CSV row ("index, memory.used, memory.total").
func parseSMILine(line string) (int, gpuRow, bool) {
	parts := strings.Split(line, ",")
	if len(parts) < 3 {
		return 0, gpuRow{}, false
	}
	idx, e1 := strconv.Atoi(strings.TrimSpace(parts[0]))
	used, e2 := strconv.ParseFloat(strings.TrimSpace(parts[1]), 64)
	total, e3 := strconv.ParseFloat(strings.TrimSpace(parts[2]), 64)
	if e1 != nil || e2 != nil || e3 != nil {
		return 0, gpuRow{}, false
	}
	return idx, gpuRow{UsedMiB: used, TotalMiB: total}, true
}

// smiQueryOnce runs one nvidia-smi query (10s timeout, like run_cmd).
func smiQueryOnce() map[int]gpuRow {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "nvidia-smi",
		"--query-gpu=index,memory.used,memory.total", "--format=csv,noheader,nounits")
	out, err := cmd.Output()
	if err != nil {
		return nil
	}
	res := map[int]gpuRow{}
	for _, line := range strings.Split(string(out), "\n") {
		if idx, row, ok := parseSMILine(line); ok {
			res[idx] = row
		}
	}
	return res
}

func newGPUMonitor(queryFn func() map[int]gpuRow) *gpuMonitor {
	// Availability mirrors shutil.which("nvidia-smi") for the real
	// query; an injected query implies availability.
	available := true
	var streamStart gpuStreamStarter
	if queryFn == nil {
		available = smiAvailable()
		streamStart = defaultGPUStreamStarter
	}
	return &gpuMonitor{
		available:   available,
		queryFn:     queryFn,
		streamStart: streamStart,
		peakMiB:     map[int]float64{},
	}
}

func smiAvailable() bool {
	_, err := exec.LookPath("nvidia-smi")
	return err == nil
}

func (m *gpuMonitor) query() map[int]gpuRow {
	if !m.available {
		return nil
	}
	if m.queryFn == nil {
		return smiQueryOnce()
	}
	return m.queryFn()
}

func (m *gpuMonitor) sampleOnce() {
	snap := m.query()
	if len(snap) == 0 {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.samples++
	for idx, row := range snap {
		if row.UsedMiB > m.peakMiB[idx] {
			m.peakMiB[idx] = row.UsedMiB
		}
	}
}

func (m *gpuMonitor) readStream(stream *gpuStream, doneCh chan struct{}) {
	defer close(doneCh)
	scanner := bufio.NewScanner(stream.stdout)
	seen := map[int]bool{}
	for scanner.Scan() {
		idx, row, ok := parseSMILine(scanner.Text())
		if !ok {
			continue
		}
		m.mu.Lock()
		if len(seen) == 0 || seen[idx] {
			m.samples++
			clear(seen)
		}
		seen[idx] = true
		if row.UsedMiB > m.peakMiB[idx] {
			m.peakMiB[idx] = row.UsedMiB
		}
		m.mu.Unlock()
	}
	if stream.wait != nil {
		_ = stream.wait()
	} else {
		_ = stream.stdout.Close()
	}
}

func (m *gpuMonitor) start() {
	if !m.available || m.stopCh != nil {
		return
	}
	m.stopCh = make(chan struct{})
	m.doneCh = make(chan struct{})
	stopCh, doneCh := m.stopCh, m.doneCh
	if m.queryFn == nil {
		starter := m.streamStart
		if starter == nil {
			starter = defaultGPUStreamStarter
		}
		stream, err := starter()
		if err != nil || stream == nil || stream.stdout == nil {
			close(doneCh)
			return
		}
		m.stream = stream
		go m.readStream(stream, doneCh)
		return
	}
	go func() {
		defer close(doneCh)
		for {
			m.sampleOnce()
			select {
			case <-stopCh:
				return
			case <-time.After(50 * time.Millisecond):
			}
		}
	}()
}

func (m *gpuMonitor) stop() {
	if m.stopCh == nil {
		return
	}
	close(m.stopCh)
	doneCh := m.doneCh
	stream := m.stream
	m.stopCh = nil
	m.doneCh = nil
	m.stream = nil

	timeout := m.stopTimeout
	if timeout <= 0 {
		timeout = 2 * time.Second
	}
	if stream != nil {
		select {
		case <-doneCh:
			return
		default:
		}
		if stream.interrupt != nil {
			_ = stream.interrupt()
		}
		select {
		case <-doneCh:
			return
		case <-time.After(timeout):
		}
		if stream.kill != nil {
			_ = stream.kill()
		}
		select {
		case <-doneCh:
		case <-time.After(timeout):
			_ = stream.stdout.Close()
			<-doneCh
		}
		return
	}

	select {
	case <-doneCh:
	case <-time.After(timeout):
	}
}

func (m *gpuMonitor) snapshot() gpuMonitorResult {
	m.mu.Lock()
	defer m.mu.Unlock()
	peak := make(map[string]float64, len(m.peakMiB))
	for idx, v := range m.peakMiB {
		peak[strconv.Itoa(idx)] = v
	}
	return gpuMonitorResult{Available: m.available, PeakMiB: peak, Samples: m.samples}
}

// teardownVRAMMiB queries once and returns used MiB ordered by GPU
// index (the teardown gate expects [0, 0] on T4x2).
func (m *gpuMonitor) teardownVRAMMiB() []float64 {
	snap := m.query()
	if len(snap) == 0 {
		return []float64{}
	}
	idxs := make([]int, 0, len(snap))
	for idx := range snap {
		idxs = append(idxs, idx)
	}
	slices.Sort(idxs)
	out := make([]float64, 0, len(idxs))
	for _, idx := range idxs {
		out = append(out, snap[idx].UsedMiB)
	}
	return out
}

// psCleanCheck ports ps_clean_check: offenders are non-self processes
// whose comm/args match engine markers (ps/bash/sh/python skipped).
type psOffender struct {
	Pid  int    `json:"pid"`
	Comm string `json:"comm"`
	Args string `json:"args"`
}

type psCheckResult struct {
	Available bool         `json:"available"`
	Offenders []psOffender `json:"offenders"`
	Clean     bool         `json:"clean"`
}

type psRunner func() (string, error)

func defaultPSRunner() (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, "ps", "-eo", "pid=,comm=,args=").Output()
	if err != nil {
		return "", err
	}
	return string(out), nil
}

func psCleanCheck(backend string, selfPid int, run psRunner) psCheckResult {
	if run == nil {
		run = defaultPSRunner
	}
	out, err := run()
	if err != nil {
		return psCheckResult{Available: false, Offenders: []psOffender{}}
	}
	markers := map[string]bool{
		"t4x2-engine": true, "t4x2-llama-server": true,
		"llama-server": true, "dmon": true,
	}
	if backend != "" {
		base := backend
		if i := strings.LastIndexByte(base, '/'); i >= 0 {
			base = base[i+1:]
		}
		markers[base] = true
	}
	skipComm := map[string]bool{"ps": true, "bash": true, "sh": true, "python3": true, "python": true}
	offenders := []psOffender{}
	for _, line := range strings.Split(out, "\n") {
		fields := strings.Fields(line)
		if len(fields) < 2 {
			continue
		}
		pid, perr := strconv.Atoi(fields[0])
		if perr != nil || pid == selfPid {
			continue
		}
		comm := fields[1]
		if skipComm[comm] {
			continue
		}
		argsLine := strings.Join(fields[2:], " ")
		hit := markers[comm]
		if !hit && len(argsLine) > 0 {
			for m := range markers {
				if strings.HasPrefix(m, "llama") || strings.HasPrefix(m, "t4x2") {
					for _, tok := range strings.Fields(argsLine) {
						if tok == m {
							hit = true
							break
						}
					}
				}
				if hit {
					break
				}
			}
		}
		if hit {
			if len(argsLine) > 160 {
				argsLine = argsLine[:160]
			}
			offenders = append(offenders, psOffender{Pid: pid, Comm: comm, Args: argsLine})
		}
	}
	return psCheckResult{Available: true, Offenders: offenders, Clean: len(offenders) == 0}
}
