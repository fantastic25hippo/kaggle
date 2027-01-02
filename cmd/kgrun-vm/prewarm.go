package main

import (
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"unsafe"
)

// Prewarm ports the former supervisor PrewarmScript exactly, in pure Go:
// cgroup/meminfo headroom gate (default 5 GiB), 16-page mmap+mincore
// residency sample (>=90% resident => skip), then N=32 separate-fd
// 8 MiB pread streaming. Fail-open: errors never abort boot.
const (
	defaultHeadroomBytes    = 5 << 30
	prewarmChunkBytes       = 8 << 20
	prewarmWorkers          = 32
	prewarmSamplePages      = 16
	defaultPrewarmStatePath = "/tmp/kgrun/state/prewarm.json"
)

type prewarmConfig struct {
	cgroupStat    string
	cgroupMax     string
	cgroupCurrent string
	meminfoPath   string
	headroom      int64
	// residentFn is injectable for tests; nil means real mmap/mincore.
	residentFn func(path string, size int64) (resident, sampled int, err error)
}

func defaultPrewarmConfig() prewarmConfig {
	headroom := int64(defaultHeadroomBytes)
	if v := os.Getenv("KGRUN_PREWARM_HEADROOM_BYTES"); v != "" {
		if n, err := strconv.ParseInt(v, 10, 64); err == nil {
			headroom = n
		}
	}
	return prewarmConfig{
		cgroupStat:    "/sys/fs/cgroup/memory.stat",
		cgroupMax:     "/sys/fs/cgroup/memory.max",
		cgroupCurrent: "/sys/fs/cgroup/memory.current",
		meminfoPath:   "/proc/meminfo",
		headroom:      headroom,
	}
}

type prewarmSummary struct {
	Path              string `json:"path"`
	Size              int64  `json:"size"`
	TargetBytes       int64  `json:"target_bytes"`
	Partial           bool   `json:"partial,omitempty"`
	Skipped           string `json:"skipped,omitempty"`
	Error             string `json:"error,omitempty"`
	HeadroomBytes     int64  `json:"headroom_bytes"`
	AvailableBytes    int64  `json:"available_bytes,omitempty"`
	HasAvailable      bool   `json:"has_available"`
	SampledPages      int    `json:"sampled_pages,omitempty"`
	ResidentPages     int    `json:"resident_pages,omitempty"`
	Workers           int    `json:"workers,omitempty"`
	Chunks            int    `json:"chunks,omitempty"`
	BytesRead         int64  `json:"bytes_read"`
	PreadCalls        int64  `json:"pread_calls"`
	DistinctWorkerFds int    `json:"distinct_worker_fds,omitempty"`
}

// availableBytes mirrors the Python: cgroup v2 available =
// max(0, max - max(0, current-inactive_file)) when both parse as
// digits, plus MemAvailable from meminfo; the gate uses min(avails)
// (0 when neither source is readable).
func (c prewarmConfig) availableBytes() (int64, bool) {
	var avails []int64
	var inactive int64
	if data, err := os.ReadFile(c.cgroupStat); err == nil {
		for _, ln := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(ln, "inactive_file ") {
				if f := strings.Fields(ln); len(f) == 2 {
					if n, err := strconv.ParseInt(f[1], 10, 64); err == nil {
						inactive = n
					}
				}
			}
		}
	}
	maxRaw, err1 := os.ReadFile(c.cgroupMax)
	curRaw, err2 := os.ReadFile(c.cgroupCurrent)
	if err1 == nil && err2 == nil {
		cm, cc := strings.TrimSpace(string(maxRaw)), strings.TrimSpace(string(curRaw))
		if isAllDigits(cm) && isAllDigits(cc) {
			maxV, _ := strconv.ParseInt(cm, 10, 64)
			curV, _ := strconv.ParseInt(cc, 10, 64)
			used := curV - inactive
			if used < 0 {
				used = 0
			}
			avail := maxV - used
			if avail < 0 {
				avail = 0
			}
			avails = append(avails, avail)
		}
	}
	if data, err := os.ReadFile(c.meminfoPath); err == nil {
		for _, ln := range strings.Split(string(data), "\n") {
			if strings.HasPrefix(ln, "MemAvailable:") {
				if f := strings.Fields(ln); len(f) >= 2 {
					if n, err := strconv.ParseInt(f[1], 10, 64); err == nil {
						avails = append(avails, n*1024)
					}
				}
				break
			}
		}
	}
	if len(avails) == 0 {
		return 0, false
	}
	min := avails[0]
	for _, v := range avails[1:] {
		if v < min {
			min = v
		}
	}
	return min, true
}

func isAllDigits(s string) bool {
	if s == "" {
		return false
	}
	for _, r := range s {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

// realResidency samples up to 16 pages spread across the file via
// mmap(PROT_READ, MAP_SHARED) + SYS_MINCORE, like the Python.
func realResidency(path string, size int64) (resident, sampled int, err error) {
	page := int64(os.Getpagesize())
	pages := (size + page - 1) / page
	n := int64(prewarmSamplePages)
	if pages < n {
		n = pages
	}
	if n <= 0 {
		return 0, 0, nil
	}
	fd, err := syscall.Open(path, syscall.O_RDONLY, 0)
	if err != nil {
		return 0, 0, err
	}
	defer syscall.Close(fd) //nolint:errcheck // best-effort close of read-only prewarm fd
	var vec [1]byte
	for i := int64(0); i < n; i++ {
		var off int64
		if n > 1 {
			off = (i * (pages - 1) / (n - 1)) * page
		}
		addr, mErr := syscall.Mmap(fd, off, int(page), syscall.PROT_READ, syscall.MAP_SHARED)
		if mErr != nil || len(addr) == 0 {
			continue
		}
		sampled++
		_, _, errno := syscall.Syscall(syscall.SYS_MINCORE,
			uintptr(unsafe.Pointer(&addr[0])), uintptr(page), //nolint:gosec // required by Linux mincore(2) syscall
			uintptr(unsafe.Pointer(&vec))) //nolint:gosec // required by Linux mincore(2) syscall
		if errno == 0 && vec[0]&1 != 0 {
			resident++
		}
		_ = syscall.Munmap(addr)
	}
	return resident, sampled, nil
}

// prewarmFile runs the full gate + streaming pread and returns the
// JSON summary. Errors are recorded in Summary.Error (fail-open),
// mirroring the Python `except Exception: pass`.
func prewarmFile(path string, cfg prewarmConfig) prewarmSummary {
	sum := prewarmSummary{Path: path, HeadroomBytes: cfg.headroom}
	fi, err := os.Stat(path) //nolint:gosec // operator-specified model file path for page-cache prewarm
	if err != nil {
		sum.Error = err.Error()
		return sum
	}
	size := fi.Size()
	sum.Size = size
	if size <= 0 {
		return sum
	}
	avail, has := cfg.availableBytes()
	sum.AvailableBytes, sum.HasAvailable = avail, has
	gate := int64(0)
	if has {
		gate = avail
	}
	if gate <= cfg.headroom {
		sum.Skipped = "headroom"
		return sum
	}
	targetBytes := size
	if budget := gate - cfg.headroom; budget < targetBytes {
		targetBytes = budget
	}
	sum.TargetBytes = targetBytes
	sum.Partial = targetBytes < size
	residentFn := cfg.residentFn
	if residentFn == nil {
		residentFn = realResidency
	}
	res, sampled, err := residentFn(path, targetBytes)
	if err != nil {
		sum.Error = err.Error()
		return sum
	}
	sum.ResidentPages, sum.SampledPages = res, sampled
	if sampled > 0 && res*10 >= sampled*9 {
		sum.Skipped = "resident"
		return sum
	}
	chunk := int64(prewarmChunkBytes)
	nChunks := int((targetBytes + chunk - 1) / chunk)
	workers := nChunks
	if workers > prewarmWorkers {
		workers = prewarmWorkers
	}
	if workers < 1 {
		workers = 1
	}
	sum.Chunks, sum.Workers = nChunks, workers
	var bytesRead, preadCalls atomic.Int64
	var fdMu sync.Mutex
	fds := map[uintptr]bool{}
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func(w int) {
			defer wg.Done()
			f, err := os.Open(path) //nolint:gosec // separate fd per worker for operator-specified model file
			if err != nil {
				return
			}
			defer f.Close() //nolint:errcheck // best-effort close of read-only prewarm file
			fdMu.Lock()
			fds[f.Fd()] = true
			fdMu.Unlock()
			buf := make([]byte, 1<<20)
			for c := w; c < nChunks; c += workers {
				off := int64(c) * chunk
				rem := targetBytes - off
				if rem > chunk {
					rem = chunk
				}
				for rem > 0 {
					want := int64(len(buf))
					if rem < want {
						want = rem
					}
					n, rErr := f.ReadAt(buf[:want], off)
					preadCalls.Add(1)
					if n > 0 {
						bytesRead.Add(int64(n))
						off += int64(n)
						rem -= int64(n)
					}
					if rErr != nil {
						if rErr == io.EOF {
							break
						}
						return
					}
				}
			}
		}(w)
	}
	wg.Wait()
	sum.BytesRead = bytesRead.Load()
	sum.PreadCalls = preadCalls.Load()
	fdMu.Lock()
	sum.DistinctWorkerFds = len(fds)
	fdMu.Unlock()
	return sum
}

func prewarmStatePath() string {
	if v := os.Getenv("KGRUN_PREWARM_STATE_PATH"); v != "" {
		return v
	}
	return defaultPrewarmStatePath
}

func writePrewarmState(path string, data []byte) {
	if path == "" {
		return
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o750); err != nil {
		return
	}
	tmp, err := os.CreateTemp(dir, ".prewarm-*.tmp")
	if err != nil {
		return
	}
	tmpPath := tmp.Name()
	_, wErr := tmp.Write(data)
	cErr := tmp.Close()
	if wErr != nil || cErr != nil {
		_ = os.Remove(tmpPath)
		return
	}
	if err := os.Rename(tmpPath, path); err != nil {
		_ = os.Remove(tmpPath)
	}
}

func runPrewarm(args []string, stdout, stderr io.Writer) int {
	var path string
	for _, a := range args {
		switch {
		case a == "-h" || a == "--help":
			fmt.Fprintln(stdout, "usage: kgrun-vm prewarm <path>")
			return 0
		case strings.HasPrefix(a, "-"):
			fmt.Fprintf(stderr, "kgrun-vm prewarm: unknown flag %q\n", a)
			return 2
		case path == "":
			path = a
		default:
			fmt.Fprintf(stderr, "kgrun-vm prewarm: unexpected arg %q\n", a)
			return 2
		}
	}
	if path == "" {
		fmt.Fprintln(stderr, "usage: kgrun-vm prewarm <path>")
		return 2
	}
	sum := prewarmFile(path, defaultPrewarmConfig())
	if data, err := json.Marshal(sum); err == nil {
		data = append(data, '\n')
		_, _ = stdout.Write(data)
		writePrewarmState(prewarmStatePath(), data)
	}
	return 0 // fail-open: prewarm never aborts boot
}
