package main

import (
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"syscall"
	"time"
)

// probeSys ports the sys/disk part of collect's inlineProbePython:
// RLIMIT_MEMLOCK plus, when an input file >= 16 MiB exists under the
// input root, a 16 MiB sequential read and 4 KiB / 256 KiB random-read
// benchmarks (pread offsets (i*1MiB) % (16MiB-size)). Output JSON
// matches collect.probeOutput's sys fields; CUDA fields stay zero
// (kgrun-vm has no CUDA). Fail-open: always exit 0 with JSON.
type probeSysResult struct {
	P2PMatrix          [][]bool `json:"p2p_matrix"`
	RLimitMemlockBytes int64    `json:"rlimit_memlock_bytes"`
	CUDAPinnedMaxMiB   int      `json:"cuda_pinned_max_mib"`
	InputSeqReadMiBS   float64  `json:"input_seq_read_mib_s"`
	InputRand4KMiBS    float64  `json:"input_rand_4k_mib_s"`
	InputRand256KMiBS  float64  `json:"input_rand_256k_mib_s"`
	InputFile          string   `json:"input_file,omitempty"`
}

const (
	probeMinFileBytes = 16 << 20
	probeWindowBytes  = 16 << 20
)

const rlimitMemlock = 8 // RLIMIT_MEMLOCK on linux

func memlockLimit() int64 {
	var rlim syscall.Rlimit
	if err := syscall.Getrlimit(rlimitMemlock, &rlim); err != nil {
		return 0
	}
	return int64(rlim.Cur) //nolint:gosec // rlimit uint64 maps to signed JSON field (RLIM_INFINITY -> -1)
}

func round2(x float64) float64 { return math.Round(x*100) / 100 }

func mibPerSec(nbytes int64, elapsed time.Duration) float64 {
	secs := elapsed.Seconds()
	if secs < 1e-6 {
		secs = 1e-6
	}
	return round2((float64(nbytes) / 1048576.0) / secs)
}

// findProbeTarget mirrors the Python os.walk first-file >= 16 MiB.
func findProbeTarget(root string) string {
	var target string
	_ = filepath.WalkDir(root, func(p string, d os.DirEntry, err error) error { //nolint:gosec // walks operator-configured Kaggle input directory
		if err != nil || target != "" {
			return nil
		}
		if d.IsDir() {
			return nil
		}
		if info, ierr := d.Info(); ierr == nil && info.Size() >= probeMinFileBytes {
			target = p
			return filepath.SkipAll
		}
		return nil
	})
	return target
}

func probeSys(inputRoot string) probeSysResult {
	res := probeSysResult{P2PMatrix: [][]bool{}}
	res.RLimitMemlockBytes = memlockLimit()
	target := findProbeTarget(inputRoot)
	if target == "" {
		return res
	}
	f, err := os.Open(target) //nolint:gosec // opens discovered input file for sequential read benchmark
	if err != nil {
		return res
	}
	defer f.Close() //nolint:errcheck // best-effort close of read-only sysfs file
	res.InputFile = target
	buf := make([]byte, probeWindowBytes)
	start := time.Now()
	n, _ := f.ReadAt(buf, 0) // sequential 16 MiB read (pread at 0)
	res.InputSeqReadMiBS = mibPerSec(int64(n), time.Since(start))
	for _, bench := range []struct {
		label string
		size  int
		count int
	}{
		{"rand4k", 4096, 64},
		{"rand256k", 262144, 16},
	} {
		small := make([]byte, bench.size)
		start = time.Now()
		var total int64
		for i := 0; i < bench.count; i++ {
			off := int64(i*1048576) % (probeWindowBytes - int64(bench.size))
			if m, _ := f.ReadAt(small, off); m > 0 {
				total += int64(m)
			}
		}
		rate := mibPerSec(total, time.Since(start))
		if bench.label == "rand4k" {
			res.InputRand4KMiBS = rate
		} else {
			res.InputRand256KMiBS = rate
		}
	}
	return res
}

func runProbeSys(args []string, stdout, stderr io.Writer) int {
	inputRoot := "/kaggle/input"
	for i := 0; i < len(args); i++ {
		switch {
		case args[i] == "-h" || args[i] == "--help":
			fmt.Fprintln(stdout, "usage: kgrun-vm probe-sys [--input-root dir]")
			return 0
		case args[i] == "--input-root" && i+1 < len(args):
			inputRoot = args[i+1]
			i++
		case len(args[i]) > len("--input-root=") && args[i][:len("--input-root=")] == "--input-root=":
			inputRoot = args[i][len("--input-root="):]
		default:
			fmt.Fprintf(stderr, "kgrun-vm probe-sys: unknown arg %q\n", args[i])
			return 2
		}
	}
	res := probeSys(inputRoot)
	_ = json.NewEncoder(stdout).Encode(res)
	return 0 // fail-open
}
