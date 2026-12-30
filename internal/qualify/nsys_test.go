package qualify_test

import (
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func TestParseNsysGPUTraceOverlapAndExtras(t *testing.T) {
	// GPU0 runs [0,100], GPU1 runs [50,150] => union=150, intersect=50 => overlap=33.33%
	// Also includes a gap from 150..200 with a GPU0 kernel [200,250] => window=250, union=200 => idle_bubble=20%
	raw := `Start (ns),Duration (ns),Device Id,Memory Op,Name
0,100,0,,gemm_allreduce
50,100,1,,gemm_compute
200,50,0,,gemm_compute
0,10,0,HtoD,memcpy_htod
0,20,0,DtoH,memcpy_dtoh
0,30,0,DtoD,memcpy_dtod`

	sum, err := qualify.ParseNsysGPUTraceCSV(raw, 10)
	if err != nil {
		t.Fatalf("ParseNsysGPUTraceCSV: %v", err)
	}
	if !sum.Available || len(sum.ComputeMSByGPU) != 2 {
		t.Fatalf("unexpected summary: %+v", sum)
	}
	if sum.ComputeOverlapPct != 25 {
		t.Fatalf("ComputeOverlapPct=%v, want 25 (50/200)", sum.ComputeOverlapPct)
	}
	if sum.IdleBubblePct != 20 {
		t.Fatalf("IdleBubblePct=%v, want 20 (50/250)", sum.IdleBubblePct)
	}
	if sum.HTODNS != 10 || sum.DTOHNS != 20 || sum.DTODNS != 30 {
		t.Fatalf("unexpected memcpy ns: htod=%d dtoh=%d dtod=%d", sum.HTODNS, sum.DTOHNS, sum.DTODNS)
	}
	if sum.AllreducePct != 40 {
		t.Fatalf("AllreducePct=%v, want 40 (100/250)", sum.AllreducePct)
	}
	if len(sum.TopKernels) != 2 || sum.TopKernels[0].Name != "gemm_compute" {
		t.Fatalf("unexpected TopKernels: %+v", sum.TopKernels)
	}

	apiCSV := `Time (%),Total Time (ns),Num Calls,Name
50,500,40,cudaEventSynchronize
30,300,80,cudaGraphLaunch`
	if err := qualify.ParseNsysAPISumCSV(apiCSV, sum, 10); err != nil {
		t.Fatalf("ParseNsysAPISumCSV: %v", err)
	}
	if sum.EventSyncCalls != 40 || sum.GraphLaunchCalls != 80 || sum.MicroGraphsPerStep != 8 {
		t.Fatalf("unexpected api sum: %+v", sum)
	}

	memCSV := `Operation,Total (MB)
[CUDA memcpy HtoD],10
[CUDA memcpy DtoD],2`
	if err := qualify.ParseNsysMemSizeCSV(memCSV, sum); err != nil {
		t.Fatalf("ParseNsysMemSizeCSV: %v", err)
	}
	if sum.MemSizeBytes["[CUDA memcpy HtoD]"] != 10*1024*1024 {
		t.Fatalf("unexpected MemSizeBytes: %+v", sum.MemSizeBytes)
	}
}

func TestParseNsys202531PreambleScanner(t *testing.T) {
	traceCSV := strings.Join([]string{
		`Generating SQLite file "/tmp/nsys-report-abc123.sqlite" from [/tmp/kgrun/state/profile.nsys-rep]`,
		`Processing [/tmp/kgrun/state/profile.nsys-rep] with [/opt/nvidia/nsight-systems/2025.3.1/host-linux-x64/reports/cuda_gpu_trace.py]...`,
		"Start (ns),Duration (ns),Device Id,Memory Op,Name",
		"0,100,0,,gemm_allreduce",
		"50,100,1,,gemm_compute",
		"200,50,0,,gemm_compute",
		"0,10,0,HtoD,memcpy_htod",
		"0,20,0,DtoH,memcpy_dtoh",
		"0,30,0,DtoD,memcpy_dtod",
	}, "\n")

	sum, err := qualify.ParseNsysGPUTraceCSV(traceCSV, 10)
	if err != nil {
		t.Fatalf("ParseNsysGPUTraceCSV with preamble: %v", err)
	}
	if sum.ComputeOverlapPct != 25 || sum.IdleBubblePct != 20 || sum.AllreducePct != 40 {
		t.Fatalf("unexpected summary with preamble: %+v", sum)
	}
	if sum.HTODNS != 10 || sum.DTOHNS != 20 || sum.DTODNS != 30 {
		t.Fatalf("unexpected memcpy ns with preamble: htod=%d dtoh=%d dtod=%d", sum.HTODNS, sum.DTOHNS, sum.DTODNS)
	}
	if len(sum.ComputeMSByGPU) != 2 || len(sum.TopKernels) != 2 || sum.TopKernels[0].Name != "gemm_compute" {
		t.Fatalf("unexpected per-GPU/top kernels with preamble: %+v", sum)
	}

	apiCSV := strings.Join([]string{
		`Generating SQLite file "/tmp/nsys-report-def456.sqlite" from [/tmp/kgrun/state/profile.nsys-rep]`,
		`Processing [/tmp/kgrun/state/profile.nsys-rep] with [/opt/nvidia/nsight-systems/2025.3.1/host-linux-x64/reports/cuda_api_sum.py]...`,
		"",
		`NOTICE: report "cuda_api_sum": [csv] format selected`,
		`WARNING: unmatched quote " in preamble line`,
		`[info] Exporting cuda_api_sum to /tmp/kgrun/state/nsys_api_sum.csv`,
		"Time (%),Total Time (ns),Num Calls,Avg (ns),Med (ns),Min (ns),Max (ns),StdDev (ns),Name",
		"50.0,1000000,40,25000,25000,20000,30000,0,cudaEventSynchronize",
		"50.0,1000000,80,12500,12500,10000,15000,0,cudaGraphLaunch",
	}, "\n")
	if err := qualify.ParseNsysAPISumCSV(apiCSV, sum, 10); err != nil {
		t.Fatalf("ParseNsysAPISumCSV with preamble: %v", err)
	}
	if sum.EventSyncCalls != 40 || sum.GraphLaunchCalls != 80 || sum.MicroGraphsPerStep != 8 {
		t.Fatalf("unexpected api sum with preamble: %+v", sum)
	}

	memCSV := strings.Join([]string{
		`Generating SQLite file "/tmp/nsys-report-ghi789.sqlite" from [/tmp/kgrun/state/profile.nsys-rep]`,
		`Processing [/tmp/kgrun/state/profile.nsys-rep] with [/opt/nvidia/nsight-systems/2025.3.1/host-linux-x64/reports/cuda_gpu_mem_size_sum.py]...`,
		"",
		`NOTICE: report "cuda_gpu_mem_size_sum": [csv] format selected`,
		`WARNING: bracket [unbalanced quote " in preamble`,
		`[info] Exporting cuda_gpu_mem_size_sum to /tmp/kgrun/state/nsys_mem_size.csv`,
		"Time (%),Total Time (ns),Operations,Total (KB),Avg (KB),Min (KB),Max (KB),StdDev (KB),Operation",
		"50.0,1000000,1,1024,1024,1024,1024,0,[CUDA memcpy HtoD]",
		"50.0,1000000,1,512,512,512,512,0,[CUDA memcpy DtoD]",
	}, "\n")
	if err := qualify.ParseNsysMemSizeCSV(memCSV, sum); err != nil {
		t.Fatalf("ParseNsysMemSizeCSV with preamble: %v", err)
	}
	if sum.MemSizeBytes["[CUDA memcpy HtoD]"] != 1024*1024 || sum.MemSizeBytes["[CUDA memcpy DtoD]"] != 512*1024 {
		t.Fatalf("unexpected KB MemSizeBytes: %+v", sum.MemSizeBytes)
	}
}

func TestParseNsysMemSizeUnits(t *testing.T) {
	for _, tc := range []struct {
		name   string
		header string
		value  string
		want   int64
	}{
		{name: "bytes", header: "Operation,Total (B)", value: "4096", want: 4096},
		{name: "bytes_long", header: "Operation,Total (bytes)", value: "8192", want: 8192},
		{name: "kb", header: "Operation,Total (KB)", value: "4", want: 4 * 1024},
		{name: "mb", header: "Operation,Total (MB)", value: "2", want: 2 * 1024 * 1024},
		{name: "gb", header: "Operation,Total (GB)", value: "1", want: 1024 * 1024 * 1024},
	} {
		t.Run(tc.name, func(t *testing.T) {
			sum := &qualify.NsysSummary{}
			csv := tc.header + "\n[CUDA memcpy HtoD]," + tc.value
			if err := qualify.ParseNsysMemSizeCSV(csv, sum); err != nil {
				t.Fatalf("ParseNsysMemSizeCSV: %v", err)
			}
			if got := sum.MemSizeBytes["[CUDA memcpy HtoD]"]; got != tc.want {
				t.Fatalf("MemSizeBytes=%d, want %d", got, tc.want)
			}
		})
	}
}
