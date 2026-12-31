package qualify_test

import (
	"fmt"
	"runtime"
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

func TestParseNsysEdgeCases(t *testing.T) {
	t.Run("crlf_all_parsers", func(t *testing.T) {
		traceCSV := strings.Join([]string{
			`Generating SQLite file "/tmp/nsys-report-crlf.sqlite" from [/tmp/profile.nsys-rep]`,
			`WARNING: unmatched quote " in CRLF preamble`,
			"",
			"Start (ns),Duration (ns),Device Id,Memory Op,Name",
			"0,100,0,,gemm_allreduce",
			"50,100,1,,gemm_compute",
			"200,50,0,,gemm_compute",
			"0,10,0,HtoD,memcpy_htod",
			"0,20,0,DtoH,memcpy_dtoh",
			"0,30,0,DtoD,memcpy_dtod",
		}, "\r\n") + "\r\n"

		sum, err := qualify.ParseNsysGPUTraceCSV(traceCSV, 10)
		if err != nil {
			t.Fatalf("ParseNsysGPUTraceCSV CRLF: %v", err)
		}
		if sum.ComputeOverlapPct != 25 || sum.IdleBubblePct != 20 || sum.AllreducePct != 40 {
			t.Fatalf("unexpected CRLF trace summary: %+v", sum)
		}
		if sum.HTODNS != 10 || sum.DTOHNS != 20 || sum.DTODNS != 30 {
			t.Fatalf("unexpected CRLF memcpy ns: htod=%d dtoh=%d dtod=%d", sum.HTODNS, sum.DTOHNS, sum.DTODNS)
		}

		apiCSV := strings.Join([]string{
			`WARNING: unmatched quote " in CRLF preamble`,
			"Time (%),Total Time (ns),Num Calls,Name",
			"50,500,40,cudaEventSynchronize",
			"30,300,80,cudaGraphLaunch",
		}, "\r\n") + "\r\n"
		if err := qualify.ParseNsysAPISumCSV(apiCSV, sum, 10); err != nil {
			t.Fatalf("ParseNsysAPISumCSV CRLF: %v", err)
		}
		if sum.EventSyncCalls != 40 || sum.GraphLaunchCalls != 80 || sum.MicroGraphsPerStep != 8 {
			t.Fatalf("unexpected CRLF api sum: %+v", sum)
		}

		memCSV := strings.Join([]string{
			`WARNING: unmatched quote " in CRLF preamble`,
			"Operation,Total (MB)",
			"[CUDA memcpy HtoD],10",
			"[CUDA memcpy DtoD],2",
		}, "\r\n") + "\r\n"
		if err := qualify.ParseNsysMemSizeCSV(memCSV, sum); err != nil {
			t.Fatalf("ParseNsysMemSizeCSV CRLF: %v", err)
		}
		if sum.MemSizeBytes["[CUDA memcpy HtoD]"] != 10*1024*1024 || sum.MemSizeBytes["[CUDA memcpy DtoD]"] != 2*1024*1024 {
			t.Fatalf("unexpected CRLF MemSizeBytes: %+v", sum.MemSizeBytes)
		}
	})

	t.Run("header_only_csv", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			raw  string
		}{
			{name: "no_trailing_nl", raw: "Start (ns),Duration (ns),Name"},
			{name: "trailing_lf", raw: "Start (ns),Duration (ns),Name\n"},
			{name: "trailing_crlf_spaces", raw: "Start (ns),Duration (ns),Name\r\n  \r\n"},
			{name: "preamble_then_header_only", raw: "WARNING: unmatched \"\nStart (ns),Duration (ns),Name\n"},
		} {
			t.Run(tc.name, func(t *testing.T) {
				_, err := qualify.ParseNsysGPUTraceCSV(tc.raw, 10)
				if err == nil || !strings.Contains(err.Error(), "CSV has no data rows") {
					t.Fatalf("got err=%v, want error containing %q", err, "CSV has no data rows")
				}
			})
		}

		sum := &qualify.NsysSummary{}
		if err := qualify.ParseNsysAPISumCSV("Time (%),Num Calls,Name\r\n", sum, 10); err == nil || !strings.Contains(err.Error(), "CSV has no data rows") {
			t.Fatalf("ParseNsysAPISumCSV header-only: got err=%v, want CSV has no data rows", err)
		}
		if err := qualify.ParseNsysMemSizeCSV("Operation,Total (MB)\n", sum); err == nil || !strings.Contains(err.Error(), "CSV has no data rows") {
			t.Fatalf("ParseNsysMemSizeCSV header-only: got err=%v, want CSV has no data rows", err)
		}
	})

	t.Run("missing_required_columns", func(t *testing.T) {
		if _, err := qualify.ParseNsysGPUTraceCSV("Foo,Bar\n1,2\n", 10); err == nil || !strings.Contains(err.Error(), "missing required start/duration/name columns") {
			t.Fatalf("ParseNsysGPUTraceCSV missing cols: got err=%v", err)
		}
		sum := &qualify.NsysSummary{}
		if err := qualify.ParseNsysAPISumCSV("Foo,Bar\n1,2\n", sum, 10); err == nil || !strings.Contains(err.Error(), "missing name/calls columns") {
			t.Fatalf("ParseNsysAPISumCSV missing cols: got err=%v", err)
		}
		if err := qualify.ParseNsysMemSizeCSV("Foo,Bar\n1,2\n", sum); err == nil || !strings.Contains(err.Error(), "missing operation/total columns") {
			t.Fatalf("ParseNsysMemSizeCSV missing cols: got err=%v", err)
		}
	})

	t.Run("empty_and_malformed_after_header", func(t *testing.T) {
		if _, err := qualify.ParseNsysGPUTraceCSV("   \n\t\r\n", 10); err == nil || !strings.Contains(err.Error(), "empty nsys cuda_gpu_trace CSV") {
			t.Fatalf("empty trace: got err=%v", err)
		}
		malformed := "Start (ns),Duration (ns),Name\n0,100,\"unclosed quote\n"
		if _, err := qualify.ParseNsysGPUTraceCSV(malformed, 10); err == nil {
			t.Fatalf("expected error on malformed CSV row after header")
		}
	})
}

func buildSyntheticNsysTrace(targetBytes int) string {
	var b strings.Builder
	b.Grow(targetBytes + 256)
	b.WriteString("Generating SQLite file \"/tmp/nsys-report-bench.sqlite\" from [/tmp/kgrun/state/profile.nsys-rep]\n")
	b.WriteString("Processing [/tmp/kgrun/state/profile.nsys-rep] with [/opt/nvidia/nsight-systems/2025.3.1/host-linux-x64/reports/cuda_gpu_trace.py]...\n")
	b.WriteString("WARNING: unmatched quote \" in preamble\n\n")
	b.WriteString("Start (ns),Duration (ns),CorrId,GrdX,GrdY,GrdZ,BlkX,BlkY,BlkZ,Reg/Trd,StcSMem (MB),DymSMem (MB),Bytes (MB),Throughput (MBps),SrcMemKd,DstMemKd,Device,Ctx,GreenCtx,Strm,Name\n")

	kernels := []string{
		`"void cutlass::Kernel<cutlass::gemm::kernel::DefaultGemmUniversal>(cutlass::gemm::kernel::Params)"`,
		`"void flash_fwd_kernel<Flash_fwd_kernel_traits<128, 64, 64>>(Flash_fwd_params)"`,
		`"ncclDevKernel_AllReduce_Sum_f16_RING_LL(ncclDevKernelArgsStorage<4096ul>)"`,
		`"void rms_norm_f32_kernel<256>(const float*, const float*, float*, int)"`,
		`"[CUDA memcpy HtoD]"`,
		`"[CUDA memcpy DtoD]"`,
	}

	var ts int64 = 1_000_000_000
	for i := 0; b.Len() < targetBytes; i++ {
		dur := int64(8000 + (i%17)*500)
		dev := i & 1
		kname := kernels[i%len(kernels)]
		fmt.Fprintf(&b, "%d,%d,%d,128,1,1,256,1,1,32,0.000,0.016,,,,,NVIDIA Tesla T4 (%d),1,,7,%s\n",
			ts, dur, i+1, dev, kname)
		ts += 6000
	}
	return b.String()
}

func TestParseNsysGPUTraceAllocationRegression(t *testing.T) {
	trace := buildSyntheticNsysTrace(6_257_221)
	if len(trace) < 6_257_221 {
		t.Fatalf("synthetic trace too small: %d bytes", len(trace))
	}
	// Warm up once before measuring.
	sum, err := qualify.ParseNsysGPUTraceCSV(trace, 100)
	if err != nil {
		t.Fatalf("warmup ParseNsysGPUTraceCSV: %v", err)
	}
	if len(sum.ComputeMSByGPU) != 2 || sum.HTODNS == 0 || sum.DTODNS == 0 || sum.AllreducePct <= 0 {
		t.Fatalf("unexpected synthetic summary: %+v", sum)
	}

	runtime.GC()
	var m0, m1 runtime.MemStats
	runtime.ReadMemStats(&m0)
	sum, err = qualify.ParseNsysGPUTraceCSV(trace, 100)
	runtime.ReadMemStats(&m1)
	if err != nil {
		t.Fatalf("ParseNsysGPUTraceCSV: %v", err)
	}
	if len(sum.TopKernels) == 0 {
		t.Fatalf("expected non-empty TopKernels")
	}

	allocBytes := m1.TotalAlloc - m0.TotalAlloc
	// Baseline scanNsysCSV + ReadAll allocated ~51.36 MB (~8.2x trace size) on a 6.26 MB trace.
	// Streaming in place with ReuseRecord stays well under 5x trace size (~19.45 MB actual).
	maxBytes := uint64(len(trace) * 5)
	if allocBytes > maxBytes {
		t.Fatalf("ParseNsysGPUTraceCSV allocated %d bytes (%.2fx trace size), want <= %d bytes (5x trace size)",
			allocBytes, float64(allocBytes)/float64(len(trace)), maxBytes)
	}
}

func BenchmarkParseNsysGPUTraceCSV(b *testing.B) {
	trace := buildSyntheticNsysTrace(6_257_221)
	b.SetBytes(int64(len(trace)))
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		sum, err := qualify.ParseNsysGPUTraceCSV(trace, 100)
		if err != nil {
			b.Fatalf("ParseNsysGPUTraceCSV: %v", err)
		}
		if len(sum.ComputeMSByGPU) != 2 {
			b.Fatalf("unexpected GPU count: %d", len(sum.ComputeMSByGPU))
		}
	}
}

