package verify_test

import (
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/verify"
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

	sum, err := verify.ParseNsysGPUTraceCSV(raw, 10)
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
	if err := verify.ParseNsysAPISumCSV(apiCSV, sum, 10); err != nil {
		t.Fatalf("ParseNsysAPISumCSV: %v", err)
	}
	if sum.EventSyncCalls != 40 || sum.GraphLaunchCalls != 80 || sum.MicroGraphsPerStep != 8 {
		t.Fatalf("unexpected api sum: %+v", sum)
	}

	memCSV := `Operation,Total (MB)
[CUDA memcpy HtoD],10
[CUDA memcpy DtoD],2`
	if err := verify.ParseNsysMemSizeCSV(memCSV, sum); err != nil {
		t.Fatalf("ParseNsysMemSizeCSV: %v", err)
	}
	if sum.MemSizeBytes["[CUDA memcpy HtoD]"] != 10*1024*1024 {
		t.Fatalf("unexpected MemSizeBytes: %+v", sum.MemSizeBytes)
	}
}
