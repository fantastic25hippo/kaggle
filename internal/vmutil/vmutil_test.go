package vmutil

import (
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"testing"
)

func TestJSONAndNumericHelpers(t *testing.T) {
	if f, ok := FiniteFloat(json.Number("12.5")); !ok || f != 12.5 {
		t.Fatalf("FiniteFloat(json.Number)=%v,%v", f, ok)
	}
	if _, ok := FiniteFloat(math.NaN()); ok {
		t.Fatal("NaN must not be finite")
	}
	if _, ok := FiniteFloat(true); ok {
		t.Fatal("bool must not be finite number")
	}
	if n, ok := Int64(float64(42)); !ok || n != 42 {
		t.Fatalf("Int64(42.0)=%v,%v", n, ok)
	}
	if _, ok := Int64(42.5); ok {
		t.Fatal("42.5 must not convert to Int64")
	}
	m := map[string]any{"b": true, "x": json.Number("7")}
	if got := FirstInt(m, "b", "x"); got == nil || *got != 7 {
		t.Fatalf("FirstInt=%v want 7", got)
	}
	obj := DecodeObjectAt(`prefix {"a":1,"b":"ok"} trailing`, 7)
	if obj == nil || obj["b"] != "ok" {
		t.Fatalf("DecodeObjectAt=%v", obj)
	}
}

func TestParseMoeAndDumpLines(t *testing.T) {
	log := "noise\n" +
		`T4X2_OBS_MOE_PP {"global_hits":3}` + "\n" +
		`T4X2_OBS_MOE_TG {"phase":"decode","global_hits":9}` + "\n" +
		`T4X2_LAYER_TAP {"layer":2,"values":[1.0]}` + "\n"
	moes := ParseMoeLines(log)
	if len(moes) != 2 || moes[0]["phase"] != "pp" || moes[1]["phase"] != "tg" {
		t.Fatalf("moes=%v", moes)
	}
	dumps := ParseDumpLines(log)
	if len(dumps) != 1 || dumps[0]["layer"] != float64(2) {
		t.Fatalf("dumps=%v", dumps)
	}
}

func TestSummarizeNsysFiles(t *testing.T) {
	dir := t.TempDir()
	tracePath := filepath.Join(dir, "trace.csv")
	apiPath := filepath.Join(dir, "api.csv")
	memPath := filepath.Join(dir, "mem.csv")
	if err := os.WriteFile(tracePath, []byte("Start (ns),Duration (ns),Device Id,Memory Op,Name\n0,100,0,,gemm_allreduce\n50,100,1,,gemm_compute\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(apiPath, []byte("Time (%),Total Time (ns),Num Calls,Name\n50,500,10,cudaEventSynchronize\n30,300,40,cudaGraphLaunch\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(memPath, []byte("Operation,Total (MB)\n[CUDA memcpy HtoD],4\n"), 0o644); err != nil {
		t.Fatal(err)
	}
	sum, err := SummarizeNsysFiles(tracePath, apiPath, memPath, 10)
	if err != nil {
		t.Fatalf("SummarizeNsysFiles: %v", err)
	}
	if sum == nil || !sum.Available || sum.EventSyncCalls != 10 || sum.GraphLaunchCalls != 40 || sum.MicroGraphsPerStep != 4 {
		t.Fatalf("unexpected summary: %+v", sum)
	}
	if sum.MemSizeBytes["[CUDA memcpy HtoD]"] != 4*1024*1024 {
		t.Fatalf("MemSizeBytes=%v", sum.MemSizeBytes)
	}
	missing, err := SummarizeNsysFiles(filepath.Join(dir, "absent.csv"), "", "", 10)
	if err != nil || missing != nil {
		t.Fatalf("missing trace: sum=%v err=%v", missing, err)
	}
	peaks, err := ParsePeakVRAMPerGPU("100,200\n150,180\n")
	if err != nil || !reflect.DeepEqual(peaks, []int{150, 200}) {
		t.Fatalf("peaks=%v err=%v", peaks, err)
	}
}
