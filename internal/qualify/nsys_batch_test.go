package qualify

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"encoding/base64"
	"encoding/hex"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

func (f *fakeNsysExec) execBatch(script string) (string, error) {
	ni := strings.Index(script, "__KGRUN_NSYS_")
	pfx := script[ni : ni+strings.Index(script[ni:], "TRACE")]
	rem := nsysInlineBudgetBytes
	if ri := strings.Index(script, "rem="); ri >= 0 {
		var parsed int
		if _, err := fmt.Sscanf(script[ri+len("rem="):], "%d", &parsed); err == nil && parsed >= 0 {
			rem = parsed
		}
	}
	var out strings.Builder
	for _, tgt := range nsysBatchTargets {
		delete(f.tmpFiles, tgt.tmpPath)
		out.WriteString(pfx + tgt.key + "\n")
		content := f.files[tgt.remotePath]
		if content == "" {
			out.WriteString(nsysEmptyMarker + "\n")
			continue
		}
		var buf bytes.Buffer
		zw := gzip.NewWriter(&buf)
		if _, err := zw.Write([]byte(content)); err != nil {
			return "", err
		}
		if err := zw.Close(); err != nil {
			return "", err
		}
		b64 := base64.URLEncoding.EncodeToString(buf.Bytes())
		if len(b64) <= rem {
			rem -= len(b64)
			out.WriteString(nsysInlineMarker + b64 + "\n")
		} else {
			f.tmpFiles[tgt.tmpPath] = b64
			fmt.Fprintf(&out, "%s%d\n", nsysSizeMarker, len(b64))
		}
	}
	out.WriteString(pfx + "END\n")
	return out.String(), nil
}

func TestCollectRemoteNsysMultiChunkPopulatesWorkload(t *testing.T) {
	const chunkBytes = 64
	f := &fakeNsysExec{
		files: map[string]string{
			testNsysTracePath: testNsysTraceCSVWithPreamble(),
			testNsysAPIPath:   testNsysAPICSVWithPreamble(),
			testNsysMemPath:   testNsysMemCSVWithPreamble(),
		},
		chunkLimit: chunkBytes,
	}
	wl := &WorkloadArtifact{}
	collectRemoteNsysWith(context.Background(), f.exec, "kern-test", wl, 10, chunkBytes)
	if wl.Nsys == nil || !wl.Nsys.Available {
		t.Fatalf("expected populated Nsys summary, got %+v", wl.Nsys)
	}
	ns := wl.Nsys
	if ns.ComputeOverlapPct != 25 || ns.IdleBubblePct != 20 || ns.AllreducePct != 40 {
		t.Fatalf("unexpected overlap/idle/allreduce: %+v", ns)
	}
	if ns.HTODNS != 10 || ns.DTOHNS != 20 || ns.DTODNS != 30 {
		t.Fatalf("unexpected memcpy ns: htod=%d dtoh=%d dtod=%d", ns.HTODNS, ns.DTOHNS, ns.DTODNS)
	}
	if ns.EventSyncCalls != 40 || ns.GraphLaunchCalls != 80 || ns.MicroGraphsPerStep != 8 {
		t.Fatalf("unexpected api-sum fields: %+v", ns)
	}
	if ns.MemSizeBytes["[CUDA memcpy HtoD]"] != 10*1024*1024 || ns.MemSizeBytes["[CUDA memcpy DtoD]"] != 2*1024*1024 {
		t.Fatalf("unexpected mem_size_bytes: %+v", ns.MemSizeBytes)
	}
	if f.chunkCalls <= 2 {
		t.Fatalf("expected multi-chunk transfer (>2 chunks), got %d", f.chunkCalls)
	}
	if f.maxChunkLen > chunkBytes {
		t.Fatalf("max WS chunk response=%d exceeds limit %d", f.maxChunkLen, chunkBytes)
	}
	if f.cleanupCalls != 3 {
		t.Fatalf("cleanup calls=%d, want 3", f.cleanupCalls)
	}
}

// buildOversizedNsysTraceCSV generates a valid nsys GPU trace CSV whose
// gzip+base64 encoding exceeds the 1 MiB inline budget so chunked fallback triggers.
func buildOversizedNsysTraceCSV(t *testing.T) string {
	t.Helper()
	var b strings.Builder
	b.WriteString(`Generating SQLite file "/tmp/nsys-report-big.sqlite" from [/tmp/kgrun/state/profile.nsys-rep]` + "\n")
	b.WriteString("Start (ns),Duration (ns),Device Id,Memory Op,Name\n")
	// Add random hex suffixes to kernel names so gzip cannot compress below 1 MiB.
	var rnd [24]byte
	var ts int64 = 1000
	for i := 0; i < 30000; i++ {
		_, _ = rand.Read(rnd[:])
		dev := i & 1
		fmt.Fprintf(&b, "%d,100,%d,,gemm_compute_%s\n", ts, dev, hex.EncodeToString(rnd[:]))
		ts += 50
	}
	csv := b.String()
	b64 := gzipURLBase64(t, csv)
	if len(b64) <= nsysInlineBudgetBytes {
		t.Fatalf("synthetic oversized trace compressed to %d b64 bytes, want > %d", len(b64), nsysInlineBudgetBytes)
	}
	return csv
}

func TestRunLiveOversizedNsysFallsBackToChunksAndCleansTemp(t *testing.T) {
	bigTrace := buildOversizedNsysTraceCSV(t)
	apiCSV := testNsysAPICSVWithPreamble()
	memCSV := testNsysMemCSVWithPreamble()

	wantNsys, err := ParseNsysGPUTraceCSV(bigTrace, 32)
	if err != nil {
		t.Fatalf("ParseNsysGPUTraceCSV: %v", err)
	}
	if err := ParseNsysAPISumCSV(apiCSV, wantNsys, 32); err != nil {
		t.Fatalf("ParseNsysAPISumCSV: %v", err)
	}
	if err := ParseNsysMemSizeCSV(memCSV, wantNsys); err != nil {
		t.Fatalf("ParseNsysMemSizeCSV: %v", err)
	}

	vm := newSimulatedRemoteVM(map[string]string{
		testNsysTracePath: bigTrace,
		testNsysAPIPath:   apiCSV,
		testNsysMemPath:   memCSV,
	})
	client, kid, dials, maxFrame := newCountingVerifyTestJWS(t, 0, vm.handle(t))
	res, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		NsysMode:   "on",
	})
	if err != nil {
		t.Fatalf("Run live oversized nsys: %v", err)
	}
	if got := maxFrame.Load(); got >= 4<<20 {
		t.Fatalf("max WS frame bytes=%d, must stay strictly below 4 MiB", got)
	}
	if !reflect.DeepEqual(res.Workload.Nsys, wantNsys) {
		t.Fatalf("decoded Nsys mismatch:\n got=%+v\nwant=%+v", res.Workload.Nsys, wantNsys)
	}
	vm.mu.Lock()
	chunkCalls := vm.chunkCalls
	cleanupCnt := vm.cleanupCnt
	leftoverTemps := len(vm.tmpFiles)
	vm.mu.Unlock()
	if chunkCalls < 2 {
		t.Fatalf("expected >= 2 1 MiB chunk reads for oversized trace, got %d", chunkCalls)
	}
	if cleanupCnt != 1 {
		t.Fatalf("expected 1 folded cleanup for oversized trace, got %d", cleanupCnt)
	}
	if leftoverTemps != 0 {
		t.Fatalf("expected 0 leftover remote temp files, got %d", leftoverTemps)
	}
	// Total dials = 5 base + chunkCalls (no extra standalone cleanup dial, and small API/MEM were inline).
	wantDials := int64(5 + chunkCalls)
	if got := dials.Load(); got != wantDials {
		t.Fatalf("dials=%d, want %d (5 base + %d chunks with folded cleanup)", got, wantDials, chunkCalls)
	}
}

func TestBatchScriptsBashSyntaxAndExecution(t *testing.T) {
	if _, err := exec.LookPath("bash"); err != nil {
		t.Skip("bash not available")
	}
	scripts := map[string]string{
		"benchSuiteScript":         benchSuiteScript([]byte(`{"cold_prompt":"hi"}`), "/tmp/kgrun/bin/kgrun-vm-test"),
		"postBenchTelemetryScript": postBenchTelemetryScript("deadbeef01234567", "/tmp/kgrun/state/dmon.log"),
		"nsysBatchScript":          nsysBatchScript("deadbeef01234567", nsysInlineBudgetBytes),
		"nsysChunkFileScript":      nsysChunkFileScript("/tmp/kgrun/state/.nsys_trace.b64", 0, nsysChunkBytes, true),
	}
	for name, s := range scripts {
		cmd := exec.Command("bash", "-n")
		cmd.Stdin = strings.NewReader(s)
		if out, err := cmd.CombinedOutput(); err != nil {
			t.Fatalf("%s failed bash -n: %v\n%s", name, err, out)
		}
	}

	// Execute nsysBatchScript against real files in a temp dir:
	// trace exceeds a tight budget (persisted to temp), api fits inline, mem is missing.
	tmpState := t.TempDir()
	var traceBuf strings.Builder
	traceBuf.WriteString(testNsysTraceCSVWithPreamble())
	traceBuf.WriteByte('\n')
	var rnd [24]byte
	for i := 0; i < 40; i++ {
		_, _ = rand.Read(rnd[:])
		fmt.Fprintf(&traceBuf, "%d,50,0,,gemm_extra_%s\n", 300+i*100, hex.EncodeToString(rnd[:]))
	}
	traceCSV := traceBuf.String()
	apiCSV := testNsysAPICSVWithPreamble()
	if err := os.WriteFile(filepath.Join(tmpState, "nsys_gpu_trace.csv"), []byte(traceCSV), 0644); err != nil {
		t.Fatalf("write trace csv: %v", err)
	}
	if err := os.WriteFile(filepath.Join(tmpState, "nsys_api_sum.csv"), []byte(apiCSV), 0644); err != nil {
		t.Fatalf("write api csv: %v", err)
	}
	apiB64 := gzipURLBase64(t, apiCSV)
	// Use a budget comfortably above apiB64 (+ gzip filename header slack) and below traceCSV.
	budget := len(apiB64) + 128

	nonce := jws.ScriptNonce()
	pfx := "__KGRUN_NSYS_" + nonce + "_"
	script := strings.ReplaceAll(nsysBatchScript(nonce, budget), "/tmp/kgrun/state", tmpState)
	cmd := exec.Command("bash", "-c", script)
	outBytes, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("real bash nsysBatchScript failed: %v\n%s", err, outBytes)
	}
	sections := jws.SplitNonceSections(string(outBytes), pfx)

	_, traceSize, traceInline, traceHasSize := parseNsysSectionOutput(sections["TRACE"])
	if traceInline || !traceHasSize || traceSize <= int64(budget) {
		t.Fatalf("TRACE section: inline=%v hasSize=%v size=%d, want > %d\nraw=%q",
			traceInline, traceHasSize, traceSize, budget, sections["TRACE"])
	}
	tmpTraceBytes, err := os.ReadFile(filepath.Join(tmpState, ".nsys_trace.b64"))
	if err != nil {
		t.Fatalf("expected oversized trace temp file to exist: %v", err)
	}
	if int64(len(tmpTraceBytes)) != traceSize {
		t.Fatalf("temp trace b64 len=%d, want %d", len(tmpTraceBytes), traceSize)
	}
	decodedTrace, err := decodeNsysGzipBase64(string(tmpTraceBytes))
	if err != nil || decodedTrace != traceCSV {
		t.Fatalf("decoded temp trace mismatch: err=%v len=%d want=%d", err, len(decodedTrace), len(traceCSV))
	}

	gotAPIB64, _, apiInline, apiHasSize := parseNsysSectionOutput(sections["API"])
	if !apiInline || apiHasSize {
		t.Fatalf("API section: inline=%v hasSize=%v, want inline=true\nraw=%q", apiInline, apiHasSize, sections["API"])
	}
	decodedAPI, err := decodeNsysGzipBase64(gotAPIB64)
	if err != nil || decodedAPI != apiCSV {
		t.Fatalf("decoded inline API mismatch: err=%v got=%q", err, decodedAPI)
	}
	if _, err := os.Stat(filepath.Join(tmpState, ".nsys_api.b64")); !os.IsNotExist(err) {
		t.Fatalf("expected no temp file written for inline API payload, stat err=%v", err)
	}

	_, _, memInline, memHasSize := parseNsysSectionOutput(sections["MEM"])
	if memInline || memHasSize {
		t.Fatalf("MEM section should be empty, got inline=%v hasSize=%v raw=%q", memInline, memHasSize, sections["MEM"])
	}
}
