package qualify

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/binary"
	"fmt"
	"hash/crc32"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestParsePeakVRAMPerGPU(t *testing.T) {
	peaks, err := ParsePeakVRAMPerGPU("11000,11500\n\n12500,12400\n12300,12600\nbad,1\n1,2,3\n")
	if err != nil {
		t.Fatalf("ParsePeakVRAMPerGPU: %v", err)
	}
	if !reflect.DeepEqual(peaks, []int{12500, 12600}) {
		t.Fatalf("peaks=%v, want [12500 12600]", peaks)
	}
	if _, err := ParsePeakVRAMPerGPU("\n  \nnot-a-number\n"); err == nil {
		t.Fatalf("expected error when no valid VRAM samples")
	}
}

func TestVRAMSamplerScripts(t *testing.T) {
	start := vramSamplerStartScript
	for _, want := range []string{"nohup", "nvidia-smi --query-gpu=memory.used", "paste -sd, -", "/tmp/kgrun/state/vram_peak.log", "/tmp/kgrun/state/vram_peak.pid"} {
		if !strings.Contains(start, want) {
			t.Fatalf("VRAM sampler start script missing %q", want)
		}
	}
	if !strings.Contains(vramSamplerStopScript, "/tmp/kgrun/state/vram_peak.pid") || !strings.Contains(vramSamplerStopScript, "kill") {
		t.Fatalf("VRAM sampler stop script must safely kill sampler via pidfile")
	}
	if !strings.Contains(vramSamplerReadScript, "/tmp/kgrun/state/vram_peak.log") {
		t.Fatalf("VRAM sampler read script must cat vram_peak.log")
	}
}

const (
	testNsysTracePath = "/tmp/kgrun/state/nsys_gpu_trace.csv"
	testNsysAPIPath   = "/tmp/kgrun/state/nsys_api_sum.csv"
	testNsysMemPath   = "/tmp/kgrun/state/nsys_mem_size.csv"
)

func testNsysTraceCSVWithPreamble() string {
	return strings.Join([]string{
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
}

func testNsysAPICSVWithPreamble() string {
	return strings.Join([]string{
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
}

func testNsysMemCSVWithPreamble() string {
	return strings.Join([]string{
		`Generating SQLite file "/tmp/nsys-report-ghi789.sqlite" from [/tmp/kgrun/state/profile.nsys-rep]`,
		`Processing [/tmp/kgrun/state/profile.nsys-rep] with [/opt/nvidia/nsight-systems/2025.3.1/host-linux-x64/reports/cuda_gpu_mem_size_sum.py]...`,
		"",
		`NOTICE: report "cuda_gpu_mem_size_sum": [csv] format selected`,
		`WARNING: bracket [unbalanced quote " in preamble`,
		`[info] Exporting cuda_gpu_mem_size_sum to /tmp/kgrun/state/nsys_mem_size.csv`,
		"Operation,Total (MB)",
		"[CUDA memcpy HtoD],10",
		"[CUDA memcpy DtoD],2",
	}, "\n")
}

var nsysChunkScriptRe = regexp.MustCompile(`^tail -c \+(\d+) \S+ \| head -c (\d+)$`)

type fakeNsysExec struct {
	mu           sync.Mutex
	files        map[string]string
	tmpB64       string
	chunkCalls   int
	cleanupCalls int
	maxChunkLen  int
	chunkLimit   int
}

func (f *fakeNsysExec) exec(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	trimmed := strings.TrimSpace(script)
	switch {
	case strings.Contains(script, "NSYS_GZ_B64_SIZE:"):
		for p, content := range f.files {
			if !strings.Contains(script, p) {
				continue
			}
			if content == "" {
				f.tmpB64 = ""
				return "NSYS_EMPTY\n", nil
			}
			var buf bytes.Buffer
			zw := gzip.NewWriter(&buf)
			if _, err := zw.Write([]byte(content)); err != nil {
				return "", err
			}
			if err := zw.Close(); err != nil {
				return "", err
			}
			f.tmpB64 = base64.URLEncoding.EncodeToString(buf.Bytes())
			return fmt.Sprintf("NSYS_GZ_B64_SIZE:%d\n", len(f.tmpB64)), nil
		}
		f.tmpB64 = ""
		return "NSYS_EMPTY\n", nil
	case strings.HasPrefix(trimmed, "tail -c +"):
		m := nsysChunkScriptRe.FindStringSubmatch(trimmed)
		if m == nil {
			return "", fmt.Errorf("unexpected chunk script: %q", script)
		}
		var start, count int
		if _, err := fmt.Sscanf(m[1], "%d", &start); err != nil {
			return "", err
		}
		if _, err := fmt.Sscanf(m[2], "%d", &count); err != nil {
			return "", err
		}
		if f.chunkLimit > 0 && count > f.chunkLimit {
			return "", fmt.Errorf("chunk request %d exceeds limit %d", count, f.chunkLimit)
		}
		off := start - 1
		if off < 0 || off > len(f.tmpB64) {
			return "", fmt.Errorf("chunk offset %d out of range for %d bytes", off, len(f.tmpB64))
		}
		end := off + count
		if end > len(f.tmpB64) {
			end = len(f.tmpB64)
		}
		chunk := f.tmpB64[off:end]
		f.chunkCalls++
		if len(chunk) > f.maxChunkLen {
			f.maxChunkLen = len(chunk)
		}
		if f.chunkLimit > 0 && len(chunk) > f.chunkLimit {
			return "", fmt.Errorf("chunk response %d exceeds limit %d", len(chunk), f.chunkLimit)
		}
		return chunk, nil
	case strings.Contains(script, "rm -f"):
		f.cleanupCalls++
		f.tmpB64 = ""
		return "", nil
	default:
		return "", fmt.Errorf("unexpected nsys script: %q", script)
	}
}

func TestFetchRemoteNsysCSVMultiChunkGzipBase64(t *testing.T) {
	if nsysChunkBytes != 1<<20 {
		t.Fatalf("nsysChunkBytes=%d, want 1 MiB", nsysChunkBytes)
	}
	prep := nsysPrepareScript(testNsysTracePath)
	for _, want := range []string{
		"gzip -c", "base64 -w 0", "tr '+/' '-_'", "/tmp/kgrun/state/.nsys_chunk.b64",
		"NSYS_GZ_B64_SIZE:", "NSYS_EMPTY", "rm -f",
	} {
		if !strings.Contains(prep, want) {
			t.Fatalf("prepare script missing %q:\n%s", want, prep)
		}
	}
	chunkScript := nsysChunkScript(0, nsysChunkBytes)
	if !strings.Contains(chunkScript, "tail -c +1") || !strings.Contains(chunkScript, "head -c 1048576") {
		t.Fatalf("unexpected chunk script: %q", chunkScript)
	}
	traceCSV := testNsysTraceCSVWithPreamble()
	const chunkBytes = 64
	f := &fakeNsysExec{
		files:      map[string]string{testNsysTracePath: traceCSV},
		chunkLimit: chunkBytes,
	}
	got, err := fetchRemoteNsysCSVWith(context.Background(), f.exec, "kern-test", testNsysTracePath, chunkBytes, 0, 0)
	if err != nil {
		t.Fatalf("fetchRemoteNsysCSVWith: %v", err)
	}
	if got != traceCSV {
		t.Fatalf("transferred CSV mismatch:\n got=%q\nwant=%q", got, traceCSV)
	}
	if f.chunkCalls <= 2 {
		t.Fatalf("expected > 2 chunks, got %d", f.chunkCalls)
	}
	if f.maxChunkLen > chunkBytes || f.maxChunkLen == 0 {
		t.Fatalf("max chunk len=%d, want 1..%d", f.maxChunkLen, chunkBytes)
	}
	if f.cleanupCalls != 1 {
		t.Fatalf("cleanup calls=%d, want 1", f.cleanupCalls)
	}

	// Simple fake JWS mocks may return plain CSV directly from the prepare command.
	plainExec := func(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
		if strings.Contains(script, "nsys_gpu_trace.csv") {
			return traceCSV, nil
		}
		return "", nil
	}
	got, err = fetchRemoteNsysCSVWith(context.Background(), plainExec, "kern-test", testNsysTracePath, chunkBytes, 0, 0)
	if err != nil || got != traceCSV {
		t.Fatalf("plain CSV compatibility failed: err=%v got=%q", err, got)
	}

	empty := &fakeNsysExec{files: map[string]string{testNsysTracePath: ""}}
	got, err = fetchRemoteNsysCSVWith(context.Background(), empty.exec, "kern-test", testNsysTracePath, chunkBytes, 0, 0)
	if err != nil || got != "" {
		t.Fatalf("missing/empty file: err=%v got=%q", err, got)
	}
}

func gzipWithStdBase64JwePrefix(t *testing.T, payload string) []byte {
	t.Helper()
	// /k/123/abc is 10 base64 chars; pad to 12 chars (9 raw bytes) and place it
	// in a gzip FEXTRA header field at byte offset 12 (a multiple of 3). The
	// gzip stream's standard base64 then contains /k/123/abc while the
	// decompressed payload stays clean.
	prefix, err := base64.StdEncoding.DecodeString("/k/123/abcAA")
	if err != nil {
		t.Fatalf("decode base64 prefix: %v", err)
	}
	raw := []byte(payload)
	if len(raw) > 0xffff {
		t.Fatalf("test payload too large for stored deflate block: %d", len(raw))
	}
	var buf bytes.Buffer
	buf.Write([]byte{0x1f, 0x8b, 0x08, 0x04, 0, 0, 0, 0, 0x00, 0xff})
	var tmp [4]byte
	binary.LittleEndian.PutUint16(tmp[:2], uint16(len(prefix)))
	buf.Write(tmp[:2])
	buf.Write(prefix)
	buf.WriteByte(0x01) // BFINAL=1, BTYPE=00 (stored block)
	binary.LittleEndian.PutUint16(tmp[:2], uint16(len(raw)))
	buf.Write(tmp[:2])
	binary.LittleEndian.PutUint16(tmp[:2], ^uint16(len(raw)))
	buf.Write(tmp[:2])
	buf.Write(raw)
	binary.LittleEndian.PutUint32(tmp[:], crc32.ChecksumIEEE(raw))
	buf.Write(tmp[:])
	binary.LittleEndian.PutUint32(tmp[:], uint32(len(raw)))
	buf.Write(tmp[:])
	return buf.Bytes()
}

func TestFetchRemoteNsysCSVURLSafeBase64SurvivesScrub(t *testing.T) {
	traceCSV := testNsysTraceCSVWithPreamble()
	gz := gzipWithStdBase64JwePrefix(t, traceCSV)
	stdB64 := base64.StdEncoding.EncodeToString(gz)
	if !strings.Contains(stdB64, "/k/123/abc") {
		t.Fatalf("fixture standard base64 missing /k/123/abc marker: %.80q", stdB64)
	}
	urlB64 := base64.URLEncoding.EncodeToString(gz)
	if strings.Contains(urlB64, "/k/") {
		t.Fatalf("URL-safe base64 unexpectedly contains /k/: %.80q", urlB64)
	}
	secret, err := secreturl.Parse("https://example.invalid/k/123/eyJhbGciOiJkaXIifQ..iv.ct.tag/proxy")
	if err != nil {
		t.Fatalf("secreturl.Parse: %v", err)
	}
	scrubbedStd := secret.Scrub(stdB64)
	if scrubbedStd == stdB64 || strings.Contains(scrubbedStd, "/k/123/abc") {
		t.Fatalf("expected SecretURL.Scrub to corrupt standard base64 containing /k/123/abc")
	}
	if scrubbed := secret.Scrub(urlB64); scrubbed != urlB64 {
		t.Fatalf("URL-safe base64 was corrupted by SecretURL.Scrub")
	}

	const chunkBytes = 64
	cleanupCalls := 0
	exec := func(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
		trimmed := strings.TrimSpace(script)
		switch {
		case strings.Contains(script, "NSYS_GZ_B64_SIZE:"):
			if !strings.Contains(script, "tr '+/' '-_'") {
				t.Fatalf("prepare script must translate standard base64 to URL-safe")
			}
			return fmt.Sprintf("NSYS_GZ_B64_SIZE:%d\n", len(urlB64)), nil
		case strings.HasPrefix(trimmed, "tail -c +"):
			m := nsysChunkScriptRe.FindStringSubmatch(trimmed)
			if m == nil {
				return "", fmt.Errorf("unexpected chunk script: %q", script)
			}
			var start, count int
			if _, err := fmt.Sscanf(m[1], "%d", &start); err != nil {
				return "", err
			}
			if _, err := fmt.Sscanf(m[2], "%d", &count); err != nil {
				return "", err
			}
			off := start - 1
			end := off + count
			if off < 0 || off > len(urlB64) {
				return "", fmt.Errorf("chunk offset %d out of range", off)
			}
			if end > len(urlB64) {
				end = len(urlB64)
			}
			// Simulate jws.ExecShell scrubbing all stdout.
			return secret.Scrub(urlB64[off:end]), nil
		case strings.Contains(script, "rm -f"):
			cleanupCalls++
			return "", nil
		default:
			return "", fmt.Errorf("unexpected script: %q", script)
		}
	}
	got, err := fetchRemoteNsysCSVWith(context.Background(), exec, "kern-test", testNsysTracePath, chunkBytes, 0, 0)
	if err != nil {
		t.Fatalf("fetchRemoteNsysCSVWith: %v", err)
	}
	if got != traceCSV {
		t.Fatalf("decoded CSV mismatch after scrub:\n got=%q\nwant=%q", got, traceCSV)
	}
	if cleanupCalls != 1 {
		t.Fatalf("cleanup calls=%d, want 1", cleanupCalls)
	}
}

func TestFetchRemoteNsysCSVZeroSizeCleansRemoteTemp(t *testing.T) {
	cleanupCalls := 0
	exec := func(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
		switch {
		case strings.Contains(script, "NSYS_GZ_B64_SIZE:"):
			return "NSYS_GZ_B64_SIZE:0\n", nil
		case strings.Contains(script, "rm -f"):
			cleanupCalls++
			return "", nil
		default:
			return "", fmt.Errorf("unexpected script: %q", script)
		}
	}
	got, err := fetchRemoteNsysCSVWith(context.Background(), exec, "kern-test", testNsysTracePath, 64, 0, 0)
	if err != nil || got != "" {
		t.Fatalf("zero-size fetch: err=%v got=%q", err, got)
	}
	if cleanupCalls != 1 {
		t.Fatalf("cleanup calls=%d, want 1", cleanupCalls)
	}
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

func gzipBytesRepeated(t *testing.T, ch byte, n int) []byte {
	t.Helper()
	var buf bytes.Buffer
	zw, err := gzip.NewWriterLevel(&buf, gzip.BestSpeed)
	if err != nil {
		t.Fatalf("gzip.NewWriterLevel: %v", err)
	}
	chunk := bytes.Repeat([]byte{ch}, min(n, 64<<10))
	for rem := n; rem > 0; {
		w := min(rem, len(chunk))
		if _, err := zw.Write(chunk[:w]); err != nil {
			t.Fatalf("gzip write: %v", err)
		}
		rem -= w
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}
	return buf.Bytes()
}

func TestFetchRemoteNsysCSVSizeCaps(t *testing.T) {
	t.Parallel()
	if maxNsysB64Bytes != 32<<20 || maxNsysCSVBytes != 64<<20 {
		t.Fatalf("production caps drifted: b64=%d csv=%d", maxNsysB64Bytes, maxNsysCSVBytes)
	}
	const testChunk, testMaxB64, testMaxCSV = 16 << 10, 64 << 10, 128 << 10
	runMock := func(declared int64, urlB64, fixedChunk string, chunkBytes int) (string, error, int, int) {
		chunkCalls, cleanupCalls := 0, 0
		exec := func(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
			trimmed := strings.TrimSpace(script)
			switch {
			case strings.Contains(script, "NSYS_GZ_B64_SIZE:"):
				return fmt.Sprintf("NSYS_GZ_B64_SIZE:%d\n", declared), nil
			case strings.HasPrefix(trimmed, "tail -c +"):
				chunkCalls++
				if fixedChunk != "" {
					return fixedChunk, nil
				}
				m := nsysChunkScriptRe.FindStringSubmatch(trimmed)
				var start, count int
				_, _ = fmt.Sscanf(m[1], "%d", &start)
				_, _ = fmt.Sscanf(m[2], "%d", &count)
				off := start - 1
				return urlB64[off:min(off+count, len(urlB64))], nil
			case strings.Contains(script, "rm -f"):
				cleanupCalls++
				return "", nil
			default:
				return "", fmt.Errorf("unexpected script: %q", script)
			}
		}
		got, err := fetchRemoteNsysCSVWith(context.Background(), exec, "kern-test", testNsysTracePath, chunkBytes, testMaxB64, testMaxCSV)
		return got, err, chunkCalls, cleanupCalls
	}

	// 1. Oversized NSYS_GZ_B64_SIZE header fails before fetching chunks and still cleans up.
	for _, declared := range []int64{testMaxB64 + 1, 1 << 30} {
		if _, err, chunks, cleanups := runMock(declared, "", "", testChunk); err == nil || chunks != 0 || cleanups != 1 {
			t.Fatalf("declared=%d: err=%v chunks=%d cleanups=%d, want err!=nil chunks=0 cleanups=1", declared, err, chunks, cleanups)
		}
	}

	// 2. Chunk stream exceeding maxB64 fails before unbounded accumulation.
	oversizedChunk := strings.Repeat("A", testMaxB64/2+1)
	if _, err, chunks, cleanups := runMock(1024, "", oversizedChunk, 512); err == nil || chunks != 2 || cleanups != 1 {
		t.Fatalf("oversized chunks: err=%v chunks=%d cleanups=%d, want err!=nil chunks=2 cleanups=1", err, chunks, cleanups)
	}

	// 3. Gzip decompression cap: exact testMaxCSV succeeds; +1 byte and 2x bomb fail.
	gz32, gz1 := gzipBytesRepeated(t, 'A', 32<<10), gzipBytesRepeated(t, 'A', 1)
	gz128 := bytes.Repeat(gz32, 4)
	exactB64 := base64.URLEncoding.EncodeToString(gz128)
	if got, err, _, cleanups := runMock(int64(len(exactB64)), exactB64, "", testChunk); err != nil || len(got) != testMaxCSV || cleanups != 1 {
		t.Fatalf("exact boundary: err=%v len=%d cleanups=%d, want err=nil len=%d cleanups=1", err, len(got), cleanups, testMaxCSV)
	}
	for _, gz := range [][]byte{append(append([]byte(nil), gz128...), gz1...), bytes.Repeat(gz32, 8)} {
		b64 := base64.URLEncoding.EncodeToString(gz)
		if _, err, _, cleanups := runMock(int64(len(b64)), b64, "", testChunk); err == nil || cleanups != 1 {
			t.Fatalf("oversized gzip: err=%v cleanups=%d, want err!=nil cleanups=1", err, cleanups)
		}
	}

	// 4. Plain-CSV fallback exceeding maxCSV is rejected.
	header := "Start (ns),Duration (ns),Name\n"
	oversizedPlain := header + strings.Repeat("a", testMaxCSV-len(header)+1)
	plainExec := func(_ context.Context, _ string, _ string, _ time.Duration) (string, error) {
		return oversizedPlain, nil
	}
	if _, err := fetchRemoteNsysCSVWith(context.Background(), plainExec, "kern-test", testNsysTracePath, testChunk, testMaxB64, testMaxCSV); err == nil {
		t.Fatalf("expected error for oversized plain CSV fallback")
	}
}
