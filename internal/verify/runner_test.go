package verify

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"hash/crc32"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestLocalBenchPythonLineBudget(t *testing.T) {
	lines := strings.Count(strings.TrimRight(localBenchPython, "\n"), "\n") + 1
	if lines > 40 {
		t.Fatalf("localBenchPython has %d lines (max 40)", lines)
	}
}

type localBenchRecord struct {
	Messages    []map[string]any `json:"messages"`
	MaxTokens   int              `json:"max_tokens"`
	Temperature float64          `json:"temperature"`
}

type localBenchOut struct {
	SoakOK      int `json:"soak_ok"`
	SoakHTTPErr int `json:"soak_http_err"`
	SoakTimeout int `json:"soak_timeout"`
}

type localBenchRun struct {
	Out     localBenchOut      `json:"out"`
	Records []localBenchRecord `json:"records"`
}

func msg(role, content string) map[string]any {
	return map[string]any{"role": role, "content": content}
}

func runLocalBenchPython(t *testing.T, payload map[string]any, scenario []string) localBenchRun {
	t.Helper()
	py, err := exec.LookPath("python3")
	if err != nil {
		t.Fatalf("python3 not found: %v", err)
	}
	dir := t.TempDir()
	benchPath := filepath.Join(dir, "local_bench_python.txt")
	payloadPath := filepath.Join(dir, "payload.json")
	scenarioPath := filepath.Join(dir, "scenario.json")
	driverPath := filepath.Join(dir, "driver.txt")

	if err := os.WriteFile(benchPath, []byte(localBenchPython), 0644); err != nil {
		t.Fatalf("write bench script: %v", err)
	}
	payloadBytes, err := json.Marshal(payload)
	if err != nil {
		t.Fatalf("marshal payload: %v", err)
	}
	if err := os.WriteFile(payloadPath, payloadBytes, 0644); err != nil {
		t.Fatalf("write payload: %v", err)
	}
	scenarioBytes, err := json.Marshal(scenario)
	if err != nil {
		t.Fatalf("marshal scenario: %v", err)
	}
	if err := os.WriteFile(scenarioPath, scenarioBytes, 0644); err != nil {
		t.Fatalf("write scenario: %v", err)
	}
	if err := os.WriteFile(driverPath, []byte(localBenchDriver), 0644); err != nil {
		t.Fatalf("write driver: %v", err)
	}

	cmd := exec.Command(py, driverPath, benchPath, payloadPath, scenarioPath)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("localBenchPython harness failed: %v\n%s", err, out)
	}
	var run localBenchRun
	if err := json.Unmarshal(out, &run); err != nil {
		t.Fatalf("parse harness output: %v\n%s", err, out)
	}
	return run
}

const localBenchDriver = `import contextlib, io, json, sys, urllib.request, urllib.error

bench_path, payload_path, scenario_path = sys.argv[1:4]
scenario = json.load(open(scenario_path))
records = []
idx = 0

class FakeResp:
    def __init__(self, obj): self.obj = obj
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self): return json.dumps(self.obj).encode()

def fake_urlopen(req, timeout=None):
    global idx
    body = json.loads(req.data.decode())
    records.append(body)
    action = scenario[idx] if idx < len(scenario) else "ok:"
    idx += 1
    kind, _, arg = action.partition(":")
    if kind == "ok":
        return FakeResp({"choices": [{"message": {"content": arg}}], "timings": {}})
    if kind == "timeout":
        raise TimeoutError("timed out")
    if kind == "urlerror_timeout":
        raise urllib.error.URLError(TimeoutError("timed out"))
    if kind == "urlerror_other":
        raise urllib.error.URLError(OSError("connection refused"))
    if kind == "http_error":
        raise urllib.error.HTTPError("http://127.0.0.1:8080/v1/chat/completions", 500, "err", {}, None)
    if kind == "runtime":
        raise RuntimeError("boom")
    raise RuntimeError("unknown scenario " + action)

urllib.request.urlopen = fake_urlopen
sys.stdin = io.StringIO(open(payload_path).read())
src = open(bench_path).read()
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    exec(compile(src, "<localBenchPython>", "exec"), {"__name__": "__main__"})
lines = [ln for ln in buf.getvalue().splitlines() if ln.strip()]
out = json.loads(lines[-1])
json.dump({"out": out, "records": records}, sys.stdout)
`

func TestLocalBenchPythonSoakHistoryAccumulates(t *testing.T) {
	payload := map[string]any{
		"cold_prompt": "cold",
		"tool_cases":  []any{},
		"soak_turns":  []string{"turn-1", "turn-2", "turn-3"},
	}
	scenario := []string{
		"ok:", // cold
		"ok:", // warm
		"ok:reply-1",
		"ok:reply-2",
		"ok:reply-3",
	}
	run := runLocalBenchPython(t, payload, scenario)
	if run.Out.SoakOK != 3 || run.Out.SoakHTTPErr != 0 || run.Out.SoakTimeout != 0 {
		t.Fatalf("unexpected soak counters: %+v", run.Out)
	}
	if len(run.Records) != 5 {
		t.Fatalf("expected 5 POST requests (cold, warm, 3 soak), got %d", len(run.Records))
	}
	want := [][]map[string]any{
		{msg("user", "turn-1")},
		{msg("user", "turn-1"), msg("assistant", "reply-1"), msg("user", "turn-2")},
		{msg("user", "turn-1"), msg("assistant", "reply-1"), msg("user", "turn-2"), msg("assistant", "reply-2"), msg("user", "turn-3")},
	}
	for i, wantMsgs := range want {
		rec := run.Records[2+i]
		if !reflect.DeepEqual(rec.Messages, wantMsgs) {
			t.Fatalf("soak request %d messages = %#v, want %#v", i+1, rec.Messages, wantMsgs)
		}
		if rec.MaxTokens != 64 || rec.Temperature != 0 {
			t.Fatalf("soak request %d unexpected params: max_tokens=%d temperature=%v", i+1, rec.MaxTokens, rec.Temperature)
		}
	}
}

func TestLocalBenchPythonSoakHistoryCleanOnError(t *testing.T) {
	payload := map[string]any{
		"cold_prompt": "cold",
		"tool_cases":  []any{},
		"soak_turns":  []string{"turn-a", "turn-b", "turn-c"},
	}
	scenario := []string{
		"ok:", // cold
		"ok:", // warm
		"ok:reply-a",
		"urlerror_other:",
		"ok:reply-c",
	}
	run := runLocalBenchPython(t, payload, scenario)
	if run.Out.SoakOK != 2 || run.Out.SoakHTTPErr != 1 || run.Out.SoakTimeout != 0 {
		t.Fatalf("unexpected soak counters: %+v", run.Out)
	}
	if len(run.Records) != 5 {
		t.Fatalf("expected 5 POST requests, got %d", len(run.Records))
	}
	want := []map[string]any{
		msg("user", "turn-a"),
		msg("assistant", "reply-a"),
		msg("user", "turn-c"),
	}
	if got := run.Records[4].Messages; !reflect.DeepEqual(got, want) {
		t.Fatalf("soak request 3 messages = %#v, want %#v (failed turn must be removed)", got, want)
	}
}

func TestLocalBenchPythonSoakTimeoutClassification(t *testing.T) {
	payload := map[string]any{
		"cold_prompt": "cold",
		"tool_cases":  []any{},
		"soak_turns":  []string{"t1", "t2", "t3", "t4", "t5", "t6"},
	}
	scenario := []string{
		"ok:", // cold
		"ok:", // warm
		"ok:r1",
		"timeout:",
		"urlerror_timeout:",
		"urlerror_other:",
		"http_error:",
		"runtime:",
	}
	run := runLocalBenchPython(t, payload, scenario)
	if run.Out.SoakOK != 1 || run.Out.SoakTimeout != 2 || run.Out.SoakHTTPErr != 3 {
		t.Fatalf("unexpected soak counters: %+v (want soak_ok=1 soak_timeout=2 soak_http_err=3)", run.Out)
	}
	if len(run.Records) != 8 {
		t.Fatalf("expected 8 POST requests, got %d", len(run.Records))
	}
	// Only successful turn 1 should remain in history across subsequent failures.
	wantBase := []map[string]any{msg("user", "t1"), msg("assistant", "r1")}
	for i := 1; i < 6; i++ {
		turn := []string{"t1", "t2", "t3", "t4", "t5", "t6"}[i]
		want := append(append([]map[string]any{}, wantBase...), msg("user", turn))
		if got := run.Records[2+i].Messages; !reflect.DeepEqual(got, want) {
			t.Fatalf("soak request %d messages = %#v, want %#v", i+1, got, want)
		}
	}
}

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
	got, err := fetchRemoteNsysCSVWith(context.Background(), f.exec, "kern-test", testNsysTracePath, chunkBytes)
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
	got, err = fetchRemoteNsysCSVWith(context.Background(), plainExec, "kern-test", testNsysTracePath, chunkBytes)
	if err != nil || got != traceCSV {
		t.Fatalf("plain CSV compatibility failed: err=%v got=%q", err, got)
	}

	empty := &fakeNsysExec{files: map[string]string{testNsysTracePath: ""}}
	got, err = fetchRemoteNsysCSVWith(context.Background(), empty.exec, "kern-test", testNsysTracePath, chunkBytes)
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
	got, err := fetchRemoteNsysCSVWith(context.Background(), exec, "kern-test", testNsysTracePath, chunkBytes)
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
	got, err := fetchRemoteNsysCSVWith(context.Background(), exec, "kern-test", testNsysTracePath, 64)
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

func passingToolResponses(t *testing.T, fx *Fixture) []ToolResponse {
	t.Helper()
	out := make([]ToolResponse, len(fx.ToolCases))
	for i, tc := range fx.ToolCases {
		args, err := json.Marshal(tc.RequiredArgs)
		if err != nil {
			t.Fatalf("marshal required args for %s: %v", tc.ID, err)
		}
		out[i] = ToolResponse{
			FinishReason: tc.ExpectedFinishReason,
			ToolCalls:    []ToolCallPayload{{Name: tc.ExpectedTool, Arguments: string(args)}},
		}
	}
	return out
}

func TestToolCallParityDiagnosticsInWorkloadJSON(t *testing.T) {
	fx, _, err := LoadFixture()
	if err != nil {
		t.Fatalf("LoadFixture: %v", err)
	}
	passing := passingToolResponses(t, fx)

	passGate := evaluateToolCallParity(fx.ToolCases, passing)
	if passGate.Passed != len(fx.ToolCases) || passGate.Total != len(fx.ToolCases) || passGate.Failures != nil {
		t.Fatalf("expected all-pass parity with nil failures, got %+v", passGate)
	}
	passDir := t.TempDir()
	if err := writeArtifacts(passDir, &VerifyResult{Workload: &WorkloadArtifact{
		SchemaVersion: 2,
		Gates:         WorkloadGates{ToolCallParity: passGate},
	}}); err != nil {
		t.Fatalf("writeArtifacts pass: %v", err)
	}
	passRaw, err := os.ReadFile(filepath.Join(passDir, "workload.json"))
	if err != nil {
		t.Fatalf("read pass workload.json: %v", err)
	}
	if strings.Contains(string(passRaw), `"failures"`) {
		t.Fatalf("30/30 pass workload.json must omit failures: %s", passRaw)
	}

	bad := append([]ToolResponse(nil), passing...)
	tc0 := fx.ToolCases[0]
	wrongArgs := map[string]any{}
	for k := range tc0.RequiredArgs {
		wrongArgs[k] = "wrong-" + k
	}
	wrongJSON, err := json.Marshal(wrongArgs)
	if err != nil {
		t.Fatalf("marshal wrong args: %v", err)
	}
	bad[0] = ToolResponse{
		FinishReason: tc0.ExpectedFinishReason,
		ToolCalls:    []ToolCallPayload{{Name: tc0.ExpectedTool, Arguments: string(wrongJSON)}},
	}
	failGate := evaluateToolCallParity(fx.ToolCases, bad)
	if failGate.Passed != len(fx.ToolCases)-1 || failGate.ArgFailures != 1 || len(failGate.Failures) != 1 {
		t.Fatalf("expected 29/30 with 1 arg failure, got %+v", failGate)
	}
	ff := failGate.Failures[0]
	if ff.CaseID != tc0.ID || ff.FailureKind != "arg" || !reflect.DeepEqual(ff.ExpectedArgs, tc0.RequiredArgs) {
		t.Fatalf("unexpected failure record: %+v", ff)
	}
	for k := range tc0.RequiredArgs {
		if ff.ActualArgs[k] != "wrong-"+k {
			t.Fatalf("actual_args[%q]=%v, want %q", k, ff.ActualArgs[k], "wrong-"+k)
		}
	}
	failDir := t.TempDir()
	if err := writeArtifacts(failDir, &VerifyResult{Workload: &WorkloadArtifact{
		SchemaVersion: 2,
		Gates:         WorkloadGates{ToolCallParity: failGate},
	}}); err != nil {
		t.Fatalf("writeArtifacts fail: %v", err)
	}
	failRaw, err := os.ReadFile(filepath.Join(failDir, "workload.json"))
	if err != nil {
		t.Fatalf("read fail workload.json: %v", err)
	}
	var doc struct {
		Gates struct {
			ToolCallParity struct {
				Passed      int               `json:"passed"`
				ArgFailures int               `json:"arg_failures"`
				Failures    []ToolCallFailure `json:"failures"`
			} `json:"tool_call_parity"`
		} `json:"gates"`
	}
	if err := json.Unmarshal(failRaw, &doc); err != nil {
		t.Fatalf("decode fail workload.json: %v", err)
	}
	tp := doc.Gates.ToolCallParity
	if tp.Passed != len(fx.ToolCases)-1 || tp.ArgFailures != 1 || len(tp.Failures) != 1 {
		t.Fatalf("unexpected workload.json parity gate: %+v", tp)
	}
	if tp.Failures[0].CaseID != tc0.ID || tp.Failures[0].FailureKind != "arg" ||
		!reflect.DeepEqual(tp.Failures[0].ExpectedArgs, tc0.RequiredArgs) {
		t.Fatalf("unexpected workload.json failure record: %+v", tp.Failures[0])
	}
	for k := range tc0.RequiredArgs {
		if tp.Failures[0].ActualArgs[k] != "wrong-"+k {
			t.Fatalf("workload.json actual_args[%q]=%v, want %q", k, tp.Failures[0].ActualArgs[k], "wrong-"+k)
		}
	}

	partialGate := evaluateToolCallParity(fx.ToolCases, passing[:len(passing)-1])
	if partialGate.Passed != len(fx.ToolCases)-1 || partialGate.SchemaFailures != 1 ||
		len(partialGate.Failures) != 1 || partialGate.Failures[0].FailureKind != "schema" ||
		partialGate.Failures[0].CaseID != fx.ToolCases[len(fx.ToolCases)-1].ID {
		t.Fatalf("unexpected missing-response diagnostics: %+v", partialGate)
	}
}

func TestRunLiveRefreshesDmonAfterBench(t *testing.T) {
	idleDmon := strings.Join([]string{
		"# gpu   pwr gtemp mtemp    sm   mem   enc   dec   jpg   ofa  mclk  pclk rxpci txpci",
		"# Idx     W     C     C     %     %     %     %     %     %   MHz   MHz  MB/s  MB/s",
		"    0    20    40     -     0     0     0     0     0     0  5000  1470    10    20",
		"    1    22    41     -     0     0     0     0     0     0  5000  1500    10    20",
	}, "\n")
	activeDmon := strings.Join([]string{
		"    0    62    60     -    90    55     0     0     0     0  5000  1470   120   140",
		"    1    68    66     -    80    59     0     0     0     0  5000  1500   100   160",
	}, "\n")
	var mu sync.Mutex
	dmonReads := 0
	bootReads := 0
	client, kid := newVerifyTestJWS(t, func(code string) (string, string, time.Duration) {
		script, marker := verifyDecodeShell(code)
		switch {
		case strings.Contains(script, "cat /tmp/kgrun/state/vram_peak.log"):
			return "11000,11500\n" + marker + "0\n", "", 0
		case strings.Contains(script, "vram_peak.pid") && strings.Contains(script, "kill"):
			return marker + "0\n", "", 0
		case strings.Contains(script, "nohup") && strings.Contains(script, "vram_peak.log"):
			return marker + "0\n", "", 0
		case strings.Contains(script, "/tmp/kgrun/state/boot.json"):
			mu.Lock()
			bootReads++
			n := bootReads
			mu.Unlock()
			if n == 1 {
				return marker + "0\n", "", 0
			}
			return `{"state":"READY","engine_source":"kaggle_input","model_source":"kaggle_input","stderr_sink":"file"}` + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "/tmp/kgrun/state/dmon.log"):
			mu.Lock()
			dmonReads++
			n := dmonReads
			mu.Unlock()
			if n == 1 {
				return idleDmon + "\n" + marker + "0\n", "", 0
			}
			return idleDmon + "\n" + activeDmon + "\n" + marker + "0\n", "", 0
		case strings.Contains(script, "nvidia-smi"):
			return "0, Tesla T4, 580.178.04, 0000:00:04.0, 3, 16, Disabled, 70.00, 1590, 5001, 1590, 5001, 45, 0x0, Not Active, Not Active\n" + marker + "0\n", "", 0
		case strings.Contains(code, "can_device_access_peer"):
			return `{"p2p_matrix":[[true,true],[true,true]],"rlimit_memlock_bytes":67108864}` + "\n", "", 0
		case strings.Contains(code, "127.0.0.1:8080"):
			return `{"cold":{"ms":1,"timings":{"prompt_per_second":1656.8,"predicted_per_second":65.69}},"warm":{"ms":1,"timings":{"predicted_per_second":65.69}},"prefill_smi":"1020, 5000, 69.5, Active\n990, 5000, 70.5, Not Active","decode_smi":"1450, 5000, 52.0, Not Active","tools":[],"soak_ok":0,"soak_http_err":0,"soak_timeout":0}` + "\n", "", 0
		default:
			return marker + "0\n", "", 0
		}
	})
	res, err := Run(context.Background(), RunDeps{JWS: client, KernelID: kid}, RunOptions{
		ConfigsDir: filepath.Join("..", "..", "configs"),
		NsysMode:   "off",
	})
	if err != nil {
		t.Fatalf("Run live: %v", err)
	}
	if res.GPU == nil {
		t.Fatal("nil GPU artifact")
	}
	if res.Boot == nil || res.Boot.State != "READY" || res.Boot.EngineSource != "kaggle_input" {
		t.Fatalf("expected live boot.json retry to recover READY artifact, got %+v", res.Boot)
	}
	if res.GPU.DmonActive.Samples != 2 || res.GPU.DmonActive.SM.Peak != 90 ||
		res.GPU.DmonOverall.Samples != 4 || res.GPU.DmonOverall.ActiveDutyPct != 50 {
		t.Fatalf("expected post-bench dmon refresh: active=%+v overall=%+v", res.GPU.DmonActive, res.GPU.DmonOverall)
	}
	if !reflect.DeepEqual(res.GPU.StartTempC, []int{45}) {
		t.Fatalf("unexpected start_temp_c: %v", res.GPU.StartTempC)
	}
	if res.GPU.PrefillSMI == nil || res.GPU.PrefillSMI.Samples != 2 || res.GPU.PrefillSMI.SWPowerCapPct != 50 {
		t.Fatalf("unexpected prefill_smi: %+v", res.GPU.PrefillSMI)
	}
	if res.GPU.DecodeSMI == nil || res.GPU.DecodeSMI.Samples != 1 || res.GPU.DecodeSMI.SMClockAvgMHz != 1450 {
		t.Fatalf("unexpected decode_smi: %+v", res.GPU.DecodeSMI)
	}
	mu.Lock()
	reads := dmonReads
	breads := bootReads
	mu.Unlock()
	if reads < 2 {
		t.Fatalf("expected dmon.log read before and after bench, got %d reads", reads)
	}
	if breads != 2 {
		t.Fatalf("expected boot.json transient first-read failure to retry once, got %d reads", breads)
	}
}

func TestFetchRemoteBootJSONRetriesTransientFailure(t *testing.T) {
	const want = `{"state":"READY","engine_source":"kaggle_input"}`
	cases := []struct {
		name string
		outs []string
		errs []error
	}{
		{name: "jws_error_then_ok", outs: []string{"", want}, errs: []error{fmt.Errorf("transient ws failure"), nil}},
		{name: "empty_then_ok", outs: []string{"\n  \n", want + "\n"}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls := 0
			exec := func(_ context.Context, _ string, script string, _ time.Duration) (string, error) {
				if !strings.Contains(script, "/tmp/kgrun/state/boot.json") {
					t.Fatalf("unexpected boot script: %q", script)
				}
				i := calls
				calls++
				var out string
				if i < len(tc.outs) {
					out = tc.outs[i]
				}
				var err error
				if i < len(tc.errs) {
					err = tc.errs[i]
				}
				return out, err
			}
			got, err := fetchRemoteBootJSONWith(context.Background(), exec, "kern-test")
			if err != nil {
				t.Fatalf("fetchRemoteBootJSONWith: %v", err)
			}
			if got != want || calls != 2 {
				t.Fatalf("got=%q calls=%d, want %q calls=2", got, calls, want)
			}
		})
	}

	calls := 0
	_, err := fetchRemoteBootJSONWith(context.Background(), func(context.Context, string, string, time.Duration) (string, error) {
		calls++
		return "", fmt.Errorf("ws down")
	}, "kern-test")
	if err == nil || calls != 2 {
		t.Fatalf("expected error after 2 failed boot reads, err=%v calls=%d", err, calls)
	}
}

func verifyTestWSAccept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func readVerifyTestClientFrame(br *bufio.Reader) ([]byte, error) {
	var h [2]byte
	if _, err := io.ReadFull(br, h[:]); err != nil {
		return nil, err
	}
	op := h[0] & 0x0f
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		var ext [2]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(ext[:]))
	} else if ln == 127 {
		var ext [8]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return nil, err
		}
		ln = binary.BigEndian.Uint64(ext[:])
	}
	var mask [4]byte
	if masked {
		if _, err := io.ReadFull(br, mask[:]); err != nil {
			return nil, err
		}
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= mask[i%4]
		}
	}
	if op == 0x8 {
		return nil, io.EOF
	}
	return d, nil
}

func writeVerifyTestServerFrame(conn net.Conn, v any) {
	b, _ := json.Marshal(v)
	hdr := []byte{0x81}
	switch {
	case len(b) <= 125:
		hdr = append(hdr, byte(len(b)))
	case len(b) <= 65535:
		hdr = append(hdr, 126, byte(len(b)>>8), byte(len(b)))
	default:
		hdr = append(hdr, 127, 0, 0, 0, 0, byte(len(b)>>24), byte(len(b)>>16), byte(len(b)>>8), byte(len(b)))
	}
	_, _ = conn.Write(append(hdr, b...))
}

func verifyDecodeShell(code string) (script, marker string) {
	if i := strings.Index(code, "b64decode('"); i >= 0 {
		rest := code[i+len("b64decode('"):]
		if j := strings.IndexByte(rest, '\''); j >= 0 {
			if raw, err := base64.StdEncoding.DecodeString(rest[:j]); err == nil {
				script = string(raw)
			}
		}
	}
	if i := strings.Index(code, "__KGRUN_EXIT_"); i >= 0 {
		rest := code[i:]
		if j := strings.IndexByte(rest, ':'); j >= 0 {
			marker = rest[:j+1]
		}
	}
	return script, marker
}

func newVerifyTestJWS(t *testing.T, fn func(code string) (string, string, time.Duration)) (*jws.Client, string) {
	t.Helper()
	const (
		jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
		kid = "kern-verify-test"
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/api/kernels/"+kid+"/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		hj, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "no hijack", http.StatusInternalServerError)
			return
		}
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + verifyTestWSAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
		_ = rw.Flush()
		for {
			raw, err := readVerifyTestClientFrame(rw.Reader)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID   string `json:"msg_id"`
					MsgType string `json:"msg_type"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
			}
			if json.Unmarshal(raw, &req) != nil || req.Header.MsgType != "execute_request" {
				continue
			}
			stdout, stderr, delay := fn(req.Content.Code)
			if delay > 0 {
				time.Sleep(delay)
			}
			if stdout != "" {
				writeVerifyTestServerFrame(conn, map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stdout", "text": stdout},
				})
			}
			if stderr != "" {
				writeVerifyTestServerFrame(conn, map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stderr", "text": stderr},
				})
			}
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "shell",
				"header":        map[string]any{"msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"status": "ok"},
			})
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "status"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
		}
	}))
	t.Cleanup(srv.Close)
	sec, err := secreturl.Parse(srv.URL + "/k/12345678/" + jwe + "/proxy")
	if err != nil {
		t.Fatalf("parse fake secret URL: %v", err)
	}
	return jws.New(sec, sec.HTTPClient(nil, 10*time.Second)), kid
}
