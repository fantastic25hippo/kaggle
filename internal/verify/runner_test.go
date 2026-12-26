package verify

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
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
