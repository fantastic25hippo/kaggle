package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"
)

func fxCmdLayer(t *testing.T, il int, tgHist, ppHist map[int]int64, tgCalls int64, extra map[string]int64) map[string]any {
	t.Helper()
	counters := func() map[string]any {
		return map[string]any{"calls": tgCalls, "zero_miss_calls": 0, "hot_hits": 0, "stage_hits": 0, "misses": 0, "miss_bytes_dev0": 0, "cpu_memcpy_ns": 0, "pump_total_ns": 0, "pump_other_ns": 0}
	}
	tg := counters()
	for k, v := range extra {
		tg[k] = v
	}
	hist := func(h map[int]int64) map[string]any {
		out := map[string]any{}
		for k, v := range h {
			out[strconv.Itoa(k)] = v
		}
		return out
	}
	return map[string]any{"il": il, "n_expert": 8, "tg": tg, "pp": counters(), "tg_hist": hist(tgHist), "pp_hist": hist(ppHist)}
}

func fxCmdText(t *testing.T) string {
	t.Helper()
	l0 := fxCmdLayer(t, 0, map[int]int64{5: 900, 6: 100}, map[int]int64{0: 10, 1: 10, 5: 10, 6: 10}, 200,
		map[string]int64{"hot_hits": 150, "stage_hits": 30, "misses": 20, "miss_bytes_dev0": 1234567, "cpu_memcpy_ns": 2500000, "pump_total_ns": 3000000, "pump_other_ns": 500000})
	l1 := fxCmdLayer(t, 1, map[int]int64{5: 900, 6: 100}, map[int]int64{0: 10, 1: 10, 5: 10, 6: 10}, 100,
		map[string]int64{"hot_hits": 50, "stage_hits": 10, "misses": 5, "miss_bytes_dev0": 765432, "cpu_memcpy_ns": 500000, "pump_total_ns": 1000000, "pump_other_ns": 250000})
	rec := map[string]any{
		"event": "t4x2_forensics", "n_layers": 2, "n_expert_max": 8, "n_hot": 2,
		"n_stage": 16, "n_cold": 6, "n_slots": 128, "hot_policy": "prefix_0_n_hot",
		"boot":   map[string]any{"load_ms": 1234, "read_bytes": 34051706464},
		"layers": []any{l0, l1}, "totals": map[string]any{"tg": map[string]any{}, "pp": map[string]any{}},
	}
	b, err := json.Marshal(rec)
	if err != nil {
		t.Fatal(err)
	}
	return string(b) + "\n"
}

func fxRunForensics(args []string, stdin string) (int, string, string) {
	var stdout, stderr bytes.Buffer
	code := runForensicsIO(args, strings.NewReader(stdin), &stdout, &stderr)
	return code, stdout.String(), stderr.String()
}

// Exact human output frozen from analyze_forensics.py on the skewed fixture.
const fxSkewedHuman = "layers=2 n_expert_max=8 n_hot=2 n_stage=16 n_cold=6 n_slots=128 hot_policy=prefix_0_n_hot\n" +
	"tg: selections=2000 entropy_norm=0.1563 gini=0.8500 unique=4 prefix_cov=0.00% oracle_topn=100.00%\n" +
	"pp: selections=80 entropy_norm=0.6667 gini=0.5000 unique=8 prefix_cov=50.00% oracle_topn=50.00%\n" +
	"overlap seen_in_pp=100.00% pp_ranked_topnhot_tg_cov=0.00%\n" +
	"gains(pp): oracle-prefix=100.00pp pp_ranked-prefix=0.00pp (threshold 10.0pp)\n" +
	"decode misses: hot=200 stage=40 misses=25 misses/tok=0.1667 misses/layer=12.5 miss_bytes_dev0=1999999 dual2x=3999998 cpu_memcpy=3.000ms pump_total=4.000ms pump_other=0.750ms pcie_nominal_dev0=0.162ms dual=0.324ms\n" +
	"VERDICT GO_PHASE_B\n"

func TestRunForensicsStdinHumanExact(t *testing.T) {
	code, out, errOut := fxRunForensics(nil, fxCmdText(t))
	if code != 0 || errOut != "" {
		t.Fatalf("code=%d stderr=%q", code, errOut)
	}
	if out != fxSkewedHuman {
		t.Fatalf("stdout mismatch:\n got %q\nwant %q", out, fxSkewedHuman)
	}
	// Explicit "-" also means stdin (Python default).
	code, out, _ = fxRunForensics([]string{"-"}, fxCmdText(t))
	if code != 0 || out != fxSkewedHuman {
		t.Fatalf("dash code=%d out=%q", code, out)
	}
}

func TestRunForensicsFileAndRemote(t *testing.T) {
	path := filepath.Join(t.TempDir(), "fx.jsonl")
	txt := fxCmdText(t)
	if err := os.WriteFile(path, []byte(txt), 0o644); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{path}, {"--remote", path}, {path, "--remote=" + path}} {
		// The combined positional+--remote=same-path case is an error by
		// design except when positional is "-"; check the two valid forms.
		if len(args) == 2 && strings.HasPrefix(args[1], "--remote=") {
			continue
		}
		code, out, errOut := fxRunForensics(args, "")
		if code != 0 || out != fxSkewedHuman || errOut != "" {
			t.Fatalf("args=%v code=%d err=%q out=%q", args, code, errOut, out)
		}
	}
	// Interspersed flag after positional + --json parses as JSON.
	code, out, _ := fxRunForensics([]string{path, "--json"}, "")
	if code != 0 || !strings.Contains(out, `"verdict": "GO_PHASE_B"`) {
		t.Fatalf("interspersed json code=%d out=%.200q", code, out)
	}
	// Positional + --remote conflict -> exit 2 with ERROR prefix.
	code, _, errOut := fxRunForensics([]string{path, "--remote", path}, "")
	if code != 2 || !strings.HasPrefix(errOut, "analyze_forensics: ERROR: ") {
		t.Fatalf("conflict code=%d err=%q", code, errOut)
	}
}

func TestRunForensicsJSONParity(t *testing.T) {
	code, out, _ := fxRunForensics([]string{"--json"}, fxCmdText(t))
	if code != 0 {
		t.Fatalf("code=%d out=%q", code, out)
	}
	var res map[string]any
	if err := json.Unmarshal([]byte(out), &res); err != nil {
		t.Fatalf("json: %v out=%.200q", err, out)
	}
	if res["verdict"] != "GO_PHASE_B" || res["event"] != "t4x2_forensics_analysis" {
		t.Fatalf("res verdict/event=%v/%v", res["verdict"], res["event"])
	}
	if v, ok := res["cap20_n_hot"]; !ok || v != nil {
		t.Fatalf("cap20_n_hot=%v present=%v want null", v, ok)
	}
	tg := res["tg"].(map[string]any)
	if math.Abs(tg["entropy_norm"].(float64)-0.15633186452976042) > 1e-9 {
		t.Fatalf("entropy=%v", tg["entropy_norm"])
	}
	if math.Abs(tg["gini"].(float64)-0.8500000000000001) > 1e-9 {
		t.Fatalf("gini=%v", tg["gini"])
	}
	ov := res["overlap"].(map[string]any)
	if v, ok := ov["pp_ranked_topn_cap20_tg_coverage_pct"]; !ok || v != nil {
		t.Fatalf("overlap cap20=%v want null", v)
	}

	code, out, _ = fxRunForensics([]string{"--json", "--cap20-n-hot=1"}, fxCmdText(t))
	if code != 0 {
		t.Fatalf("cap20 code=%d", code)
	}
	var res2 map[string]any
	if err := json.Unmarshal([]byte(out), &res2); err != nil {
		t.Fatal(err)
	}
	if res2["cap20_n_hot"].(float64) != 1 {
		t.Fatalf("cap20=%v", res2["cap20_n_hot"])
	}
	tg2 := res2["tg"].(map[string]any)
	if math.Abs(tg2["oracle_topn_cap20_coverage_pct"].(float64)-90) > 1e-9 {
		t.Fatalf("cap20 oracle=%v want 90", tg2["oracle_topn_cap20_coverage_pct"])
	}
}

func TestRunForensicsThresholdsAndErrors(t *testing.T) {
	// --min-gain-pct 101 flips skewed (gain 100) to STOP.
	code, out, _ := fxRunForensics([]string{"--min-gain-pct", "101"}, fxCmdText(t))
	if code != 0 || !strings.Contains(out, "VERDICT STOP_FLAT_ROUTING") || !strings.Contains(out, "(threshold 101.0pp)") {
		t.Fatalf("code=%d out=%q", code, out)
	}
	// Errors: exit 2, "analyze_forensics: ERROR:" prefix on stderr.
	cases := []struct {
		name string
		args []string
		in   string
		want string
	}{
		{"empty", nil, "", "zero forensics records (no JSON lines found)"},
		{"badjson", nil, "{not json\n", "malformed final forensics record"},
		{"broken_tail", nil, fxCmdText(t) + "{broken\n", "malformed final forensics record"},
		{"unknown_flag", []string{"--bogus"}, "", "unrecognized arguments: --bogus"},
		{"bad_cap20", []string{"--cap20-n-hot", "x"}, "", "invalid int value"},
		{"bad_gain", []string{"--min-gain-pct", "x"}, "", "invalid float value"},
		{"extra_positional", []string{"a", "b"}, "", "unrecognized arguments: b"},
	}
	for _, tc := range cases {
		code, out, errOut := fxRunForensics(tc.args, tc.in)
		if code != 2 || out != "" || !strings.HasPrefix(errOut, "analyze_forensics: ERROR: ") || !strings.Contains(errOut, tc.want) {
			t.Fatalf("%s: code=%d out=%q err=%q want contains %q", tc.name, code, out, errOut, tc.want)
		}
	}
	// Missing file: Python-style Errno message.
	missing := filepath.Join(t.TempDir(), "nope.jsonl")
	code, _, errOut := fxRunForensics([]string{missing}, "")
	if code != 2 || !strings.Contains(errOut, "[Errno 2] No such file or directory: '"+missing+"'") {
		t.Fatalf("missing code=%d err=%q", code, errOut)
	}
}

func TestRunForensicsHelp(t *testing.T) {
	for _, args := range [][]string{{"--help"}, {"-h"}} {
		code, out, errOut := fxRunForensics(args, "")
		if code != 0 || errOut != "" || !strings.Contains(out, "T4X2_OBS_FORENSICS") || !strings.Contains(out, "--cap20-n-hot") || !strings.Contains(out, "--remote") {
			t.Fatalf("args=%v code=%d err=%q out=%.200q", args, code, errOut, out)
		}
	}
}

func TestRunForensicsPrefixedInput(t *testing.T) {
	code, out, _ := fxRunForensics(nil, "captured stderr line\nT4X2_FORENSICS "+fxCmdText(t))
	if code != 0 || out != fxSkewedHuman {
		t.Fatalf("code=%d out=%q", code, out)
	}
}

func TestRunForensicsRejectsInteractiveTTY(t *testing.T) {
	_, slave := openTestPTY(t)
	var stdout, stderr bytes.Buffer
	start := time.Now()
	code := runForensicsIO(nil, slave, &stdout, &stderr)
	elapsed := time.Since(start)
	if code != 2 {
		t.Fatalf("code=%d want 2 (stdout=%q stderr=%q)", code, stdout.String(), stderr.String())
	}
	if elapsed > 500*time.Millisecond {
		t.Fatalf("TTY rejection took %v", elapsed)
	}
	if !strings.Contains(stderr.String(), "interactive TTY") {
		t.Fatalf("stderr=%q missing interactive TTY error", stderr.String())
	}
}

func TestRunForensicsOpenIdlePipeTimesOut(t *testing.T) {
	prev := forensicsStdinTimeout
	forensicsStdinTimeout = 80 * time.Millisecond
	t.Cleanup(func() { forensicsStdinTimeout = prev })

	pr, pw, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer pr.Close()
	defer pw.Close()

	var stdout, stderr bytes.Buffer
	start := time.Now()
	code := runForensicsIO(nil, pr, &stdout, &stderr)
	elapsed := time.Since(start)
	if code != 2 {
		t.Fatalf("code=%d want 2 (stdout=%q stderr=%q)", code, stdout.String(), stderr.String())
	}
	if elapsed > 500*time.Millisecond {
		t.Fatalf("open pipe timeout took %v", elapsed)
	}
	if !strings.Contains(stderr.String(), "timed out") {
		t.Fatalf("stderr=%q missing timeout message", stderr.String())
	}
}
