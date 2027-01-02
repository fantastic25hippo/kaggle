package qualify

import (
	"encoding/base64"
	"regexp"
	"strings"
	"testing"
)

func TestBenchSuiteScript(t *testing.T) {
	payload := []byte(`{"cold_prompt":"hi","tool_cases":[],"soak_turns":[]}`)
	script := benchSuiteScript(payload, "/tmp/kgrun/bin/kgrun-vm-abc")
	for _, want := range []string{
		"bin='/tmp/kgrun/bin/kgrun-vm-abc'",
		"ls /tmp/kgrun/bin/kgrun-vm-*",
		benchSuiteUnavailableMarker,
		vramSamplerStartScript,
		benchSuiteUsedMarker,
		`"$bin" bench-suite`,
		"base64 -d",
	} {
		if !strings.Contains(script, want) {
			t.Fatalf("script missing %q:\n%s", want, script)
		}
	}
	unavailIdx := strings.Index(script, benchSuiteUnavailableMarker)
	vramIdx := strings.Index(script, vramSamplerStartScript)
	benchIdx := strings.Index(script, `"$bin" bench-suite`)
	if !(unavailIdx < vramIdx && vramIdx < benchIdx) {
		t.Fatalf("expected vramSamplerStartScript after unavailable check and before bench-suite: unavail=%d vram=%d bench=%d", unavailIdx, vramIdx, benchIdx)
	}
	m := regexp.MustCompile(`printf '%s' '([^']+)'`).FindStringSubmatch(script)
	if len(m) != 2 {
		t.Fatalf("payload b64 not found in script:\n%s", script)
	}
	dec, err := base64.StdEncoding.DecodeString(m[1])
	if err != nil || string(dec) != string(payload) {
		t.Fatalf("payload roundtrip: %q err=%v", dec, err)
	}
}

func TestParseBenchSuiteResult(t *testing.T) {
	cases := []struct {
		name    string
		stdout  string
		code    int
		wantUse bool
		wantErr bool
	}{
		{"unavailable", benchSuiteUnavailableMarker + "\n", 0, false, false},
		{"neither marker (script did not run)", "canned output\n", 0, false, false},
		{"used ok", benchSuiteUsedMarker + "\n{\"cold\":{}}\n", 0, true, false},
		{"used nonzero exit", benchSuiteUsedMarker + "\npartial\n", 3, true, true},
	}
	for _, tc := range cases {
		used, err := parseBenchSuiteResult(tc.stdout, tc.code, "some stderr")
		if used != tc.wantUse || (err != nil) != tc.wantErr {
			t.Fatalf("%s: used=%v err=%v want used=%v wantErr=%v", tc.name, used, err, tc.wantUse, tc.wantErr)
		}
	}
}
