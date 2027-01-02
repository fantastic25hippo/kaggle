package main

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const testProgressJWE = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV_TEST_1.CT_TEST_2.TAG_TEST_3"
const testProgressURL = "https://kkb-production.jupyter-proxy.kaggle.net/k/12345678/" + testProgressJWE + "/proxy"

func TestProgressReporterScrubbingAndHeartbeats(t *testing.T) {
	sec, err := secreturl.Parse(testProgressURL)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	p := newProgressReporter(&buf, sec, "kgrun up")
	p.heartbeatInterval = 15 * time.Millisecond

	t0 := p.phaseStart("config_load")
	p.phaseDone("config_load", t0, "url="+testProgressURL)
	p.writeChunk("partial-no-newline " + testProgressURL)

	setPhase, stop := p.startPhaseHeartbeat(context.Background(), "")
	setPhase("stage_files")
	setPhase("supervisor_start")
	time.Sleep(50 * time.Millisecond)
	stop(nil)
	// Idempotent stop.
	stop(nil)

	out := buf.String()
	if strings.Contains(out, testProgressJWE) || strings.Contains(out, testProgressURL) {
		t.Fatalf("secret leaked in progress output:\n%s", out)
	}
	for _, want := range []string{
		"phase=config_load status=start",
		"phase=config_load status=done",
		"[REDACTED]",
		"phase=stage_files status=start",
		"phase=stage_files status=done",
		"phase=supervisor_start status=start",
		"phase=supervisor_start status=running elapsed=",
		"phase=supervisor_start status=done",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("progress output missing %q:\n%s", want, out)
		}
	}
	// Heartbeat/log line after partial chunk without newline must start on a fresh line.
	if strings.Contains(out, "partial-no-newline [REDACTED]20") {
		t.Fatalf("missing newline separator after partial chunk:\n%s", out)
	}
}

func TestProgressReporterHeartbeatFailure(t *testing.T) {
	sec, err := secreturl.Parse(testProgressURL)
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	p := newProgressReporter(&buf, sec, "kgrun up")
	p.heartbeatInterval = 15 * time.Millisecond

	setPhase, stop := p.startPhaseHeartbeat(context.Background(), "")
	setPhase("stage_files")
	setPhase("supervisor_start")
	stop(fmt.Errorf("exec failed for %s: context deadline exceeded", testProgressURL))
	// Idempotent stop.
	stop(nil)

	out := buf.String()
	if strings.Contains(out, testProgressJWE) || strings.Contains(out, testProgressURL) {
		t.Fatalf("secret leaked in failure progress output:\n%s", out)
	}
	if strings.Contains(out, "phase=supervisor_start status=done") {
		t.Fatalf("failed phase must never log status=done:\n%s", out)
	}
	for _, want := range []string{
		"phase=stage_files status=done",
		"phase=supervisor_start status=start",
		"phase=supervisor_start status=failed",
		"[REDACTED]",
		"context deadline exceeded",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("failure progress output missing %q:\n%s", want, out)
		}
	}
}

func TestRunExecDetachedStreamsScrubbedChunksAndHeartbeats(t *testing.T) {
	t.Setenv("KGRUN_HEARTBEAT_INTERVAL", "15ms")
	sec, err := secreturl.Parse(testProgressURL)
	if err != nil {
		t.Fatal(err)
	}
	jc := jws.New(sec, nil)

	payload := []byte("remote line " + testProgressURL + "\n")
	var mu sync.Mutex
	polls := 0
	execFn := func(_ context.Context, _, script string, _ time.Duration) (*jws.ExecResult, error) {
		switch {
		case strings.Contains(script, "setsid"):
			return &jws.ExecResult{Stdout: "4242\n"}, nil
		case strings.Contains(script, "cat /proc/4242/stat"):
			return &jws.ExecResult{Stdout: "4242 (bash) S 1 4242 4242 0 -1 0 0 0 0 0 0 0 0 20 0 1 0 111 0 0\n"}, nil
		case strings.Contains(script, "KGRUN_SIZE"):
			mu.Lock()
			polls++
			p := polls
			mu.Unlock()
			switch {
			case p == 1:
				return &jws.ExecResult{Stdout: fmt.Sprintf("KGRUN_SIZE:%d\n", len(payload))}, nil
			case p < 4:
				time.Sleep(10 * time.Millisecond)
				return &jws.ExecResult{Stdout: fmt.Sprintf("KGRUN_SIZE:%d\n", len(payload))}, nil
			default:
				return &jws.ExecResult{Stdout: fmt.Sprintf("KGRUN_RC:0\nKGRUN_SIZE:%d\n", len(payload))}, nil
			}
		case strings.Contains(script, "tail -c +"):
			return &jws.ExecResult{Stdout: base64.URLEncoding.EncodeToString(payload) + "\n"}, nil
		}
		return nil, fmt.Errorf("unexpected script: %s", script)
	}

	var stdout, stderr bytes.Buffer
	code := runExecDetachedWithIO(context.Background(), jc, sec, "k-1", "echo hi", time.Minute, true, &stdout, &stderr, execFn)
	if code != 0 {
		t.Fatalf("code=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}
	// Stdout must be valid JSON and scrubbed.
	var res jws.DetachedResult
	if err := json.Unmarshal(stdout.Bytes(), &res); err != nil {
		t.Fatalf("stdout not valid JSON: %v (%q)", err, stdout.String())
	}
	if strings.Contains(stdout.String()+stderr.String(), testProgressJWE) {
		t.Fatalf("secret leaked in exec detach output")
	}
	if !strings.Contains(stderr.String(), "remote line") || !strings.Contains(stderr.String(), "[REDACTED]") {
		t.Fatalf("expected scrubbed streamed chunk on stderr, got: %q", stderr.String())
	}
	if !strings.Contains(stderr.String(), "status=running elapsed=") {
		t.Fatalf("expected heartbeat on stderr, got: %q", stderr.String())
	}
}

func TestRunBuildWithIOStderrProgressAndCleanStdout(t *testing.T) {
	dir := writeBuildTestConfigs(t, true)
	fr := &fakeBuildRunner{out: "KGRUN_BUILD_CACHE_HIT path=/kaggle/input/datasets/owner1/cache-slug/cache.tar.gz sha256=" + testSHA256 +
		"\nKGRUN_BUILD_OK bin=/tmp/llama.cpp/build/bin/llama-server\n"}
	var stdout, stderr bytes.Buffer
	code := runBuildWithIO([]string{"--configs-dir", dir, "--json"}, fr, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("code=%d stdout=%q stderr=%q", code, stdout.String(), stderr.String())
	}
	var out buildJSONOut
	if err := json.Unmarshal(stdout.Bytes(), &out); err != nil {
		t.Fatalf("stdout not clean JSON: %v (%q)", err, stdout.String())
	}
	if !strings.Contains(stderr.String(), "phase=build status=start engine=eng-a") {
		t.Fatalf("expected initial build progress on stderr, got %q", stderr.String())
	}
}
