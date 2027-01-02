package main

import (
	"bytes"
	"encoding/json"
	"flag"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func setTestTTY(t *testing.T, isTTY bool) {
	t.Helper()
	orig := cliStdoutIsTTY
	cliStdoutIsTTY = func() bool { return isTTY }
	t.Cleanup(func() { cliStdoutIsTTY = orig })
}

func TestResolveOutputFormatMatrix(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		isTTY   bool
		want    outputFormat
		wantErr string
	}{
		{name: "auto_tty_defaults_text", args: nil, isTTY: true, want: outputFormatText},
		{name: "auto_non_tty_defaults_json", args: nil, isTTY: false, want: outputFormatJSON},
		{name: "explicit_auto_tty", args: []string{"--format=auto"}, isTTY: true, want: outputFormatText},
		{name: "explicit_auto_non_tty", args: []string{"--format=auto"}, isTTY: false, want: outputFormatJSON},
		{name: "format_text_on_non_tty", args: []string{"--format=text"}, isTTY: false, want: outputFormatText},
		{name: "format_json_on_tty", args: []string{"--format=json"}, isTTY: true, want: outputFormatJSON},
		{name: "json_flag_on_tty", args: []string{"--json"}, isTTY: true, want: outputFormatJSON},
		{name: "json_true_on_tty", args: []string{"--json=true"}, isTTY: true, want: outputFormatJSON},
		{name: "json_false_on_non_tty", args: []string{"--json=false"}, isTTY: false, want: outputFormatText},
		{name: "json_true_with_format_json", args: []string{"--json=true", "--format=json"}, isTTY: true, want: outputFormatJSON},
		{name: "json_false_with_format_text", args: []string{"--json=false", "--format=text"}, isTTY: false, want: outputFormatText},
		{name: "json_true_with_format_auto", args: []string{"--json=true", "--format=auto"}, isTTY: true, want: outputFormatJSON},
		{name: "json_false_with_format_auto", args: []string{"--json=false", "--format=auto"}, isTTY: false, want: outputFormatText},
		{name: "invalid_format", args: []string{"--format=table"}, isTTY: true, wantErr: "invalid --format"},
		{name: "empty_format", args: []string{"--format="}, isTTY: false, wantErr: "invalid --format"},
		{name: "conflict_json_true_format_text", args: []string{"--json=true", "--format=text"}, isTTY: true, wantErr: "conflicting flags"},
		{name: "conflict_json_false_format_json", args: []string{"--json=false", "--format=json"}, isTTY: false, wantErr: "conflicting flags"},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			setTestTTY(t, tc.isTTY)
			fs := flag.NewFlagSet("test", flag.ContinueOnError)
			formatFlag, jsonFlag := addFormatFlags(fs)
			if err := fs.Parse(tc.args); err != nil {
				t.Fatalf("parse %v: %v", tc.args, err)
			}
			got, err := resolveOutputFormat(fs, *formatFlag, *jsonFlag)
			if tc.wantErr != "" {
				if err == nil {
					t.Fatalf("expected error containing %q, got nil (format=%q)", tc.wantErr, got)
				}
				if !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("error %q does not contain %q", err.Error(), tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("unexpected error: %v", err)
			}
			if got != tc.want {
				t.Fatalf("resolveOutputFormat(%v, tty=%t) = %q, want %q", tc.args, tc.isTTY, got, tc.want)
			}
		})
	}
}

func TestWriteStatusTextAndJSON(t *testing.T) {
	rep := statusReport{
		LocalProxy: localProxyStatus{
			PID:          4242,
			PIDFile:      "/tmp/kgrun.pid",
			Listen:       "127.0.0.1:18080",
			Alive:        true,
			Reachable:    true,
			HealthStatus: http.StatusOK,
			IdleTimeout:  "30m0s",
			LastActivity: "2027-01-02T04:00:00Z",
		},
		RemoteKernelsCount: 1,
		RemoteBoot:         json.RawMessage(`{"state":"READY","model_id":"test-model","engine_id":"test-engine","hardware_id":"t4x2"}`),
	}

	var textBuf bytes.Buffer
	if err := writeStatusOutput(&textBuf, outputFormatText, rep); err != nil {
		t.Fatalf("writeStatusOutput text: %v", err)
	}
	text := textBuf.String()
	for _, want := range []string{
		"LOCAL_PROXY", "healthy (HTTP 200)",
		"LISTEN", "127.0.0.1:18080",
		"PID", "4242 (alive)",
		"IDLE_TIMEOUT", "30m0s (last_activity=2027-01-02T04:00:00Z)",
		"REMOTE_KERNELS", "1",
		"MODEL", "test-model",
		"ENGINE", "test-engine",
		"HARDWARE", "t4x2",
		"REMOTE_STATE", "READY",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("status text missing %q:\n%s", want, text)
		}
	}

	// Error fields rendered when present.
	errRep := statusReport{
		LocalProxy: localProxyStatus{
			Listen: "127.0.0.1:18080",
			Error:  "dial tcp 127.0.0.1:18080: connection refused",
		},
		RemoteErr: "session expired",
	}
	var errBuf bytes.Buffer
	if err := writeStatusOutput(&errBuf, outputFormatText, errRep); err != nil {
		t.Fatalf("writeStatusOutput err text: %v", err)
	}
	for _, want := range []string{"unhealthy (unreachable)", "PROXY_ERROR", "connection refused", "REMOTE_ERROR", "session expired"} {
		if !strings.Contains(errBuf.String(), want) {
			t.Errorf("status error text missing %q:\n%s", want, errBuf.String())
		}
	}

	// JSON output round-trips exact schema.
	var jsonBuf bytes.Buffer
	if err := writeStatusOutput(&jsonBuf, outputFormatJSON, rep); err != nil {
		t.Fatalf("writeStatusOutput json: %v", err)
	}
	var decoded statusReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil {
		t.Fatalf("unmarshal status JSON: %v", err)
	}
	if decoded.LocalProxy.PID != rep.LocalProxy.PID || decoded.RemoteKernelsCount != 1 {
		t.Fatalf("decoded status mismatch: %+v", decoded)
	}
}

func TestWriteUpTextAndJSON(t *testing.T) {
	resp := upResponse{
		Ready:         true,
		Listen:        "127.0.0.1:18080",
		Bootstrapped:  true,
		HardwareID:    "t4x2",
		EngineID:      "eng-1",
		ModelID:       "model-1",
		LocalBound:    true,
		UpstreamReady: true,
		V1ModelsReady: true,
		PiSynced:      true,
		UpTimingsMS: upTimingsMS{
			ConfigLoadMS:      12,
			EnsureKernelMS:    150,
			PlanCompileMS:     5,
			StageFilesMS:      320,
			SupervisorStartMS: 2100,
			LocalProxyMS:      45,
			V1ModelsReadyMS:   30,
			TotalMS:           2662,
		},
	}

	var textBuf bytes.Buffer
	if err := writeUpOutput(&textBuf, outputFormatText, resp); err != nil {
		t.Fatalf("writeUpOutput text: %v", err)
	}
	text := textBuf.String()
	for _, want := range []string{
		"READY", "true (local_bound=true upstream_ready=true v1_models_ready=true)",
		"LISTEN", "127.0.0.1:18080",
		"MODEL", "model-1",
		"ENGINE", "eng-1",
		"HARDWARE", "t4x2",
		"BOOTSTRAP", "bootstrapped",
		"PI_SYNCED", "true",
		"TIMINGS", "total=2662ms", "start=2100ms", "proxy=45ms",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("up text missing %q:\n%s", want, text)
		}
	}

	var jsonBuf bytes.Buffer
	if err := writeUpOutput(&jsonBuf, outputFormatJSON, resp); err != nil {
		t.Fatalf("writeUpOutput json: %v", err)
	}
	var decoded upResponse
	if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil {
		t.Fatalf("unmarshal up JSON: %v", err)
	}
	if !decoded.Ready || decoded.Listen != resp.Listen || decoded.ModelID != resp.ModelID || !decoded.PiSynced {
		t.Fatalf("decoded up mismatch: %+v", decoded)
	}
}

func TestWriteStopTextAndJSON(t *testing.T) {
	out := stopResult{
		Stopped:          true,
		VRAMUsedMiB:      []int{0, 2},
		HealthDown:       true,
		KilledEngine:     true,
		KilledDmon:       true,
		StoppedProxy:     true,
		KernelsDeleted:   1,
		KernelsRemaining: 0,
		ServerShutdown:   true,
	}

	var textBuf bytes.Buffer
	if err := writeStopOutput(&textBuf, outputFormatText, out); err != nil {
		t.Fatalf("writeStopOutput text: %v", err)
	}
	text := textBuf.String()
	for _, want := range []string{
		"STOPPED", "true",
		"PROXY", "stopped",
		"ENGINE", "killed=true dmon_killed=true health_down=true",
		"KERNELS", "deleted=1 remaining=0 server_shutdown=true",
		"VRAM_MIB", "0, 2 MiB",
	} {
		if !strings.Contains(text, want) {
			t.Errorf("stop text missing %q:\n%s", want, text)
		}
	}

	// Failure case surfaces error and kept flags.
	errOut := stopResult{
		Stopped:         false,
		KeptProxy:       true,
		KernelKept:      true,
		RefusedMismatch: true,
		Error:           "refused to kill mismatched pid/starttime/cmdline",
	}
	var errBuf bytes.Buffer
	if err := writeStopOutput(&errBuf, outputFormatText, errOut); err != nil {
		t.Fatalf("writeStopOutput err text: %v", err)
	}
	for _, want := range []string{"false (refused_mismatch=true)", "kept", "ERROR", "refused to kill mismatched"} {
		if !strings.Contains(errBuf.String(), want) {
			t.Errorf("stop error text missing %q:\n%s", want, errBuf.String())
		}
	}

	var jsonBuf bytes.Buffer
	if err := writeStopOutput(&jsonBuf, outputFormatJSON, out); err != nil {
		t.Fatalf("writeStopOutput json: %v", err)
	}
	var decoded stopResult
	if err := json.Unmarshal(jsonBuf.Bytes(), &decoded); err != nil {
		t.Fatalf("unmarshal stop JSON: %v", err)
	}
	if !decoded.Stopped || !decoded.ServerShutdown || len(decoded.VRAMUsedMiB) != 2 {
		t.Fatalf("decoded stop mismatch: %+v", decoded)
	}
}

func TestRunStatusTTYAndNonTTYModes(t *testing.T) {
	xdgDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", xdgDir)
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv(secreturl.EnvVar, "")

	pid := startFakeKgrunProc(t)
	pidPath := filepath.Join(xdgDir, "kgrun.pid")
	if err := os.WriteFile(pidPath, []byte(fmt.Sprintf("%d\n", pid)), 0o600); err != nil {
		t.Fatal(err)
	}

	localProxy := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/health" {
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write([]byte(`{"status":"ok"}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer localProxy.Close()
	listenAddr := strings.TrimPrefix(localProxy.URL, "http://")

	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..FMT_IV_1.FMT_CT_2.FMT_TAG_3"
	secPath := "/k/91919191/" + jwe + "/proxy"
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method == http.MethodGet && r.URL.Path == secPath+"/api/kernels" {
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`[]`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer remote.Close()

	sec, err := secreturl.Parse(remote.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := secreturl.SaveFile(filepath.Join(xdgDir, "kgrun.url"), sec); err != nil {
		t.Fatal(err)
	}

	baseArgs := []string{"kgrun", "status", "--listen", listenAddr, "--timeout", "5s"}

	t.Run("tty_default_renders_text", func(t *testing.T) {
		setTestTTY(t, true)
		code, out, errLog := runKgrunCaptured(t, baseArgs)
		if code != 0 {
			t.Fatalf("code=%d want 0 (out=%q err=%q)", code, out, errLog)
		}
		if strings.HasPrefix(strings.TrimSpace(out), "{") {
			t.Fatalf("expected text summary on TTY, got JSON:\n%s", out)
		}
		if !strings.Contains(out, "LOCAL_PROXY") || !strings.Contains(out, "healthy (HTTP 200)") || !strings.Contains(out, listenAddr) {
			t.Fatalf("unexpected text output:\n%s", out)
		}
		if strings.Contains(out, jwe) {
			t.Fatalf("secret JWE leaked in status text output:\n%s", out)
		}
	})

	t.Run("non_tty_default_renders_json", func(t *testing.T) {
		setTestTTY(t, false)
		code, out, errLog := runKgrunCaptured(t, baseArgs)
		if code != 0 {
			t.Fatalf("code=%d want 0 (out=%q err=%q)", code, out, errLog)
		}
		var rep statusReport
		if err := json.Unmarshal([]byte(out), &rep); err != nil {
			t.Fatalf("expected valid JSON on non-TTY, got %q: %v", out, err)
		}
		if !rep.LocalProxy.healthy() || rep.LocalProxy.Listen != listenAddr {
			t.Fatalf("unexpected JSON status report: %+v", rep)
		}
	})

	t.Run("non_tty_format_text_and_json_false", func(t *testing.T) {
		setTestTTY(t, false)
		for _, flagArg := range []string{"--format=text", "--json=false"} {
			code, out, errLog := runKgrunCaptured(t, append(append([]string{}, baseArgs...), flagArg))
			if code != 0 {
				t.Fatalf("%s: code=%d want 0 (out=%q err=%q)", flagArg, code, out, errLog)
			}
			if !strings.Contains(out, "LOCAL_PROXY") || !strings.Contains(out, "healthy (HTTP 200)") {
				t.Fatalf("%s: expected text output, got:\n%s", flagArg, out)
			}
		}
	})

	t.Run("tty_format_json_and_json_flag", func(t *testing.T) {
		setTestTTY(t, true)
		for _, flagArg := range []string{"--format=json", "--json"} {
			code, out, errLog := runKgrunCaptured(t, append(append([]string{}, baseArgs...), flagArg))
			if code != 0 {
				t.Fatalf("%s: code=%d want 0 (out=%q err=%q)", flagArg, code, out, errLog)
			}
			var rep statusReport
			if err := json.Unmarshal([]byte(out), &rep); err != nil {
				t.Fatalf("%s: expected valid JSON, got %q: %v", flagArg, out, err)
			}
			if !rep.LocalProxy.healthy() {
				t.Fatalf("%s: unexpected JSON status report: %+v", flagArg, rep)
			}
		}
	})
}

func TestRunStopTTYAndNonTTYModes(t *testing.T) {
	xdgDir := t.TempDir()
	t.Setenv("XDG_RUNTIME_DIR", xdgDir)
	t.Setenv("KGRUN_URL_FILE", "")
	t.Setenv(secreturl.EnvVar, "")

	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..STP_IV_1.STP_CT_2.STP_TAG_3"
	secPath := "/k/92929292/" + jwe + "/proxy"
	remote := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer remote.Close()

	sec, err := secreturl.Parse(remote.URL + secPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := secreturl.SaveFile(filepath.Join(xdgDir, "kgrun.url"), sec); err != nil {
		t.Fatal(err)
	}

	baseArgs := []string{"kgrun", "stop", "--keep-proxy", "--timeout", "2s"}

	t.Run("tty_default_renders_text", func(t *testing.T) {
		setTestTTY(t, true)
		code, out, _ := runKgrunCaptured(t, baseArgs)
		if code != 1 {
			t.Fatalf("code=%d want 1 (out=%q)", code, out)
		}
		if !strings.Contains(out, "STOPPED") || !strings.Contains(out, "PROXY") || !strings.Contains(out, "ERROR") {
			t.Fatalf("expected stop text summary on TTY, got:\n%s", out)
		}
		if strings.Contains(out, jwe) {
			t.Fatalf("secret JWE leaked in stop text output:\n%s", out)
		}
	})

	t.Run("non_tty_default_renders_json", func(t *testing.T) {
		setTestTTY(t, false)
		code, out, _ := runKgrunCaptured(t, baseArgs)
		if code != 1 {
			t.Fatalf("code=%d want 1 (out=%q)", code, out)
		}
		var res stopResult
		if err := json.Unmarshal([]byte(out), &res); err != nil {
			t.Fatalf("expected valid JSON on non-TTY, got %q: %v", out, err)
		}
		if res.Stopped || !res.KeptProxy || res.Error == "" {
			t.Fatalf("unexpected stop JSON result: %+v", res)
		}
	})

	t.Run("non_tty_format_text_and_json_false", func(t *testing.T) {
		setTestTTY(t, false)
		for _, flagArg := range []string{"--format=text", "--json=false"} {
			code, out, _ := runKgrunCaptured(t, append(append([]string{}, baseArgs...), flagArg))
			if code != 1 {
				t.Fatalf("%s: code=%d want 1", flagArg, code)
			}
			if !strings.Contains(out, "STOPPED") || !strings.Contains(out, "kept") {
				t.Fatalf("%s: expected stop text output, got:\n%s", flagArg, out)
			}
		}
	})

	t.Run("tty_format_json_and_json_flag", func(t *testing.T) {
		setTestTTY(t, true)
		for _, flagArg := range []string{"--format=json", "--json"} {
			code, out, _ := runKgrunCaptured(t, append(append([]string{}, baseArgs...), flagArg))
			if code != 1 {
				t.Fatalf("%s: code=%d want 1", flagArg, code)
			}
			var res stopResult
			if err := json.Unmarshal([]byte(out), &res); err != nil {
				t.Fatalf("%s: expected valid JSON, got %q: %v", flagArg, out, err)
			}
		}
	})
}
