package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync/atomic"
	"syscall"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/procguard"
)

func sha256HexBytes(b []byte) string {
	s := sha256.Sum256(b)
	return hex.EncodeToString(s[:])
}

func writeFakeNvidiaSMI(t *testing.T, dir, body string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, "nvidia-smi"), []byte(body), 0o755); err != nil {
		t.Fatal(err)
	}
}

func defaultFakeSMI() string {
	return `#!/usr/bin/env bash
case "$*" in
  *dmon*) trap 'exit 0' TERM INT; while true; do sleep 0.1; done ;;
  *memory.used*) echo 128; echo 128 ;;
  *) echo "5001, 0x0000000000000000" ;;
esac
`
}

func setupSuperviseTestFixture(t *testing.T, engineBody []byte, healthPort int, timeoutSec int) (remoteDir, inputRoot, binDir string) {
	t.Helper()
	root := t.TempDir()
	remoteDir = filepath.Join(root, "remote")
	inputRoot = filepath.Join(root, "input")
	binDir = filepath.Join(root, "bin")
	for _, d := range []string{remoteDir, inputRoot, binDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	writeFakeNvidiaSMI(t, binDir, defaultFakeSMI())

	engRel := "eng/llama-server"
	engPath := filepath.Join(inputRoot, engRel)
	if err := os.MkdirAll(filepath.Dir(engPath), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(engPath, engineBody, 0o666); err != nil {
		t.Fatal(err)
	}

	modRel := "models/m.gguf"
	modPath := filepath.Join(inputRoot, modRel)
	if err := os.MkdirAll(filepath.Dir(modPath), 0o755); err != nil {
		t.Fatal(err)
	}
	modData := []byte("GGUF-TEST-MODEL-PAYLOAD")
	if err := os.WriteFile(modPath, modData, 0o644); err != nil {
		t.Fatal(err)
	}

	sp := supervisorPlan{
		PlanSHA256:    "plan-sha-123",
		HardwareID:    "t4x2",
		EngineID:      "eng-a",
		EngineKind:    "llamacpp",
		EngineVersion: "v1",
		ModelID:       "m-a",
		Argv:          []string{"--host", "127.0.0.1", "-m", "__MODEL_PATH__"},
		Env:           map[string]string{"KGRUN_TEST_VAR": "hello"},
		Supervisor: supervisorMeta{
			HealthPath:         "/health",
			HealthTimeoutSec:   timeoutSec,
			EnginePort:         healthPort,
			EngineBinName:      "llama-server",
			EngineInputBin:     engRel,
			EngineBinarySHA256: sha256HexBytes(engineBody),
			ModelFileName:      "m.gguf",
			ModelInputPath:     modRel,
			ModelVerifyMode:    "fast_size_magic",
			ModelSizeBytes:     int64(len(modData)),
			ModelMagicHex:      "47475546",
		},
	}
	raw, _ := json.MarshalIndent(sp, "", "  ")
	if err := os.WriteFile(filepath.Join(remoteDir, "plan.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}
	return remoteDir, inputRoot, binDir
}

func killBootState(bs bootState) {
	if bs.PGID > 0 {
		_ = syscall.Kill(-bs.PGID, syscall.SIGKILL)
	}
	if bs.PID > 0 {
		_ = syscall.Kill(bs.PID, syscall.SIGKILL)
	}
	if bs.DmonPID > 0 {
		_ = syscall.Kill(bs.DmonPID, syscall.SIGKILL)
	}
}

func TestSuperviseStartInProcessHealthReuseAndStop(t *testing.T) {
	var polls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			http.NotFound(w, r)
			return
		}
		if polls.Add(1) < 3 {
			w.WriteHeader(http.StatusServiceUnavailable)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write([]byte(`{"status":"ok"}`))
	}))
	defer srv.Close()
	port, _ := strconv.Atoi(srv.URL[strings.LastIndex(srv.URL, ":")+1:])

	synthJWE := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV1.CT2.TAG3"
	synthGH := "ghp_AbCdEf1234567890"
	engineBody := []byte("#!/usr/bin/env bash\n" +
		"echo 'main: n_threads = 4 / 4' >&2\n" +
		"echo 'debug /k/98765432/" + synthJWE + "/proxy " + synthGH + "' >&2\n" +
		"trap 'exit 0' TERM INT\n" +
		"while true; do sleep 0.1; done\n")

	remoteDir, inputRoot, binDir := setupSuperviseTestFixture(t, engineBody, port, 10)
	// Put ONLY binDir + /usr/bin:/bin (no curl/kgrun-vm needed for health polling).
	t.Setenv("PATH", binDir+":/usr/bin:/bin")
	t.Setenv("LD_LIBRARY_PATH", "/custom/lib")

	var out, errb bytes.Buffer
	code := run([]string{
		"supervise", "start",
		"--remote-dir", remoteDir,
		"--input-root", inputRoot,
		"--health-poll-interval", "20ms",
	}, &out, &errb)
	if code != 0 {
		t.Fatalf("supervise start failed code=%d stdout=%q stderr=%q", code, out.String(), errb.String())
	}
	var bs bootState
	if err := json.Unmarshal(out.Bytes(), &bs); err != nil {
		t.Fatalf("invalid boot.json: %v (%s)", err, out.String())
	}
	t.Cleanup(func() { killBootState(bs) })

	if bs.State != "READY" || bs.StderrSink != "file" || bs.EngineSource != "kaggle_input" || bs.ModelSource != "kaggle_input" {
		t.Fatalf("unexpected bootState: %+v", bs)
	}
	if bs.PID <= 0 || bs.PGID <= 0 || bs.PIDStarttime == "" || bs.CmdlineMatch != "llama-server" {
		t.Fatalf("missing process identity fields: %+v", bs)
	}
	if bs.DmonPID <= 0 || bs.DmonStarttime == "" || bs.DmonCmdlineMatch != "nvidia-smi" {
		t.Fatalf("missing dmon identity fields: %+v", bs)
	}
	if polls.Load() < 3 {
		t.Fatalf("expected >=3 in-process HTTP polls, got %d", polls.Load())
	}
	if !strings.Contains(bs.StderrTail, "n_threads") || !strings.Contains(bs.StderrTail, "[REDACTED]") {
		t.Fatalf("unexpected stderr_tail: %q", bs.StderrTail)
	}
	if strings.Contains(bs.StderrTail, synthJWE) || strings.Contains(bs.StderrTail, synthGH) {
		t.Fatalf("secret leaked in stderr_tail: %q", bs.StderrTail)
	}

	// Second start without --force must reuse without restarting PID.
	out.Reset()
	errb.Reset()
	code = run([]string{"supervise", "start", "--remote-dir", remoteDir, "--input-root", inputRoot}, &out, &errb)
	if code != 0 || !strings.HasPrefix(out.String(), reusedMarker+"\n") {
		t.Fatalf("expected reuse marker on second start, code=%d out=%q err=%q", code, out.String(), errb.String())
	}
	var bsReuse bootState
	if err := json.Unmarshal([]byte(strings.TrimPrefix(out.String(), reusedMarker+"\n")), &bsReuse); err != nil {
		t.Fatalf("invalid reused boot.json: %v", err)
	}
	if bsReuse.PID != bs.PID {
		t.Fatalf("reused PID=%d want %d", bsReuse.PID, bs.PID)
	}

	// Status must return boot.json and gpu.json.
	if err := os.WriteFile(filepath.Join(remoteDir, "state", "gpu.json"), []byte(`{"ok":true}`), 0o600); err != nil {
		t.Fatal(err)
	}
	out.Reset()
	code = run([]string{"supervise", "status", "--remote-dir", remoteDir}, &out, &errb)
	if code != 0 {
		t.Fatalf("supervise status failed: %d %s", code, errb.String())
	}
	var stRes superviseStatusResult
	if err := json.Unmarshal(out.Bytes(), &stRes); err != nil {
		t.Fatalf("parse status json: %v", err)
	}
	if len(stRes.Boot) == 0 || len(stRes.GPU) == 0 {
		t.Fatalf("expected both boot and gpu in status, got %+v", stRes)
	}

	// Stop must terminate engine + dmon, remove dmon.pid, and report VRAM baseline OK.
	out.Reset()
	errb.Reset()
	code = run([]string{
		"supervise", "stop",
		"--remote-dir", remoteDir,
		"--vram-baseline-mib", "256",
		"--vram-timeout", "1s",
		"--term-grace", "200ms",
	}, &out, &errb)
	if code != 0 {
		t.Fatalf("supervise stop failed: %d %s", code, errb.String())
	}
	var stopRes superviseStopResult
	if err := json.Unmarshal(out.Bytes(), &stopRes); err != nil {
		t.Fatalf("parse stop json: %v (%s)", err, out.String())
	}
	if !stopRes.KilledEngine || !stopRes.KilledDmon || stopRes.RefusedMismatch || !stopRes.VRAMOK {
		t.Fatalf("unexpected stopRes: %+v", stopRes)
	}
	if _, err := os.Stat(filepath.Join(remoteDir, "state", "dmon.pid")); !os.IsNotExist(err) {
		t.Fatalf("dmon.pid should be removed on stop")
	}
}

func TestSuperviseStopRefusedMismatchFakeProc(t *testing.T) {
	root := t.TempDir()
	remoteDir := filepath.Join(root, "remote")
	stateDir := filepath.Join(remoteDir, "state")
	fakeProc := filepath.Join(root, "proc")
	binDir := filepath.Join(root, "bin")
	for _, d := range []string{stateDir, filepath.Join(fakeProc, "4242"), binDir} {
		if err := os.MkdirAll(d, 0o755); err != nil {
			t.Fatal(err)
		}
	}
	writeFakeNvidiaSMI(t, binDir, defaultFakeSMI())
	t.Setenv("PATH", binDir+":/usr/bin:/bin")

	stat := "4242 (python3) S 1 4242 4242 0 -1 4194304 0 0 0 0 0 0 0 0 20 0 1 0 99999 1000 100\n"
	if err := os.WriteFile(filepath.Join(fakeProc, "4242", "stat"), []byte(stat), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(fakeProc, "4242", "cmdline"), []byte("python3\x00other.py"), 0o644); err != nil {
		t.Fatal(err)
	}

	bs := bootState{
		PID: 4242, PGID: 4242, PIDStarttime: "11111", CmdlineMatch: "llama-server",
	}
	raw, _ := json.Marshal(bs)
	if err := os.WriteFile(filepath.Join(stateDir, "boot.json"), raw, 0o600); err != nil {
		t.Fatal(err)
	}

	var out, errb bytes.Buffer
	code := run([]string{
		"supervise", "stop",
		"--remote-dir", remoteDir,
		"--proc-root", fakeProc,
		"--vram-timeout", "100ms",
	}, &out, &errb)
	if code != 0 {
		t.Fatalf("supervise stop exited %d: %s", code, errb.String())
	}
	var res superviseStopResult
	if err := json.Unmarshal(out.Bytes(), &res); err != nil {
		t.Fatalf("parse stop json: %v", err)
	}
	if !res.RefusedMismatch || res.KilledEngine {
		t.Fatalf("expected RefusedMismatch=true KilledEngine=false, got %+v", res)
	}
}

func TestSuperviseStartFailureReapsDmonAndPreservesStderr(t *testing.T) {
	engineBody := []byte("#!/usr/bin/env bash\necho 'ENGINE_EARLY_EXIT_DIAG: fatal init error' >&2\nexit 1\n")
	remoteDir, inputRoot, binDir := setupSuperviseTestFixture(t, engineBody, 19999, 2)
	t.Setenv("PATH", binDir+":/usr/bin:/bin")

	var out, errb bytes.Buffer
	code := run([]string{
		"supervise", "start",
		"--remote-dir", remoteDir,
		"--input-root", inputRoot,
		"--health-poll-interval", "20ms",
	}, &out, &errb)
	if code == 0 {
		t.Fatalf("expected failure on immediate engine exit, got 0: %s", out.String())
	}
	var bs bootState
	if err := json.Unmarshal(out.Bytes(), &bs); err != nil {
		t.Fatalf("invalid failed boot.json: %v (%s)", err, out.String())
	}
	t.Cleanup(func() { killBootState(bs) })
	if bs.State != "FAILED" || !strings.Contains(bs.Error, "engine exited before health became ready") {
		t.Fatalf("unexpected failed bootState: %+v", bs)
	}
	if !strings.Contains(bs.StderrTail, "ENGINE_EARLY_EXIT_DIAG") {
		t.Fatalf("missing diagnostic in stderr_tail: %q", bs.StderrTail)
	}
	if _, err := os.Stat(filepath.Join(remoteDir, "state", "dmon.pid")); !os.IsNotExist(err) {
		t.Fatalf("dmon.pid not removed on failBoot")
	}
}

func TestProcGuardCLI(t *testing.T) {
	cmd := exec.Command("bash", "-c", "sleep 30")
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	pid := cmd.Process.Pid
	t.Cleanup(func() {
		_ = syscall.Kill(-pid, syscall.SIGKILL)
		_ = cmd.Wait()
	})

	var out, errb bytes.Buffer
	code := run([]string{"proc-guard", "starttime", strconv.Itoa(pid)}, &out, &errb)
	st := strings.TrimSpace(out.String())
	if code != 0 || st == "" {
		t.Fatalf("proc-guard starttime failed: code=%d out=%q err=%q", code, out.String(), errb.String())
	}
	wantStat, err := procguard.ReadStat(procguard.DefaultProcRoot, pid)
	if err != nil || wantStat.Starttime != st {
		t.Fatalf("starttime=%q want %q (err=%v)", st, wantStat.Starttime, err)
	}

	pidfile := filepath.Join(t.TempDir(), "job.pid")
	if err := os.WriteFile(pidfile, []byte(fmt.Sprintf("%d\n", pid)), 0o600); err != nil {
		t.Fatal(err)
	}

	// Mismatched starttime must refuse (KGRUN_KILL:UNVERIFIED).
	out.Reset()
	code = run([]string{
		"proc-guard", "kill",
		"--pid", strconv.Itoa(pid),
		"--pgid", strconv.Itoa(pid),
		"--starttime", "0",
		"--pidfile", pidfile,
		"--group",
		"--term-grace", "100ms",
	}, &out, &errb)
	if code != 0 || !strings.Contains(out.String(), "KGRUN_KILL:UNVERIFIED") {
		t.Fatalf("expected UNVERIFIED, got code=%d out=%q err=%q", code, out.String(), errb.String())
	}

	// Matching starttime must kill cleanly.
	out.Reset()
	code = run([]string{
		"proc-guard", "kill",
		"--pid", strconv.Itoa(pid),
		"--pgid", strconv.Itoa(pid),
		"--starttime", st,
		"--pidfile", pidfile,
		"--group",
		"--term-grace", "200ms",
	}, &out, &errb)
	if code != 0 || (!strings.Contains(out.String(), "KGRUN_KILL:TERMED") && !strings.Contains(out.String(), "KGRUN_KILL:KILLED")) {
		t.Fatalf("expected TERMED/KILLED, got code=%d out=%q err=%q", code, out.String(), errb.String())
	}
}
