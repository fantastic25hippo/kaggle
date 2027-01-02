package supervisor_test

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func runSignalDuringHealthPollingCase(t *testing.T, sigName string, sig syscall.Signal) {
	t.Helper()
	env := newLocalSupervisorEnv(t)
	failCurl := "#!/usr/bin/env bash\nexit 22\n"
	if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(failCurl), 0o755); err != nil {
		t.Fatal(err)
	}
	childPidFile := filepath.Join(env.remoteDir, "state", "sig_child.pid")
	engineBody := []byte(fmt.Sprintf(
		"#!/usr/bin/env bash\nsleep 30 &\necho $! > %q\nwhile true; do sleep 0.1; done\n",
		childPidFile,
	))
	stageLocalInputs(t, env, 0o666, engineBody, "")

	cmd := exec.Command("bash", env.script, "start")
	cmd.Dir = env.remoteDir
	cmd.Env = append(os.Environ(),
		"KGRUN_REMOTE_DIR="+env.remoteDir,
		"PATH="+env.binDir+string(os.PathListSeparator)+os.Getenv("PATH"),
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	if err := cmd.Start(); err != nil {
		t.Fatalf("start supervisor: %v", err)
	}

	// Wait until supervisor enters STARTING with both engine and dmon running.
	var startingBS supervisor.BootState
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		raw, err := os.ReadFile(filepath.Join(env.remoteDir, "state", "boot.json"))
		if err == nil && json.Unmarshal(raw, &startingBS) == nil && startingBS.State == "STARTING" && startingBS.PID > 0 && startingBS.DmonPID > 0 {
			break
		}
		time.Sleep(25 * time.Millisecond)
	}
	if startingBS.State != "STARTING" || startingBS.PID <= 0 || startingBS.DmonPID <= 0 {
		_ = cmd.Process.Kill()
		_ = cmd.Wait()
		t.Fatalf("supervisor did not reach STARTING with engine+dmon: %+v (stderr=%q)", startingBS, stderr.String())
	}
	t.Cleanup(func() { killBootProcesses(startingBS) })

	if err := cmd.Process.Signal(sig); err != nil {
		t.Fatalf("signal %s: %v", sigName, err)
	}
	err := cmd.Wait()
	if err == nil {
		t.Fatalf("expected non-zero exit after %s", sigName)
	}

	bs := readLocalBootState(t, env.remoteDir)
	if bs.State != "FAILED" || !strings.Contains(bs.Error, sigName) {
		t.Fatalf("expected FAILED boot.json mentioning %s, got %+v", sigName, bs)
	}
	var outBS supervisor.BootState
	if jerr := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &outBS); jerr != nil || outBS.State != "FAILED" {
		t.Fatalf("expected valid FAILED JSON on stdout, got %q (err=%v)", stdout.String(), jerr)
	}
	waitGone := func(pid int, label string) {
		t.Helper()
		dl := time.Now().Add(2 * time.Second)
		for time.Now().Before(dl) {
			if !testPidRunning(pid) {
				return
			}
			time.Sleep(25 * time.Millisecond)
		}
		t.Fatalf("%s pid %d still running after %s", label, pid, sigName)
	}
	waitGone(startingBS.PID, "engine")
	waitGone(startingBS.DmonPID, "dmon")
	if rawChild, rerr := os.ReadFile(childPidFile); rerr == nil {
		if cpid, perr := strconv.Atoi(strings.TrimSpace(string(rawChild))); perr == nil && cpid > 0 {
			t.Cleanup(func() { _ = syscall.Kill(cpid, syscall.SIGKILL) })
			waitGone(cpid, "engine child")
		}
	}
}

func TestSupervisorTarExtractFailureEmitsFailedJSON(t *testing.T) {
	env := newLocalSupervisorEnv(t)
	const arcRel = "datasets/eng/corrupt.tar.gz"
	const modelRel = "models/m.gguf"
	arcPath := filepath.Join(env.inputRoot, arcRel)
	if err := os.MkdirAll(filepath.Dir(arcPath), 0o755); err != nil {
		t.Fatal(err)
	}
	corruptData := []byte("NOT-A-VALID-GZIP-TAR-ARCHIVE")
	if err := os.WriteFile(arcPath, corruptData, 0o644); err != nil {
		t.Fatal(err)
	}
	modelPath := filepath.Join(env.inputRoot, modelRel)
	if err := os.MkdirAll(filepath.Dir(modelPath), 0o755); err != nil {
		t.Fatal(err)
	}
	modelData := []byte("GGUF-DATA")
	if err := os.WriteFile(modelPath, modelData, 0o644); err != nil {
		t.Fatal(err)
	}
	planEnv := fmt.Sprintf(`PLAN_SHA256='plan-tar'
HARDWARE_ID='t4x2'
ENGINE_ID='eng-a'
ENGINE_VERSION='v1'
MODEL_ID='m-a'
HEALTH_PATH='/health'
HEALTH_TIMEOUT_S='5'
ENGINE_PORT='8080'
ENGINE_BIN_NAME='llama-server'
ENGINE_INPUT_BIN=''
ENGINE_INPUT_ARCHIVE='%s'
ENGINE_HF_URL=''
ENGINE_ARCHIVE_SHA256='%s'
ENGINE_BINARY_SHA256=''
MODEL_FILE_NAME='m.gguf'
MODEL_INPUT_PATH='%s'
MODEL_HF_URL=''
MODEL_VERIFY_MODE='sha256'
MODEL_SHA256='%s'
MODEL_SIZE_BYTES='%d'
MODEL_MAGIC_HEX=''
`, arcRel, testSHA256Hex(corruptData), modelRel, testSHA256Hex(modelData), len(modelData))
	if err := os.WriteFile(filepath.Join(env.remoteDir, "plan.env"), []byte(planEnv), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(env.remoteDir, "argv"), []byte("--host\n127.0.0.1\n"), 0o600); err != nil {
		t.Fatal(err)
	}

	cmd := exec.Command("bash", env.script, "start")
	cmd.Dir = env.remoteDir
	cmd.Env = append(os.Environ(),
		"KGRUN_REMOTE_DIR="+env.remoteDir,
		"PATH="+env.binDir+string(os.PathListSeparator)+os.Getenv("PATH"),
	)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	if err == nil {
		t.Fatalf("expected failure on corrupt tar.gz, stdout=%q", stdout.String())
	}

	bs := readLocalBootState(t, env.remoteDir)
	if bs.State != "FAILED" || !strings.Contains(bs.Error, "extract failed") {
		t.Fatalf("expected FAILED boot.json with extract error, got %+v", bs)
	}
	var outBS supervisor.BootState
	if jerr := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &outBS); jerr != nil {
		t.Fatalf("expected valid JSON on stdout, got %q (err=%v, stderr=%q)", stdout.String(), jerr, stderr.String())
	}
	if outBS.State != "FAILED" || !strings.Contains(outBS.Error, "extract failed") {
		t.Fatalf("unexpected stdout BootState: %+v", outBS)
	}
}

func TestSupervisorStopGuardedRefusesPgrpAndCmdlineMismatch(t *testing.T) {
	cases := []struct {
		name         string
		wrongPgrp    bool
		cmdlineMatch string
	}{
		{name: "pgrp_mismatch", wrongPgrp: true, cmdlineMatch: "sleep"},
		{name: "cmdline_mismatch", wrongPgrp: false, cmdlineMatch: "definitely-not-this-process"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			env := newLocalSupervisorEnv(t)
			engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
			stageLocalInputs(t, env, 0o666, engineBody, "")

			// Spawn an unrelated setsid process to stand in for a reused/mismatched PID.
			bystander := exec.Command("sleep", "30")
			bystander.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
			if err := bystander.Start(); err != nil {
				t.Fatal(err)
			}
			bpid := bystander.Process.Pid
			t.Cleanup(func() {
				_ = syscall.Kill(-bpid, syscall.SIGKILL)
				_ = bystander.Wait()
			})
			bst := testProcStarttime(bpid)
			if bst == "" {
				t.Fatalf("failed to read starttime for bystander pid %d", bpid)
			}
			recordedPGID := bpid
			if tc.wrongPgrp {
				recordedPGID = bpid + 1
			}
			bootJSON := fmt.Sprintf(
				`{"state":"READY","pid":%d,"pgid":%d,"pid_starttime":"%s","cmdline_match":"%s","dmon_pid":0,"dmon_starttime":"","dmon_cmdline_match":""}`+"\n",
				bpid, recordedPGID, bst, tc.cmdlineMatch,
			)
			if err := os.WriteFile(filepath.Join(env.remoteDir, "state", "boot.json"), []byte(bootJSON), 0o600); err != nil {
				t.Fatal(err)
			}

			out, err := runLocalSupervisor(t, env)
			if err != nil {
				t.Fatalf("supervisor start failed: %v\n%s", err, out)
			}
			bs := readLocalBootState(t, env.remoteDir)
			t.Cleanup(func() { killBootProcesses(bs) })

			if !testPidRunning(bpid) {
				t.Fatalf("stop_guarded signaled bystander pid %d despite %s", bpid, tc.name)
			}
		})
	}
}

func TestSupervisorConcurrentStartSerializesAndReleasesLock(t *testing.T) {
	env := newLocalSupervisorEnv(t)
	// Delay first health check slightly so two concurrent starts overlap while holding the lock.
	slowCurl := `#!/usr/bin/env bash
for a in "$@"; do
  case "$a" in
    *"/health"*)
      sleep 0.4
      exit 0 ;;
  esac
done
exit 22
`
	if err := os.WriteFile(filepath.Join(env.binDir, "curl"), []byte(slowCurl), 0o755); err != nil {
		t.Fatal(err)
	}
	engineBody := []byte("#!/usr/bin/env bash\ntrap 'exit 0' TERM INT\nwhile true; do sleep 0.1; done\n")
	stageLocalInputs(t, env, 0o666, engineBody, "")

	var wg sync.WaitGroup
	outs := make([]string, 2)
	errs := make([]error, 2)
	for i := 0; i < 2; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			outs[idx], errs[idx] = runLocalSupervisor(t, env)
		}(i)
		if i == 0 {
			time.Sleep(100 * time.Millisecond)
			// Verify `status` does not block while start holds the lock.
			statusCmd := exec.Command("bash", env.script, "status")
			statusCmd.Env = append(os.Environ(), "KGRUN_REMOTE_DIR="+env.remoteDir)
			t0 := time.Now()
			if sout, serr := statusCmd.CombinedOutput(); serr != nil {
				t.Errorf("status failed while start held lock: %v (%s)", serr, string(sout))
			} else if time.Since(t0) > 250*time.Millisecond {
				t.Errorf("status blocked for %v while start held lock", time.Since(t0))
			}
		}
	}
	wg.Wait()
	for i := 0; i < 2; i++ {
		if errs[i] != nil {
			t.Fatalf("concurrent start %d failed: %v\n%s", i, errs[i], outs[i])
		}
	}
	var bs0, bs1 supervisor.BootState
	if err := json.Unmarshal([]byte(strings.TrimSpace(outs[0])), &bs0); err != nil {
		t.Fatalf("unmarshal start 0: %v (%q)", err, outs[0])
	}
	if err := json.Unmarshal([]byte(strings.TrimSpace(outs[1])), &bs1); err != nil {
		t.Fatalf("unmarshal start 1: %v (%q)", err, outs[1])
	}
	t.Cleanup(func() {
		killBootProcesses(bs0)
		killBootProcesses(bs1)
	})
	// Only one engine/dmon pair should remain running (the winner of the serialized runs).
	finalBS := readLocalBootState(t, env.remoteDir)
	if finalBS.State != "READY" || !testPidRunning(finalBS.PID) {
		t.Fatalf("final boot state not READY/running: %+v", finalBS)
	}
	otherPID := bs0.PID
	if otherPID == finalBS.PID {
		otherPID = bs1.PID
	}
	if otherPID != finalBS.PID && testPidRunning(otherPID) {
		t.Fatalf("earlier engine pid %d leaked alongside final pid %d", otherPID, finalBS.PID)
	}

	// Verify the lock file is NOT held by the background engine or dmon after start exits.
	lockPath := filepath.Join(env.remoteDir, "state", "supervisor.lock")
	lockFile, err := os.OpenFile(lockPath, os.O_RDWR, 0)
	if err != nil {
		t.Fatalf("open lock file: %v", err)
	}
	defer lockFile.Close()
	if err := syscall.Flock(int(lockFile.Fd()), syscall.LOCK_EX|syscall.LOCK_NB); err != nil {
		t.Fatalf("supervisor.lock still held after start exited while engine/dmon running: %v", err)
	}
	_ = syscall.Flock(int(lockFile.Fd()), syscall.LOCK_UN)
}
