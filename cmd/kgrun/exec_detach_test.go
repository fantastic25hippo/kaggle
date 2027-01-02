package main

import (
	"bytes"
	"context"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestRunExecDetachFlagValidation(t *testing.T) {
	// --remote-timeout must be > 0 with --detach; rejected at parse time,
	// before any secret load or kernel contact.
	if ec := runExec(nil, []string{"--detach", "--remote-timeout", "0", "echo", "hi"}); ec != 2 {
		t.Fatalf("--remote-timeout 0 ec=%d want 2", ec)
	}
	if ec := runExec(nil, []string{"--detach", "--bogus-flag", "echo", "hi"}); ec != 2 {
		t.Fatalf("unknown flag ec=%d want 2", ec)
	}
}

func TestRunExecDetachedLogsJobIDAndRemoteDirOnFailure(t *testing.T) {
	jwe := "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..DET_IV.DET_CT.DET_TAG"
	secPath := "/k/55555555/" + jwe + "/proxy"
	sec, err := secreturl.Parse("https://example.invalid" + secPath)
	if err != nil {
		t.Fatal(err)
	}
	jc := jws.New(sec, nil)

	var logBuf bytes.Buffer
	origLog := stderrLog
	stderrLog = newLogger(&logBuf)
	defer func() { stderrLog = origLog }()

	execFn := func(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error) {
		if strings.Contains(script, "setsid") {
			return &jws.ExecResult{Stdout: "KGRUN_PID:4242\nKGRUN_START:555\n"}, nil
		}
		// Malformed poll output triggers immediate fail(err) with non-nil res containing JobID and RemoteDir.
		return &jws.ExecResult{Stdout: "KGRUN_SIZE:not-a-number " + secPath + "\n"}, nil
	}

	var stdout, stderr bytes.Buffer
	ec := runExecDetachedWithIO(context.Background(), jc, sec, "kid-1", "echo hi", time.Minute, false, &stdout, &stderr, execFn)
	if ec != 1 {
		t.Fatalf("ec=%d want 1", ec)
	}
	logged := logBuf.String()
	if !strings.Contains(logged, "job_id=") || !strings.Contains(logged, "remote_dir=/tmp/kgrun/jobs/") {
		t.Fatalf("expected job_id and remote_dir in failure log, got:\n%s", logged)
	}
	if strings.Contains(logged, jwe) || strings.Contains(logged, secPath) {
		t.Fatalf("secret leaked in failure log:\n%s", logged)
	}
}
