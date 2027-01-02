package supervisor_test

import (
	"bytes"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

func writeFakeVMBin(t *testing.T, dir, content string, mode os.FileMode) string {
	t.Helper()
	if err := os.MkdirAll(dir, 0755); err != nil {
		t.Fatal(err)
	}
	p := filepath.Join(dir, "kgrun-vm")
	if err := os.WriteFile(p, []byte(content), mode); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(p, mode); err != nil {
		t.Fatal(err)
	}
	return p
}

func TestLocateVMBinFrom(t *testing.T) {
	root := t.TempDir()
	siblingDir := filepath.Join(root, "bin")
	exe := filepath.Join(siblingDir, "kgrun")
	if err := os.MkdirAll(siblingDir, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(exe, []byte("x"), 0755); err != nil {
		t.Fatal(err)
	}

	if _, err := supervisor.LocateVMBinFrom("", exe); err == nil {
		t.Fatal("missing sibling: expected error")
	}
	vm := writeFakeVMBin(t, siblingDir, "#!/bin/sh\n", 0755)
	got, err := supervisor.LocateVMBinFrom("", exe)
	if err != nil || got != vm {
		t.Fatalf("sibling locate: got=%q err=%v want %q", got, err, vm)
	}
	envBin := writeFakeVMBin(t, filepath.Join(root, "elsewhere"), "#!/bin/sh\n", 0755)
	got, err = supervisor.LocateVMBinFrom(envBin, exe)
	if err != nil || got != envBin {
		t.Fatalf("env locate: got=%q err=%v want %q", got, err, envBin)
	}
	if _, err := supervisor.LocateVMBinFrom(filepath.Join(root, "nope"), exe); err == nil {
		t.Fatal("missing env path: expected error")
	}
	noExec := writeFakeVMBin(t, filepath.Join(root, "noexec"), "#!/bin/sh\n", 0644)
	if _, err := supervisor.LocateVMBinFrom(noExec, exe); err == nil {
		t.Fatal("non-executable env path: expected error")
	}
	if _, err := supervisor.LocateVMBinFrom("", ""); err == nil {
		t.Fatal("empty exe path: expected error")
	}
}

type localBashExec struct{ calls []string }

func (e *localBashExec) ExecShell(_ context.Context, _, script string, _ time.Duration) (*jws.ExecResult, error) {
	e.calls = append(e.calls, script)
	cmd := exec.Command("bash", "-c", script)
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr
	err := cmd.Run()
	res := &jws.ExecResult{Stdout: stdout.String(), Stderr: stderr.String()}
	if err != nil {
		if ee, ok := err.(*exec.ExitError); ok {
			res.ExitCode = ee.ExitCode()
			return res, nil
		}
		return res, err
	}
	return res, nil
}

type restBashExec struct {
	localBashExec
	putErr error
	puts   int
}

func (e *restBashExec) PutContents(_ context.Context, name string, content []byte) error {
	e.puts++
	if e.putErr != nil {
		return e.putErr
	}
	cwd, err := os.Getwd()
	if err != nil {
		return err
	}
	return os.WriteFile(filepath.Join(cwd, name), content, 0o644)
}

func TestStageVMBinRESTOnlyAndCached(t *testing.T) {
	root := t.TempDir()
	content := strings.Repeat("fake-kgrun-vm-binary ", 40)
	local := writeFakeVMBin(t, filepath.Join(root, "local"), content, 0755)
	sha, err := supervisor.VMBinSHA256(local)
	if err != nil {
		t.Fatal(err)
	}
	remoteDir := filepath.Join(root, "remote")

	// REST upload: 1 PUT + 2 ExecShell dials (mkdir+check, finalize+verify).
	exec := &restBashExec{}
	remotePath, err := supervisor.StageVMBin(context.Background(), exec, "kid", local, supervisor.VMBinStageOptions{RemoteDir: remoteDir})
	if err != nil {
		t.Fatalf("StageVMBin REST: %v (calls=%v)", err, exec.calls)
	}
	if exec.puts != 1 {
		t.Fatalf("expected exactly 1 REST PUT, got %d", exec.puts)
	}
	if len(exec.calls) != 2 {
		t.Fatalf("expected exactly 2 ExecShell dials on REST cache miss, got %d: %v", len(exec.calls), exec.calls)
	}
	for _, c := range exec.calls {
		if strings.Contains(c, ".b64") {
			t.Fatalf("REST path must not chunk-upload, call: %s", c)
		}
	}
	got, err := os.ReadFile(remotePath)
	if err != nil || string(got) != content {
		t.Fatalf("REST staged content mismatch: len=%d err=%v", len(got), err)
	}
	if _, err := os.Stat(filepath.Join(mustGetwd(t), "kgrun-vm-"+sha+".gz")); !os.IsNotExist(err) {
		t.Fatalf("REST gz payload should be cleaned up (err=%v)", err)
	}

	// Second stage of the same SHA is a cache hit: 1 ExecShell dial, 0 REST PUTs.
	exec.calls = nil
	exec.puts = 0
	again, err := supervisor.StageVMBin(context.Background(), exec, "kid", local, supervisor.VMBinStageOptions{RemoteDir: remoteDir})
	if err != nil || again != remotePath {
		t.Fatalf("cached StageVMBin: path=%q err=%v", again, err)
	}
	if exec.puts != 0 || len(exec.calls) != 1 {
		t.Fatalf("expected 0 PUTs and 1 ExecShell dial on cache hit, got puts=%d calls=%d", exec.puts, len(exec.calls))
	}

	// REST failure must fail directly (no chunked fallback).
	exec2 := &restBashExec{putErr: os.ErrPermission}
	if _, err := supervisor.StageVMBin(context.Background(), exec2, "kid", local, supervisor.VMBinStageOptions{RemoteDir: filepath.Join(root, "remote2")}); err == nil {
		t.Fatal("expected error when REST PUT fails")
	}

	// Executor without PutContents must fail cleanly.
	if _, err := supervisor.StageVMBin(context.Background(), &localBashExec{}, "kid", local, supervisor.VMBinStageOptions{RemoteDir: filepath.Join(root, "remote3")}); err == nil {
		t.Fatal("expected error when executor does not implement PutContents")
	}
}

func mustGetwd(t *testing.T) string {
	t.Helper()
	cwd, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	return cwd
}

func TestStageVMBinErrors(t *testing.T) {
	if _, err := supervisor.StageVMBin(context.Background(), nil, "kid", "/nonexistent/kgrun-vm", supervisor.VMBinStageOptions{}); err == nil {
		t.Fatal("nil exec: expected error")
	}
	if _, err := supervisor.StageVMBin(context.Background(), &localBashExec{}, "kid", filepath.Join(t.TempDir(), "missing"), supervisor.VMBinStageOptions{}); err == nil {
		t.Fatal("missing local binary: expected error")
	}
}
