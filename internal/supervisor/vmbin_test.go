package supervisor_test

import (
	"bytes"
	"context"
	"errors"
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

	// Sibling missing -> clean error.
	if _, err := supervisor.LocateVMBinFrom("", exe); err == nil {
		t.Fatal("missing sibling: expected error")
	}
	// Sibling present + executable -> found.
	vm := writeFakeVMBin(t, siblingDir, "#!/bin/sh\n", 0755)
	got, err := supervisor.LocateVMBinFrom("", exe)
	if err != nil || got != vm {
		t.Fatalf("sibling locate: got=%q err=%v want %q", got, err, vm)
	}
	// Env override wins over sibling.
	envBin := writeFakeVMBin(t, filepath.Join(root, "elsewhere"), "#!/bin/sh\n", 0755)
	got, err = supervisor.LocateVMBinFrom(envBin, exe)
	if err != nil || got != envBin {
		t.Fatalf("env locate: got=%q err=%v want %q", got, err, envBin)
	}
	// Env set but missing -> clean error (no silent sibling fallback).
	if _, err := supervisor.LocateVMBinFrom(filepath.Join(root, "nope"), exe); err == nil {
		t.Fatal("missing env path: expected error")
	}
	// Env set but not executable -> clean error.
	noExec := writeFakeVMBin(t, filepath.Join(root, "noexec"), "#!/bin/sh\n", 0644)
	if _, err := supervisor.LocateVMBinFrom(noExec, exe); err == nil {
		t.Fatal("non-executable env path: expected error")
	}
	if _, err := supervisor.LocateVMBinFrom("", ""); err == nil {
		t.Fatal("empty exe path: expected error")
	}
}

// localBashExec executes staging scripts with real local bash (temp remote dirs).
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

func TestStageVMBinChunkedAndCached(t *testing.T) {
	root := t.TempDir()
	content := strings.Repeat("fake-kgrun-vm-binary ", 40)
	local := writeFakeVMBin(t, filepath.Join(root, "local"), content, 0755)
	sha, err := supervisor.VMBinSHA256(local)
	if err != nil {
		t.Fatal(err)
	}
	remoteDir := filepath.Join(root, "remote")
	exec := &localBashExec{}
	opts := supervisor.VMBinStageOptions{RemoteDir: remoteDir, ChunkBytes: 16}

	remotePath, err := supervisor.StageVMBin(context.Background(), exec, "kid", local, opts)
	if err != nil {
		t.Fatalf("StageVMBin: %v (calls=%v)", err, exec.calls)
	}
	wantPath := filepath.Join(remoteDir, "bin", "kgrun-vm-"+sha)
	if remotePath != wantPath {
		t.Fatalf("remotePath=%q want %q", remotePath, wantPath)
	}
	staged, err := os.ReadFile(wantPath)
	if err != nil || string(staged) != content {
		t.Fatalf("staged content mismatch: err=%v len=%d", err, len(staged))
	}
	if fi, _ := os.Stat(wantPath); fi == nil || fi.Mode()&0o111 == 0 {
		t.Fatalf("staged binary not executable: %v", fi)
	}
	chunkWrites := 0
	for _, c := range exec.calls {
		if strings.Contains(c, ">>") {
			chunkWrites++
		}
	}
	if chunkWrites < 2 {
		t.Fatalf("expected chunked upload with ChunkBytes=16, got %d chunk writes", chunkWrites)
	}

	// Second stage of the same SHA is a cache hit: exactly 1 dial, no chunk writes.
	exec.calls = nil
	again, err := supervisor.StageVMBin(context.Background(), exec, "kid", local, opts)
	if err != nil || again != wantPath {
		t.Fatalf("cached StageVMBin: path=%q err=%v", again, err)
	}
	if len(exec.calls) != 1 {
		t.Fatalf("expected exactly 1 ExecShell dial on cache hit, got %d: %v", len(exec.calls), exec.calls)
	}
	for _, c := range exec.calls {
		if strings.Contains(c, ">>") {
			t.Fatalf("cache hit must skip upload, saw chunk write: %s", c)
		}
	}
}

func TestStageVMBinProbeUploadHook(t *testing.T) {
	root := t.TempDir()
	content := "probe-upload-binary"
	local := writeFakeVMBin(t, filepath.Join(root, "local"), content, 0755)
	sha, _ := supervisor.VMBinSHA256(local)
	remoteDir := filepath.Join(root, "remote")
	var gotSHA, gotLocal, gotRemote string
	var gotChunk int
	var hookErr error
	opts := supervisor.VMBinStageOptions{
		RemoteDir:  remoteDir,
		ChunkBytes: 999,
		ProbeUpload: func(_ context.Context, _ supervisor.ShellExecutor, _, localPath, remotePath, s string, chunkBytes int) error {
			gotLocal, gotRemote, gotSHA, gotChunk = localPath, remotePath, s, chunkBytes
			data, rerr := os.ReadFile(localPath)
			if rerr != nil {
				hookErr = rerr
				return rerr
			}
			if err := os.MkdirAll(filepath.Dir(remotePath), 0755); err != nil {
				hookErr = err
				return err
			}
			if err := os.WriteFile(remotePath, data, 0755); err != nil {
				hookErr = err
				return err
			}
			return os.Chmod(remotePath, 0755)
		},
	}
	remotePath, err := supervisor.StageVMBin(context.Background(), &localBashExec{}, "kid", local, opts)
	if err != nil {
		t.Fatalf("StageVMBin probe: %v hookErr=%v", err, hookErr)
	}
	if gotSHA != sha || gotLocal != local || gotRemote != remotePath || gotChunk != 999 {
		t.Fatalf("probe args: sha=%q local=%q remote=%q chunk=%d", gotSHA, gotLocal, gotRemote, gotChunk)
	}
	if remotePath != supervisor.RemoteVMBinPath(remoteDir, sha) {
		t.Fatalf("unexpected remote path %q", remotePath)
	}
}

// restBashExec simulates Jupyter REST contents upload by writing the
// gzipped payload into the process working directory (the fake
// kernel's `pwd`), exercising uploadVMBinREST end to end.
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

func TestStageVMBinRESTPrimaryAndFallback(t *testing.T) {
	root := t.TempDir()
	content := strings.Repeat("fake-kgrun-vm-binary ", 40)
	local := writeFakeVMBin(t, filepath.Join(root, "local"), content, 0755)
	sha, err := supervisor.VMBinSHA256(local)
	if err != nil {
		t.Fatal(err)
	}
	remoteDir := filepath.Join(root, "remote")

	// REST primary: one PUT + pwd/gunzip finalize, no chunk writes.
	exec := &restBashExec{}
	remotePath, err := supervisor.StageVMBin(context.Background(), exec, "kid", local, supervisor.VMBinStageOptions{RemoteDir: remoteDir, ChunkBytes: 16})
	if err != nil {
		t.Fatalf("StageVMBin REST: %v (calls=%v)", err, exec.calls)
	}
	if exec.puts != 1 {
		t.Fatalf("expected exactly 1 REST PUT, got %d", exec.puts)
	}
	if len(exec.calls) != 2 {
		t.Fatalf("expected exactly 2 ExecShell dials on REST cache miss (mkdir+check, finalize+verify), got %d: %v", len(exec.calls), exec.calls)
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
	if _, err := os.Stat(filepath.Join(mustGetwd(t), "kgrun-vm-"+sha+".gz")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("REST gz payload should be cleaned up (err=%v)", err)
	}

	// REST failure falls back to chunked upload.
	exec2 := &restBashExec{putErr: os.ErrPermission}
	wantPath := supervisor.RemoteVMBinPath(remoteDir, sha)
	exec2.calls = nil
	remotePath2, err := supervisor.StageVMBin(context.Background(), exec2, "kid", local, supervisor.VMBinStageOptions{RemoteDir: filepath.Join(root, "remote2"), ChunkBytes: 16})
	if err != nil {
		t.Fatalf("StageVMBin fallback: %v (calls=%v)", err, exec2.calls)
	}
	if remotePath2 != supervisor.RemoteVMBinPath(filepath.Join(root, "remote2"), sha) || wantPath == remotePath2 {
		t.Fatalf("fallback remote path mismatch: %q vs %q", remotePath2, wantPath)
	}
	got2, err := os.ReadFile(remotePath2)
	if err != nil || string(got2) != content {
		t.Fatalf("fallback staged content mismatch: len=%d err=%v", len(got2), err)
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
