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

	// Second stage of the same SHA is a cache hit: no chunk writes.
	exec.calls = nil
	again, err := supervisor.StageVMBin(context.Background(), exec, "kid", local, opts)
	if err != nil || again != wantPath {
		t.Fatalf("cached StageVMBin: path=%q err=%v", again, err)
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

func TestStageVMBinErrors(t *testing.T) {
	if _, err := supervisor.StageVMBin(context.Background(), nil, "kid", "/nonexistent/kgrun-vm", supervisor.VMBinStageOptions{}); err == nil {
		t.Fatal("nil exec: expected error")
	}
	if _, err := supervisor.StageVMBin(context.Background(), &localBashExec{}, "kid", filepath.Join(t.TempDir(), "missing"), supervisor.VMBinStageOptions{}); err == nil {
		t.Fatal("missing local binary: expected error")
	}
}
