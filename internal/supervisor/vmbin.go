package supervisor

import (
	"bytes"
	"cmp"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"os"
	"path"
	"path/filepath"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

const (
	// VMBinEnvVar overrides the local kgrun-vm binary location.
	VMBinEnvVar = "KGRUN_VM_BIN"
	// VMBinName is the staged VM-side helper binary name.
	VMBinName      = "kgrun-vm"
	vmCachedMarker = "__KGRUN_VM_CACHED__"
)

// contentsPutter is implemented by *jws.Client: Jupyter REST contents
// upload, proven ~2s live for the gzipped kgrun-vm (PR-3 gate).
type contentsPutter interface {
	PutContents(ctx context.Context, name string, content []byte) error
}

// ShellExecutor is the minimal JWS surface staging needs; *jws.Client satisfies it.
type ShellExecutor interface {
	ExecShell(ctx context.Context, kernelID, script string, timeout time.Duration) (*jws.ExecResult, error)
}

// VMBinStageOptions controls staging of kgrun-vm onto the VM.
type VMBinStageOptions struct {
	RemoteDir string // default DefaultRemoteDir; binary lands in <RemoteDir>/bin
	Timeout   time.Duration
}

func (o VMBinStageOptions) withDefaults() VMBinStageOptions {
	o.RemoteDir = cmp.Or(o.RemoteDir, DefaultRemoteDir)
	o.Timeout = cmp.Or(max(o.Timeout, 0), 30*time.Second)
	return o
}

func checkExecutable(p string) (string, error) {
	fi, err := os.Stat(p)
	if err != nil {
		return "", fmt.Errorf("kgrun-vm not found at %s: %w", p, err)
	}
	if fi.IsDir() {
		return "", fmt.Errorf("kgrun-vm at %s is a directory", p)
	}
	if fi.Mode()&0o111 == 0 {
		return "", fmt.Errorf("kgrun-vm at %s is not executable", p)
	}
	return p, nil
}

// LocateVMBin finds the local kgrun-vm binary: $KGRUN_VM_BIN when set,
// otherwise a sibling named kgrun-vm beside the running executable.
func LocateVMBin() (string, error) {
	exe, err := os.Executable()
	if err != nil {
		return "", fmt.Errorf("locate kgrun-vm: %w", err)
	}
	return LocateVMBinFrom(os.Getenv(VMBinEnvVar), exe)
}

// LocateVMBinFrom is LocateVMBin with injectable env/executable inputs (tests).
func LocateVMBinFrom(envVal, exePath string) (string, error) {
	if envVal != "" {
		return checkExecutable(envVal)
	}
	if exePath == "" {
		return "", errors.New("kgrun-vm: no executable path to locate sibling binary")
	}
	return checkExecutable(filepath.Join(filepath.Dir(exePath), VMBinName))
}

// VMBinSHA256 returns the hex SHA-256 of a local kgrun-vm binary.
func VMBinSHA256(localPath string) (string, error) { return sha256FileHex(localPath) }

func sha256FileHex(p string) (string, error) {
	f, err := os.Open(p)
	if err != nil {
		return "", err
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}

// RemoteVMBinPath is the cached staged location for a given binary SHA.
func RemoteVMBinPath(remoteDir, sha string) string {
	return path.Join(cmp.Or(remoteDir, DefaultRemoteDir), "bin", VMBinName+"-"+sha)
}

func execShellOK(ctx context.Context, exec ShellExecutor, kernelID, script string, timeout time.Duration, label string) (*jws.ExecResult, error) {
	res, err := exec.ExecShell(ctx, kernelID, script, timeout)
	if err != nil {
		return nil, err
	}
	if res == nil {
		return nil, fmt.Errorf("%s: nil result", label)
	}
	if res.ExitCode != 0 {
		return res, fmt.Errorf("%s failed (exit=%d): %s", label, res.ExitCode, strings.TrimSpace(res.Stderr))
	}
	return res, nil
}

// StageVMBin stages the local kgrun-vm binary at
// <RemoteDir>/bin/kgrun-vm-<sha256> on the VM via Jupyter REST
// PUT /api/contents. When that exact path already exists, is executable,
// and its remote SHA-256 matches, staging is a no-op (1 dial).
func StageVMBin(ctx context.Context, exec ShellExecutor, kernelID, localPath string, opts VMBinStageOptions) (string, error) {
	if exec == nil {
		return "", errors.New("stage kgrun-vm: nil shell executor")
	}
	opts = opts.withDefaults()
	if err := jws.ValidateRemoteDir(opts.RemoteDir); err != nil {
		return "", fmt.Errorf("stage kgrun-vm: %w", err)
	}
	if _, err := checkExecutable(localPath); err != nil {
		return "", err
	}
	sha, err := sha256FileHex(localPath)
	if err != nil {
		return "", fmt.Errorf("stage kgrun-vm: hash %s: %w", localPath, err)
	}
	remotePath := RemoteVMBinPath(opts.RemoteDir, sha)
	binDir := path.Dir(remotePath)
	check := fmt.Sprintf("mkdir -p %s && if [ -x %s ] && [ \"$(sha256sum %s | cut -d' ' -f1)\" = %s ]; then printf '%%s\\n' %s; fi",
		shellquote.Quote(binDir), shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(sha), vmCachedMarker)
	res, err := execShellOK(ctx, exec, kernelID, check, opts.Timeout, "mkdir and check cached kgrun-vm")
	if err != nil {
		return "", err
	}
	if strings.Contains(res.Stdout, vmCachedMarker) {
		return remotePath, nil
	}
	putter, ok := exec.(contentsPutter)
	if !ok {
		return "", errors.New("stage kgrun-vm: shell executor does not support Jupyter REST PUT /api/contents")
	}
	gotSHA, err := uploadVMBinREST(ctx, exec, kernelID, putter, localPath, remotePath, opts)
	if err != nil {
		return "", fmt.Errorf("stage kgrun-vm (REST): %w", err)
	}
	if got := strings.ToLower(strings.TrimSpace(gotSHA)); got != sha {
		return "", fmt.Errorf("stage kgrun-vm: remote sha256 mismatch: got %s want %s", got, sha)
	}
	return remotePath, nil
}

// uploadVMBinREST uploads the gzipped binary with a single Jupyter
// REST PUT /api/contents request, then finalizes and SHA-verifies it
// (gunzip + atomic mv + chmod + rm + sha256sum) with one ExecShell call
// referencing "$PWD" directly (the contents root is the kernel working
// directory, live-verified on T4x2).
func uploadVMBinREST(ctx context.Context, exec ShellExecutor, kernelID string, putter contentsPutter, localPath, remotePath string, opts VMBinStageOptions) (string, error) {
	data, err := os.ReadFile(localPath)
	if err != nil {
		return "", err
	}
	var gz bytes.Buffer
	gw := gzip.NewWriter(&gz)
	if _, err := gw.Write(data); err != nil {
		return "", err
	}
	if err := gw.Close(); err != nil {
		return "", err
	}
	name := path.Base(remotePath) + ".gz"
	if err := putter.PutContents(ctx, name, gz.Bytes()); err != nil {
		return "", err
	}
	tmpPath := remotePath + ".tmp"
	finalize := fmt.Sprintf("gz=\"$PWD\"/%s && gunzip -c \"$gz\" > %s && mv %s %s && chmod +x %s && rm -f \"$gz\" && test -x %s && sha256sum %s | cut -d' ' -f1",
		shellquote.Quote(name), shellquote.Quote(tmpPath), shellquote.Quote(tmpPath), shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(remotePath))
	res, err := execShellOK(ctx, exec, kernelID, finalize, opts.Timeout, "finalize and verify vm bin (REST)")
	if err != nil {
		return "", err
	}
	return res.Stdout, nil
}
