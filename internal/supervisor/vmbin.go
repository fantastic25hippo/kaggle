package supervisor

import (
	"bytes"
	"cmp"
	"compress/gzip"
	"context"
	"crypto/sha256"
	"encoding/base64"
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
	VMBinName = "kgrun-vm"
	// DefaultVMBinChunkBytes is the JWS chunked-fallback upload size for
	// kgrun-vm (PR-3 live gate: 32 KiB chunks need ~90 sequential WS
	// round-trips for ~2.9 MB base64 and are too slow; REST PUT is the
	// primary path when available).
	DefaultVMBinChunkBytes = 262144
	vmCachedMarker         = "__KGRUN_VM_CACHED__"
	vmMissingMarker        = "__KGRUN_VM_MISSING__"
	vmRESTFailMarker       = "__KGRUN_VM_REST_FAILED__"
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
	RemoteDir  string // default DefaultRemoteDir; binary lands in <RemoteDir>/bin
	ChunkBytes int    // base64 bytes per JWS ExecShell write; default DefaultVMBinChunkBytes (262144)
	Timeout    time.Duration
	// ProbeUpload, when set, replaces the default chunked upload (used by
	// the live gate to benchmark alternative transports such as larger
	// chunks or Jupyter REST PUT /api/contents). It must leave the verified
	// executable at remotePath; StageVMBin SHA-verifies afterwards either way.
	ProbeUpload func(ctx context.Context, exec ShellExecutor, kernelID, localPath, remotePath, sha string, chunkBytes int) error
}

func (o VMBinStageOptions) withDefaults() VMBinStageOptions {
	o.RemoteDir = cmp.Or(o.RemoteDir, DefaultRemoteDir)
	o.ChunkBytes = cmp.Or(max(o.ChunkBytes, 0), DefaultVMBinChunkBytes)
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
// <RemoteDir>/bin/kgrun-vm-<sha256> on the VM. When that exact path already
// exists, is executable, and its remote SHA-256 matches, staging is a no-op
// (once per VM). Otherwise the gzipped+base64 binary is uploaded in
// ChunkBytes JWS chunks, SHA-verified remotely, and chmod +x'ed atomically
// via a temp sibling. Returns the remote path.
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
	// Combined mkdir + cached-stage check: 1 dial on cache hit.
	check := fmt.Sprintf("mkdir -p %s && if [ -x %s ] && [ \"$(sha256sum %s | cut -d' ' -f1)\" = %s ]; then printf '%%s\\n' %s; fi",
		shellquote.Quote(binDir), shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(sha), vmCachedMarker)
	res, err := execShellOK(ctx, exec, kernelID, check, opts.Timeout, "mkdir and check cached kgrun-vm")
	if err != nil {
		return "", err
	}
	if strings.Contains(res.Stdout, vmCachedMarker) {
		return remotePath, nil
	}
	restVerified := false
	if opts.ProbeUpload != nil {
		if err := opts.ProbeUpload(ctx, exec, kernelID, localPath, remotePath, sha, opts.ChunkBytes); err != nil {
			return "", fmt.Errorf("stage kgrun-vm (probe upload): %w", err)
		}
	} else if putter, ok := exec.(contentsPutter); ok {
		if gotSHA, rerr := uploadVMBinREST(ctx, exec, kernelID, putter, localPath, remotePath, opts); rerr == nil {
			if got := strings.ToLower(strings.TrimSpace(gotSHA)); got != sha {
				return "", fmt.Errorf("stage kgrun-vm: remote sha256 mismatch: got %s want %s", got, sha)
			}
			restVerified = true
		} else if cerr := uploadVMBinChunked(ctx, exec, kernelID, localPath, remotePath, opts); cerr != nil {
			return "", cerr
		}
	} else if err := uploadVMBinChunked(ctx, exec, kernelID, localPath, remotePath, opts); err != nil {
		return "", err
	}
	if restVerified {
		return remotePath, nil
	}
	// Remote verify (probe & chunked fallback paths): executable + SHA match.
	verify := fmt.Sprintf("test -x %s && sha256sum %s | cut -d' ' -f1", shellquote.Quote(remotePath), shellquote.Quote(remotePath))
	res, err = execShellOK(ctx, exec, kernelID, verify, opts.Timeout, "verify staged kgrun-vm")
	if err != nil {
		return "", err
	}
	if got := strings.ToLower(strings.TrimSpace(res.Stdout)); got != sha {
		return "", fmt.Errorf("stage kgrun-vm: remote sha256 mismatch: got %s want %s", got, sha)
	}
	return remotePath, nil
}

func uploadVMBinChunked(ctx context.Context, exec ShellExecutor, kernelID, localPath, remotePath string, opts VMBinStageOptions) error {
	data, err := os.ReadFile(localPath)
	if err != nil {
		return fmt.Errorf("stage kgrun-vm: read %s: %w", localPath, err)
	}
	var gz bytes.Buffer
	gw := gzip.NewWriter(&gz)
	if _, err := gw.Write(data); err != nil {
		return err
	}
	if err := gw.Close(); err != nil {
		return err
	}
	b64 := base64.StdEncoding.EncodeToString(gz.Bytes())
	b64Path := remotePath + ".b64"
	tmpPath := remotePath + ".tmp"
	if _, err := execShellOK(ctx, exec, kernelID, ": > "+shellquote.Quote(b64Path), opts.Timeout, "truncate vm bin upload"); err != nil {
		return err
	}
	for off := 0; off < len(b64); off += opts.ChunkBytes {
		chunk := b64[off:min(off+opts.ChunkBytes, len(b64))]
		if _, err := execShellOK(ctx, exec, kernelID, fmt.Sprintf("printf '%%s' %s >> %s", shellquote.Quote(chunk), shellquote.Quote(b64Path)), opts.Timeout, "write vm bin chunk"); err != nil {
			return err
		}
	}
	finalize := fmt.Sprintf("base64 -d %s | gzip -d > %s && mv %s %s && chmod +x %s && rm -f %s",
		shellquote.Quote(b64Path), shellquote.Quote(tmpPath), shellquote.Quote(tmpPath), shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(b64Path))
	if _, err := execShellOK(ctx, exec, kernelID, finalize, opts.Timeout, "finalize vm bin"); err != nil {
		// Best-effort cleanup of partial artifacts.
		_, _ = execShellOK(ctx, exec, kernelID, "rm -f "+shellquote.Quote(b64Path)+" "+shellquote.Quote(tmpPath), opts.Timeout, "cleanup vm bin upload")
		return err
	}
	return nil
}

func gzipFile(localPath string) ([]byte, error) {
	data, err := os.ReadFile(localPath)
	if err != nil {
		return nil, err
	}
	var gz bytes.Buffer
	gw := gzip.NewWriter(&gz)
	if _, err := gw.Write(data); err != nil {
		return nil, err
	}
	if err := gw.Close(); err != nil {
		return nil, err
	}
	return gz.Bytes(), nil
}

func putVMBinREST(ctx context.Context, putter contentsPutter, localPath, remotePath string) error {
	gzBytes, err := gzipFile(localPath)
	if err != nil {
		return err
	}
	return putter.PutContents(ctx, path.Base(remotePath)+".gz", gzBytes)
}

func vmBinRESTFinalizeSnippet(remotePath, sha string) string {
	binDir := path.Dir(remotePath)
	name := path.Base(remotePath) + ".gz"
	tmpPath := remotePath + ".tmp"
	return fmt.Sprintf(
		"mkdir -p %s && gz=\"$PWD\"/%s && if gunzip -c \"$gz\" > %s && mv %s %s && chmod +x %s && rm -f \"$gz\" && [ -x %s ] && [ \"$(sha256sum %s 2>/dev/null | cut -d' ' -f1)\" = %s ]; then :; else rm -f %s; printf '%%s\\n' %s; exit 0; fi\n",
		shellquote.Quote(binDir), shellquote.Quote(name), shellquote.Quote(tmpPath),
		shellquote.Quote(tmpPath), shellquote.Quote(remotePath), shellquote.Quote(remotePath),
		shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(sha),
		shellquote.Quote(tmpPath), shellquote.Quote(vmRESTFailMarker),
	)
}

func verifyStagedVMBin(ctx context.Context, exec ShellExecutor, kernelID, remotePath, sha string, timeout time.Duration) error {
	verify := fmt.Sprintf("test -x %s && sha256sum %s | cut -d' ' -f1", shellquote.Quote(remotePath), shellquote.Quote(remotePath))
	res, err := execShellOK(ctx, exec, kernelID, verify, timeout, "verify staged kgrun-vm")
	if err != nil {
		return err
	}
	if got := strings.ToLower(strings.TrimSpace(res.Stdout)); got != sha {
		return fmt.Errorf("stage kgrun-vm: remote sha256 mismatch: got %s want %s", got, sha)
	}
	return nil
}

// uploadVMBinREST uploads the gzipped binary with a single Jupyter
// REST PUT /api/contents request, then finalizes and SHA-verifies it
// (gunzip + atomic mv + chmod + rm + sha256sum) with one ExecShell call
// referencing "$PWD" directly (the contents root is the kernel working
// directory, live-verified on T4x2). Any failure returns an error and
// the caller falls back to chunked.
func uploadVMBinREST(ctx context.Context, exec ShellExecutor, kernelID string, putter contentsPutter, localPath, remotePath string, opts VMBinStageOptions) (string, error) {
	if err := putVMBinREST(ctx, putter, localPath, remotePath); err != nil {
		return "", err
	}
	name := path.Base(remotePath) + ".gz"
	tmpPath := remotePath + ".tmp"
	finalize := fmt.Sprintf("gz=\"$PWD\"/%s && gunzip -c \"$gz\" > %s && mv %s %s && chmod +x %s && rm -f \"$gz\" && test -x %s && sha256sum %s | cut -d' ' -f1",
		shellquote.Quote(name), shellquote.Quote(tmpPath), shellquote.Quote(tmpPath), shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(remotePath), shellquote.Quote(remotePath))
	res, err := execShellOK(ctx, exec, kernelID, finalize, opts.Timeout, "finalize and verify vm bin (REST)")
	if err != nil {
		return "", err
	}
	return res.Stdout, nil
}
