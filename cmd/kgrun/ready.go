package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	defaultUpReadyTimeout    = 10 * time.Second
	defaultChildDrainTimeout = 3 * time.Second
	maxReadyFileBytes        = 4096
)

var (
	upReadyTimeout    = defaultUpReadyTimeout
	childDrainTimeout = defaultChildDrainTimeout
	upExecutable      = os.Executable
	upWriteSecret     = defaultUpWriteSecret
	upSyncPi          = syncPiOnUp
)

func defaultUpWriteSecret(sec *secreturl.SecretURL, pw io.WriteCloser) error {
	writeErr := sec.WriteLine(pw)
	closeErr := pw.Close()
	return errors.Join(writeErr, closeErr)
}

func startServeChild(sd bool, exe string, attemptArgs []string, lf *os.File, env []string) (*exec.Cmd, io.WriteCloser, error) {
	sdArgs := append([]string{"--user", "--scope", "--unit=kgrun-serve-" + strconv.Itoa(os.Getpid()), "--collect", "--", exe}, attemptArgs...)
	cmd := map[bool]*exec.Cmd{true: exec.Command("systemd-run", sdArgs...), false: exec.Command(exe, attemptArgs...)}[sd]
	if !sd {
		cmd.SysProcAttr = &syscall.SysProcAttr{Setsid: true}
	}
	cmd.Stdout, cmd.Stderr, cmd.Env = lf, lf, env
	pw, err := cmd.StdinPipe()
	if err != nil {
		return nil, nil, err
	}
	if err := cmd.Start(); err != nil {
		_ = pw.Close()
		return nil, nil, err
	}
	return cmd, pw, nil
}

type readyWaitResult struct {
	localBound bool
	early      bool
	canceled   bool
	exitErr    error
}

func waitForServeReady(ctx context.Context, readyPath, nonce string, exited <-chan error, guard *upChildGuard) readyWaitResult {
	var res readyWaitResult
	timer := time.NewTimer(upReadyTimeout)
	ticker := time.NewTicker(tightPollInterval)
	defer timer.Stop()
	defer ticker.Stop()

	for !res.localBound && !res.early && !res.canceled {
		if payload, ok := readServeReadyFile(readyPath, nonce); ok {
			select {
			case res.exitErr = <-exited:
				guard.markExited(res.exitErr)
				res.early = true
			default:
				if isProcessAlive(payload.PID) {
					guard.childPID = payload.PID
					res.localBound = true
				}
			}
			if res.localBound || res.early {
				break
			}
		}
		select {
		case res.exitErr = <-exited:
			guard.markExited(res.exitErr)
			res.early = true
		case <-ctx.Done():
			res.canceled = true
		case <-timer.C:
			return res
		case <-ticker.C:
		}
	}
	return res
}

type serveReadyPayload struct {
	PID    int    `json:"pid"`
	Listen string `json:"listen"`
	Nonce  string `json:"nonce,omitempty"`
}

// openNoFollow creates/opens a regular file without following symlinks (O_NOFOLLOW).
func openNoFollow(path string, flags int, perm os.FileMode) (*os.File, error) {
	if fi, err := os.Lstat(path); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
		return nil, fmt.Errorf("refusing non-regular or symlink: %s", path)
	} else if err != nil && !os.IsNotExist(err) {
		return nil, err
	}
	return os.OpenFile(path, flags|syscall.O_NOFOLLOW, perm)
}

func writeFileNoFollow(path string, data []byte, perm os.FileMode) error {
	f, err := openNoFollow(path, os.O_CREATE|os.O_WRONLY|os.O_TRUNC, perm)
	if err != nil {
		return err
	}
	defer f.Close()
	if _, err := f.Write(data); err != nil {
		return err
	}
	return f.Chmod(perm)
}

func generateLaunchNonce() (string, error) {
	var b [16]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", err
	}
	return hex.EncodeToString(b[:]), nil
}

func createPrivateReadyPath(dir, nonce string) (string, error) {
	suffix := nonce
	if len(suffix) > 12 {
		suffix = suffix[:12]
	}
	p := filepath.Join(dir, fmt.Sprintf(".kgrun-ready-%d-%s.json", os.Getpid(), suffix))
	f, err := openNoFollow(p, os.O_CREATE|os.O_RDWR|os.O_EXCL, 0o600)
	if err != nil {
		return "", err
	}
	if err := f.Chmod(0o600); err != nil {
		_ = f.Close()
		_ = os.Remove(p)
		return "", err
	}
	if err := f.Close(); err != nil {
		_ = os.Remove(p)
		return "", err
	}
	return p, nil
}

func writeServeReadyFile(path string, payload serveReadyPayload) error {
	if fi, err := os.Lstat(path); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
		return fmt.Errorf("refusing non-regular or symlink ready file: %s", path)
	} else if err != nil && !os.IsNotExist(err) {
		return err
	}
	data, err := json.Marshal(payload)
	if err != nil {
		return err
	}
	data = append(data, '\n')
	tmpNonce, err := generateLaunchNonce()
	if err != nil {
		return err
	}
	tmpPath := fmt.Sprintf("%s.tmp.%d.%s", path, os.Getpid(), tmpNonce[:8])
	f, err := openNoFollow(tmpPath, os.O_CREATE|os.O_WRONLY|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	cleanup := true
	defer func() {
		if cleanup {
			_ = os.Remove(tmpPath)
		}
	}()
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Chmod(0o600); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpPath, path); err != nil {
		return err
	}
	cleanup = false
	return nil
}

func readServeReadyFile(path, expectedNonce string) (serveReadyPayload, bool) {
	if expectedNonce == "" {
		return serveReadyPayload{}, false
	}
	f, err := openNoFollow(path, os.O_RDONLY, 0)
	if err != nil {
		return serveReadyPayload{}, false
	}
	defer f.Close()
	raw, err := io.ReadAll(io.LimitReader(f, maxReadyFileBytes))
	if err != nil || len(raw) == 0 {
		return serveReadyPayload{}, false
	}
	var payload serveReadyPayload
	if err := json.Unmarshal(raw, &payload); err != nil {
		return serveReadyPayload{}, false
	}
	if payload.Nonce != expectedNonce || payload.PID <= 0 || payload.Listen == "" {
		return serveReadyPayload{}, false
	}
	return payload, true
}

func isProcessAlive(pid int) bool {
	return pid > 0 && syscall.Kill(pid, 0) == nil
}

func signalProcess(proc *os.Process, childPID int, sig syscall.Signal) {
	if proc != nil {
		_ = proc.Signal(sig)
	}
	if childPID > 0 && (proc == nil || childPID != proc.Pid) {
		_ = syscall.Kill(childPID, sig)
	}
}

func stopAndDrainChild(proc *os.Process, childPID int, exited <-chan error, timeout time.Duration) bool {
	if exited == nil {
		signalProcess(proc, childPID, syscall.SIGTERM)
		return true
	}
	select {
	case <-exited:
		return true
	default:
	}
	if timeout <= 0 {
		timeout = defaultChildDrainTimeout
	}
	grace := min(timeout/2, time.Second)
	if grace < 50*time.Millisecond {
		grace = timeout / 2
	}
	signalProcess(proc, childPID, syscall.SIGTERM)
	if grace > 0 {
		t := time.NewTimer(grace)
		select {
		case <-exited:
			t.Stop()
			return true
		case <-t.C:
		}
	}
	signalProcess(proc, childPID, syscall.SIGKILL)
	rem := timeout - grace
	if rem <= 0 {
		rem = 100 * time.Millisecond
	}
	t := time.NewTimer(rem)
	defer t.Stop()
	select {
	case <-exited:
		return true
	case <-t.C:
		return false
	}
}

type upChildGuard struct {
	proc      *os.Process
	childPID  int
	exited    <-chan error
	drained   bool
	exitErr   error
	pidPath   string
	wrotePID  bool
	readyPath string
	committed bool
}

func (g *upChildGuard) markExited(err error) {
	g.drained = true
	g.exitErr = err
}

func (g *upChildGuard) removeReadyFile() {
	if g.readyPath != "" {
		_ = os.Remove(g.readyPath)
		g.readyPath = ""
	}
}

func (g *upChildGuard) rollback(timeout time.Duration) {
	g.removeReadyFile()
	if g.committed {
		return
	}
	if !g.drained {
		stopAndDrainChild(g.proc, g.childPID, g.exited, timeout)
		g.drained = true
	}
	if g.wrotePID && g.pidPath != "" {
		_ = os.Remove(g.pidPath)
		g.wrotePID = false
	}
}
