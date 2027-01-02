package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

var idleExecuteStop = executeStop

type idleState struct {
	IdleTimeout  string `json:"idle_timeout,omitempty"`
	LastActivity string `json:"last_activity,omitempty"`
}

func idleStatePath(pidPath string) string {
	if strings.TrimSpace(pidPath) == "" {
		return ""
	}
	return pidPath + ".idle.json"
}

func removeIdleState(pidPath string) {
	if p := idleStatePath(pidPath); p != "" {
		_ = os.Remove(p)
	}
}

func writeFileAtomicNoFollow(path string, data []byte, perm os.FileMode) error {
	if fi, err := os.Lstat(path); err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular()) {
		return fmt.Errorf("refusing non-regular or symlink: %s", path)
	} else if err != nil && !os.IsNotExist(err) {
		return err
	}
	dir := filepath.Dir(path)
	base := filepath.Base(path)
	var f *os.File
	var tmpPath string
	for range 8 {
		var rnd [8]byte
		if _, err := rand.Read(rnd[:]); err != nil {
			return err
		}
		tmpPath = filepath.Join(dir, "."+base+".tmp-"+hex.EncodeToString(rnd[:]))
		var err error
		f, err = os.OpenFile(tmpPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY|syscall.O_NOFOLLOW, perm)
		if err == nil {
			break
		}
		if !os.IsExist(err) {
			return err
		}
	}
	if f == nil {
		return fmt.Errorf("failed to allocate temp file for %s", path)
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
	if err := f.Chmod(perm); err != nil {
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

func writeIdleState(pidPath string, timeout time.Duration, lastActivity time.Time) {
	p := idleStatePath(pidPath)
	if p == "" {
		return
	}
	st := idleState{
		IdleTimeout:  timeout.String(),
		LastActivity: lastActivity.UTC().Format(time.RFC3339),
	}
	raw, err := json.Marshal(st)
	if err != nil {
		return
	}
	_ = writeFileAtomicNoFollow(p, append(raw, '\n'), 0o600)
}

func readIdleState(pidPath string) (idleState, bool) {
	p := idleStatePath(pidPath)
	if p == "" {
		return idleState{}, false
	}
	f, err := openNoFollow(p, os.O_RDONLY, 0)
	if err != nil {
		return idleState{}, false
	}
	raw, err := io.ReadAll(f)
	_ = f.Close()
	if err != nil {
		return idleState{}, false
	}
	var st idleState
	if err := json.Unmarshal(raw, &st); err != nil {
		return idleState{}, false
	}
	return st, true
}

func resolveUpIdleTimeout(cliTimeout time.Duration, cliSet bool, defaultStr string) (time.Duration, error) {
	if cliTimeout < 0 {
		return 0, fmt.Errorf("invalid --idle-timeout: must be >= 0")
	}
	if cliSet {
		return cliTimeout, nil
	}
	raw := strings.TrimSpace(defaultStr)
	if raw == "" {
		return 0, nil
	}
	d, err := time.ParseDuration(raw)
	if err != nil || d < 0 {
		return 0, fmt.Errorf("invalid defaults idle_timeout %q", raw)
	}
	return d, nil
}

func buildServeArgs(listen, servedModelID string, aliases map[string]string) []string {
	args := []string{"serve", "--read-stdin", "--listen", listen}
	if servedModelID != "" {
		args = append(args, "--served-model", servedModelID)
	}
	if len(aliases) > 0 {
		keys := make([]string, 0, len(aliases))
		for k := range aliases {
			keys = append(keys, k)
		}
		sort.Strings(keys)
		for _, k := range keys {
			args = append(args, "--model-alias", k+"="+aliases[k])
		}
	}
	return args
}

func appendIdleServeArgs(args []string, idleTimeout time.Duration, pidPath string) []string {
	out := append([]string(nil), args...)
	if idleTimeout > 0 {
		out = append(out, "--idle-timeout", idleTimeout.String())
		if strings.TrimSpace(pidPath) != "" {
			out = append(out, "--pidfile", pidPath)
		}
	}
	return out
}

func triggerIdleStop(parent context.Context, secret *secreturl.SecretURL, pidPath string, timeout time.Duration, lastActivity time.Time, logger *slog.Logger, cancelServe context.CancelFunc) {
	if parent == nil {
		parent = context.Background()
	}
	if logger != nil {
		logger.Info("idle_autostop",
			"event", "idle_autostop",
			"idle_timeout", timeout.String(),
			"last_activity", lastActivity.UTC().Format(time.RFC3339),
		)
	}
	stopCtx, cancel := context.WithTimeout(parent, stopHardTimeoutCap)
	res := idleExecuteStop(stopCtx, secret, stopOptions{
		keepProxy:   false,
		keepKernel:  false,
		timeout:     stopHardTimeoutCap,
		vramTimeout: 15 * time.Second,
		baselineMiB: 256,
		pidPath:     pidPath,
	})
	cancel()
	if strings.TrimSpace(pidPath) != "" {
		_ = os.Remove(pidPath)
		removeIdleState(pidPath)
	}
	if logger != nil {
		if res.Stopped {
			logger.Info("idle_autostop_done", "event", "idle_autostop_done", "stopped", true, "health_down", res.HealthDown)
		} else {
			logger.Warn("idle_autostop_incomplete", "event", "idle_autostop_incomplete", "stopped", false, "err", secret.Scrub(res.Error))
		}
	}
	if cancelServe != nil {
		cancelServe()
	}
}
