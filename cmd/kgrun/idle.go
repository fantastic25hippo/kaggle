package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log/slog"
	"os"
	"sort"
	"strings"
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
	_ = writeFileNoFollow(p, append(raw, '\n'), 0o600)
}

func readIdleState(pidPath string) (idleState, bool) {
	p := idleStatePath(pidPath)
	if p == "" {
		return idleState{}, false
	}
	fi, err := os.Lstat(p)
	if err != nil || fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular() {
		return idleState{}, false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return idleState{}, false
	}
	var st idleState
	if err := json.Unmarshal(raw, &st); err != nil {
		return idleState{}, false
	}
	return st, true
}

type keepaliveState struct {
	Mode           string `json:"keepalive_mode,omitempty"`
	LastSuccess    string `json:"keepalive_last_success,omitempty"`
	LastResult     string `json:"keepalive_last_result,omitempty"`
	SessionExpired bool   `json:"keepalive_session_expired,omitempty"`
	Recovery       string `json:"keepalive_recovery,omitempty"`
}

func keepaliveStatePath(pidPath string) string {
	if strings.TrimSpace(pidPath) == "" {
		return ""
	}
	return pidPath + ".keepalive.json"
}

func writeKeepaliveState(pidPath string, st keepaliveState) {
	p := keepaliveStatePath(pidPath)
	if p == "" {
		return
	}
	raw, err := json.Marshal(st)
	if err != nil {
		return
	}
	_ = writeFileNoFollow(p, append(raw, '\n'), 0o600)
}

func readKeepaliveState(pidPath string) (keepaliveState, bool) {
	p := keepaliveStatePath(pidPath)
	if p == "" {
		return keepaliveState{}, false
	}
	fi, err := os.Lstat(p)
	if err != nil || fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular() {
		return keepaliveState{}, false
	}
	raw, err := os.ReadFile(p)
	if err != nil {
		return keepaliveState{}, false
	}
	var st keepaliveState
	if err := json.Unmarshal(raw, &st); err != nil {
		return keepaliveState{}, false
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

func triggerIdleStop(secret *secreturl.SecretURL, pidPath string, timeout time.Duration, lastActivity time.Time, logger *slog.Logger, cancelServe context.CancelFunc) {
	if logger != nil {
		logger.Info("idle_autostop",
			"event", "idle_autostop",
			"idle_timeout", timeout.String(),
			"last_activity", lastActivity.UTC().Format(time.RFC3339),
		)
	}
	stopCtx, cancel := context.WithTimeout(context.Background(), stopHardTimeoutCap)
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
