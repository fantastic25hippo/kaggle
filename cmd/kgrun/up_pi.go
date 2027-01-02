package main

import (
	"cmp"
	"errors"
	"fmt"
	"log/slog"
	"path/filepath"
	"strings"

	"github.com/fantastic25hippo/kaggle/internal/config"
)

func syncPiOnUp(configsDir, piDir, modelID string, ctxSize int, kvType, proxyListen string, bearerAuth bool, flog *slog.Logger, prog *progressReporter) (*config.SyncPiResult, error) {
	tPhase := prog.phaseStart("sync_pi")
	targetFile := ""
	if d := strings.TrimSpace(piDir); d != "" {
		targetFile = filepath.Join(d, "models.json")
	}
	res, err := config.SyncPi(config.SyncPiOptions{
		ConfigsDir:    configsDir,
		ModelsFile:    targetFile,
		ModelID:       modelID,
		ContextWindow: ctxSize,
		KVType:        kvType,
		ProxyListen:   proxyListen,
		BearerAuth:    bearerAuth,
	})
	if err != nil {
		prog.phaseFail("sync_pi", tPhase, err)
		return nil, err
	}
	for _, w := range res.Warnings {
		flog.Warn("up_sync_pi_warning", "event", "up_sync_pi_warning", "warning", w)
	}
	prog.phaseDone("sync_pi", tPhase, fmt.Sprintf("targets=%d", len(res.Targets)))
	return res, nil
}

func validateUpFlags(model string, ctxSize int, kvType string, skipBoot, reconf bool) error {
	if model != "" && strings.IndexFunc(model, func(r rune) bool {
		return !strings.ContainsRune("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-", r)
	}) >= 0 {
		return errors.New("invalid --model: must contain only [A-Za-z0-9._-]")
	}
	if ctxSize < 0 || (ctxSize > 0 && ctxSize < 512) {
		return errors.New("invalid --ctx: must be 0 or >= 512")
	}
	if kvType != "" && kvType != "f16" {
		return errors.New("invalid --kv-type: only f16 is supported")
	}
	if skipBoot && (reconf || model != "" || ctxSize > 0 || kvType != "") {
		return errors.New("--skip-bootstrap cannot be combined with --model, --ctx, --kv-type, --force, or --reconfigure")
	}
	return nil
}

func syncPiModelID(flagModel, respModel string) string {
	return cmp.Or(flagModel, respModel)
}
