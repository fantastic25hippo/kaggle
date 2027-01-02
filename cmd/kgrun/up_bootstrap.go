package main

import (
	"context"
	"log/slog"
	"math"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

const (
	engineStderrFetchTimeout    = 5 * time.Second
	maxStderrProgressSummaryLen = 2048
)

var (
	stageAndStartFn     = supervisor.StageAndStart
	fetchEngineStderrFn = supervisor.FetchEngineStderrSnippet
)

func remainingHealthTimeoutSec(ctx context.Context, fallback time.Duration) int {
	rem := fallback
	if dl, ok := ctx.Deadline(); ok {
		rem = time.Until(dl)
	}
	if rem <= 0 {
		return 1
	}
	return max(1, int(math.Ceil(rem.Seconds())))
}

func fetchBootstrapEngineStderr(ctx, sigCtx context.Context, jc *jws.Client, kid string, sec *secreturl.SecretURL, bs *supervisor.BootState, be error, saveStderr bool, flog *slog.Logger) string {
	var engineLog string
	shouldFetch := (be != nil && sigCtx.Err() == nil) || (bs != nil && (saveStderr || bs.State == "FAILED"))
	if shouldFetch {
		diagCtx, diagCancel := context.WithTimeout(context.WithoutCancel(ctx), engineStderrFetchTimeout)
		rawLog, le := fetchEngineStderrFn(diagCtx, jc, kid, supervisor.DefaultRemoteDir, supervisor.MaxEngineStderrBytes)
		diagCancel()
		if le == nil {
			engineLog = sec.Scrub(rawLog)
		} else {
			flog.Warn("engine_stderr_fetch_failed", "event", "engine_stderr_fetch_failed", "err", sec.ScrubError(le))
		}
	}
	if engineLog == "" && bs != nil && strings.TrimSpace(bs.StderrTail) != "" {
		engineLog = sec.Scrub(bs.StderrTail)
	}
	return engineLog
}

func reportBootstrapEngineStderr(engineLog string, flog *slog.Logger, prog *progressReporter) {
	trimmed := strings.TrimSpace(engineLog)
	if trimmed == "" {
		return
	}
	flog.Error("engine_stderr_tail", "event", "engine_stderr_tail", "stderr_tail", engineLog)
	summary := supervisor.BoundHeadTail(trimmed, maxStderrProgressSummaryLen)
	prog.logf("phase=diagnostics event=engine_stderr_tail\n%s", summary)
}
