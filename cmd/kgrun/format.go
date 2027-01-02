package main

import (
	"cmp"
	"encoding/json"
	"fmt"
	"io"
	"strconv"
	"strings"
	"text/tabwriter"
)

func writeStatusOutput(w io.Writer, format outputFormat, rep statusReport) error {
	if format == outputFormatText {
		return writeStatusText(w, rep)
	}
	return writeJSONTo(w, rep)
}

func writeStatusText(w io.Writer, rep statusReport) error {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	health := "unhealthy (unreachable)"
	if rep.LocalProxy.healthy() {
		health = fmt.Sprintf("healthy (HTTP %d)", rep.LocalProxy.HealthStatus)
	} else if rep.LocalProxy.Reachable {
		health = fmt.Sprintf("unhealthy (HTTP %d)", rep.LocalProxy.HealthStatus)
	}
	listen := cmp.Or(rep.LocalProxy.Listen, "-")
	pidStr := "- (not running)"
	if rep.LocalProxy.PID > 0 {
		state := "dead"
		if rep.LocalProxy.Alive {
			state = "alive"
		}
		pidStr = fmt.Sprintf("%d (%s)", rep.LocalProxy.PID, state)
	}
	idleStr := "disabled"
	if rep.LocalProxy.IdleTimeout != "" {
		idleStr = rep.LocalProxy.IdleTimeout
		if rep.LocalProxy.LastActivity != "" {
			idleStr = fmt.Sprintf("%s (last_activity=%s)", idleStr, rep.LocalProxy.LastActivity)
		}
	}

	_, _ = fmt.Fprintf(tw, "LOCAL_PROXY\t%s\n", health)
	_, _ = fmt.Fprintf(tw, "LISTEN\t%s\n", listen)
	_, _ = fmt.Fprintf(tw, "PID\t%s\n", pidStr)
	_, _ = fmt.Fprintf(tw, "IDLE_TIMEOUT\t%s\n", idleStr)
	_, _ = fmt.Fprintf(tw, "REMOTE_KERNELS\t%d\n", rep.RemoteKernelsCount)

	if len(rep.RemoteBoot) > 0 {
		var boot struct {
			State      string `json:"state"`
			ModelID    string `json:"model_id"`
			EngineID   string `json:"engine_id"`
			HardwareID string `json:"hardware_id"`
		}
		if err := json.Unmarshal(rep.RemoteBoot, &boot); err == nil {
			if boot.ModelID != "" {
				_, _ = fmt.Fprintf(tw, "MODEL\t%s\n", boot.ModelID)
			}
			if boot.EngineID != "" {
				_, _ = fmt.Fprintf(tw, "ENGINE\t%s\n", boot.EngineID)
			}
			if boot.HardwareID != "" {
				_, _ = fmt.Fprintf(tw, "HARDWARE\t%s\n", boot.HardwareID)
			}
			if boot.State != "" {
				_, _ = fmt.Fprintf(tw, "REMOTE_STATE\t%s\n", boot.State)
			}
		}
	}
	if rep.LocalProxy.Error != "" {
		_, _ = fmt.Fprintf(tw, "PROXY_ERROR\t%s\n", rep.LocalProxy.Error)
	}
	if rep.RemoteErr != "" {
		_, _ = fmt.Fprintf(tw, "REMOTE_ERROR\t%s\n", rep.RemoteErr)
	}
	return tw.Flush()
}

func writeUpOutput(w io.Writer, format outputFormat, resp upResponse) error {
	if format == outputFormatText {
		return writeUpText(w, resp)
	}
	return writeJSONTo(w, resp)
}

func writeUpText(w io.Writer, resp upResponse) error {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	bootstrapState := "skipped"
	if resp.Noop {
		bootstrapState = "reused (noop)"
	} else if resp.Bootstrapped {
		bootstrapState = "bootstrapped"
	}
	timings := []string{fmt.Sprintf("total=%dms", resp.UpTimingsMS.TotalMS)}
	addTiming := func(name string, ms int64) {
		if ms > 0 {
			timings = append(timings, fmt.Sprintf("%s=%dms", name, ms))
		}
	}
	addTiming("config", resp.UpTimingsMS.ConfigLoadMS)
	addTiming("kernel", resp.UpTimingsMS.EnsureKernelMS)
	addTiming("gpu", resp.UpTimingsMS.CollectGPUMS)
	addTiming("plan", resp.UpTimingsMS.PlanCompileMS)
	addTiming("stage", resp.UpTimingsMS.StageFilesMS)
	addTiming("start", resp.UpTimingsMS.SupervisorStartMS)
	addTiming("proxy", resp.UpTimingsMS.LocalProxyMS)
	addTiming("v1_models", resp.UpTimingsMS.V1ModelsReadyMS)

	_, _ = fmt.Fprintf(tw, "READY\t%t (local_bound=%t upstream_ready=%t v1_models_ready=%t)\n",
		resp.Ready, resp.LocalBound, resp.UpstreamReady, resp.V1ModelsReady)
	_, _ = fmt.Fprintf(tw, "LISTEN\t%s\n", cmp.Or(resp.Listen, "-"))
	_, _ = fmt.Fprintf(tw, "MODEL\t%s\n", cmp.Or(resp.ModelID, "-"))
	_, _ = fmt.Fprintf(tw, "ENGINE\t%s\n", cmp.Or(resp.EngineID, "-"))
	_, _ = fmt.Fprintf(tw, "HARDWARE\t%s\n", cmp.Or(resp.HardwareID, "-"))
	_, _ = fmt.Fprintf(tw, "BOOTSTRAP\t%s\n", bootstrapState)
	_, _ = fmt.Fprintf(tw, "PI_SYNCED\t%t\n", resp.PiSynced)
	_, _ = fmt.Fprintf(tw, "TIMINGS\t%s\n", strings.Join(timings, " "))
	return tw.Flush()
}

func writeStopOutput(w io.Writer, format outputFormat, out stopResult) error {
	if format == outputFormatText {
		return writeStopText(w, out)
	}
	return writeJSONTo(w, out)
}

func writeStopText(w io.Writer, out stopResult) error {
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	stoppedStr := strconv.FormatBool(out.Stopped)
	if out.RefusedMismatch {
		stoppedStr += " (refused_mismatch=true)"
	}
	proxyStr := "not_stopped"
	if out.KeptProxy {
		proxyStr = "kept"
	} else if out.StoppedProxy {
		proxyStr = "stopped"
	}
	kernelStr := fmt.Sprintf("deleted=%d remaining=%d server_shutdown=%t",
		out.KernelsDeleted, out.KernelsRemaining, out.ServerShutdown)
	if out.KernelKept {
		kernelStr = "kept"
	}
	vramStr := "-"
	if len(out.VRAMUsedMiB) > 0 {
		parts := make([]string, len(out.VRAMUsedMiB))
		for i, v := range out.VRAMUsedMiB {
			parts[i] = strconv.Itoa(v)
		}
		vramStr = strings.Join(parts, ", ") + " MiB"
	}

	_, _ = fmt.Fprintf(tw, "STOPPED\t%s\n", stoppedStr)
	_, _ = fmt.Fprintf(tw, "PROXY\t%s\n", proxyStr)
	_, _ = fmt.Fprintf(tw, "ENGINE\tkilled=%t dmon_killed=%t health_down=%t\n",
		out.KilledEngine, out.KilledDmon, out.HealthDown)
	_, _ = fmt.Fprintf(tw, "KERNELS\t%s\n", kernelStr)
	_, _ = fmt.Fprintf(tw, "VRAM_MIB\t%s\n", vramStr)
	if out.Error != "" {
		_, _ = fmt.Fprintf(tw, "ERROR\t%s\n", out.Error)
	}
	return tw.Flush()
}
