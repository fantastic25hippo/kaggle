package main

import (
	"fmt"
	"io"
	"sort"
	"strconv"
	"strings"
	"text/tabwriter"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func writeUpText(w io.Writer, resp upResponse) error {
	status := "not ready"
	if resp.Ready {
		status = "ready"
	}
	if _, err := fmt.Fprintf(w, "Status: %s\nListen: %s\n", status, resp.Listen); err != nil {
		return err
	}
	if resp.ModelID != "" {
		fmt.Fprintf(w, "Model: %s\n", resp.ModelID)
	}
	if resp.EngineID != "" {
		fmt.Fprintf(w, "Engine: %s\n", resp.EngineID)
	}
	if resp.HardwareID != "" {
		fmt.Fprintf(w, "Hardware: %s\n", resp.HardwareID)
	}
	bootSummary := "skipped"
	switch {
	case resp.Noop:
		bootSummary = "reused"
	case resp.Bootstrapped:
		bootSummary = "bootstrapped"
	}
	fmt.Fprintf(w, "Remote: %s (upstream_ready=%t)\n", bootSummary, resp.UpstreamReady)
	fmt.Fprintf(w, "Local proxy: bound=%t v1_models_ready=%t\n", resp.LocalBound, resp.V1ModelsReady)
	if resp.PiSynced {
		fmt.Fprintln(w, "Pi config: synced")
	}
	if resp.UpTimingsMS.TotalMS > 0 {
		fmt.Fprintf(w, "Duration: %dms\n", resp.UpTimingsMS.TotalMS)
	}
	return nil
}

func formatProbeCheck(c probe.CheckResult) string {
	status := "fail"
	if c.OK {
		status = "ok"
	}
	parts := []string{status}
	if c.Status > 0 {
		parts = append(parts, fmt.Sprintf("http=%d", c.Status))
	}
	if c.Class != "" {
		parts = append(parts, "class="+c.Class)
	}
	if c.Error != "" {
		parts = append(parts, "error="+c.Error)
	}
	return strings.Join(parts, " ")
}

func writeProbeText(w io.Writer, rep probe.Report) error {
	overall := "fail"
	if rep.OK {
		overall = "ok"
	}
	if _, err := fmt.Fprintf(w, "Probe: %s", overall); err != nil {
		return err
	}
	if rep.Class != "" {
		fmt.Fprintf(w, " (class=%s)", rep.Class)
	}
	fmt.Fprintln(w)
	fmt.Fprintf(w, "Kernels: %s\n", formatProbeCheck(rep.Kernels))
	fmt.Fprintf(w, "Health: %s\n", formatProbeCheck(rep.Health))
	if rep.Boot != nil {
		parts := []string{}
		if rep.Boot.State != "" {
			parts = append(parts, "state="+rep.Boot.State)
		}
		if rep.Boot.PID > 0 {
			parts = append(parts, fmt.Sprintf("pid=%d", rep.Boot.PID))
		}
		if rep.Boot.Error != "" {
			parts = append(parts, "error="+rep.Boot.Error)
		}
		if len(parts) > 0 {
			fmt.Fprintf(w, "Boot: %s\n", strings.Join(parts, " "))
		}
	}
	return nil
}

func writeStatusText(w io.Writer, rep statusReport) error {
	proxyState := "unhealthy"
	if rep.LocalProxy.healthy() {
		proxyState = "healthy"
	}
	if _, err := fmt.Fprintf(w, "Local proxy: %s (listen=%s alive=%t reachable=%t", proxyState, rep.LocalProxy.Listen, rep.LocalProxy.Alive, rep.LocalProxy.Reachable); err != nil {
		return err
	}
	if rep.LocalProxy.PID > 0 {
		fmt.Fprintf(w, " pid=%d", rep.LocalProxy.PID)
	}
	if rep.LocalProxy.HealthStatus > 0 {
		fmt.Fprintf(w, " http=%d", rep.LocalProxy.HealthStatus)
	}
	fmt.Fprintln(w, ")")
	if rep.LocalProxy.IdleTimeout != "" {
		fmt.Fprintf(w, "Idle timeout: %s (last_activity=%s)\n", rep.LocalProxy.IdleTimeout, rep.LocalProxy.LastActivity)
	}
	if rep.LocalProxy.Error != "" {
		fmt.Fprintf(w, "Local proxy error: %s\n", rep.LocalProxy.Error)
	}
	fmt.Fprintf(w, "Remote kernels: %d\n", rep.RemoteKernelsCount)
	if len(rep.RemoteBoot) > 0 {
		fmt.Fprintf(w, "Remote boot: %s\n", strings.TrimSpace(string(rep.RemoteBoot)))
	}
	if len(rep.RemoteGPU) > 0 {
		fmt.Fprintf(w, "Remote GPU: %s\n", strings.TrimSpace(string(rep.RemoteGPU)))
	}
	if rep.RemoteErr != "" {
		fmt.Fprintf(w, "Remote error: %s\n", rep.RemoteErr)
	}
	return nil
}

func writeStopText(w io.Writer, res stopResult) error {
	status := "failed"
	if res.Stopped {
		status = "stopped"
	}
	if _, err := fmt.Fprintf(w, "Stop: %s\n", status); err != nil {
		return err
	}
	fmt.Fprintf(w, "Engine: killed=%t dmon_killed=%t health_down=%t\n", res.KilledEngine, res.KilledDmon, res.HealthDown)
	fmt.Fprintf(w, "Local proxy: stopped=%t kept=%t\n", res.StoppedProxy, res.KeptProxy)
	fmt.Fprintf(w, "Jupyter: kernels_deleted=%d kernels_remaining=%d server_shutdown=%t kernel_kept=%t\n",
		res.KernelsDeleted, res.KernelsRemaining, res.ServerShutdown, res.KernelKept)
	if len(res.VRAMUsedMiB) > 0 {
		vals := make([]string, len(res.VRAMUsedMiB))
		for i, v := range res.VRAMUsedMiB {
			vals[i] = strconv.Itoa(v)
		}
		fmt.Fprintf(w, "VRAM MiB: %s\n", strings.Join(vals, ", "))
	}
	if res.Error != "" {
		fmt.Fprintf(w, "Error: %s\n", res.Error)
	}
	return nil
}

func writeVerifyText(w io.Writer, res *qualify.VerifyResult) error {
	if res == nil {
		_, err := fmt.Fprintln(w, "Verify: no result")
		return err
	}
	if res.Boot != nil {
		if _, err := fmt.Fprintf(w, "Boot: state=%s hardware=%s engine=%s model=%s\n",
			res.Boot.State, res.Boot.HardwareID, res.Boot.EngineID, res.Boot.ModelID); err != nil {
			return err
		}
	}
	if res.Workload != nil {
		overall := "fail"
		if res.Workload.Gates.OverallPass {
			overall = "pass"
		}
		fmt.Fprintf(w, "Workload: %s (suite=%s)\n", overall, res.Workload.SuiteID)
	}
	return nil
}

func writeQualifyText(w io.Writer, receipt map[string]any) error {
	if receipt == nil {
		_, err := fmt.Fprintln(w, "Qualify: no receipt")
		return err
	}
	if _, err := fmt.Fprintf(w, "Qualify: ok=%v\n", receipt["ok"]); err != nil {
		return err
	}
	for _, key := range []string{"phase_profile", "model", "mode", "receipt_path", "error"} {
		if v, ok := receipt[key]; ok && v != nil && fmt.Sprint(v) != "" {
			fmt.Fprintf(w, "%s: %v\n", key, v)
		}
	}
	if clauses, ok := receipt["clauses"].(map[string]any); ok && len(clauses) > 0 {
		names := make([]string, 0, len(clauses))
		for k := range clauses {
			names = append(names, k)
		}
		sort.Strings(names)
		fmt.Fprintf(w, "clauses: %s\n", strings.Join(names, ", "))
	}
	return nil
}

func writePiExportText(w io.Writer, cfg *config.PiProviderConfig) error {
	if cfg == nil {
		_, err := fmt.Fprintln(w, "No Pi provider configuration exported")
		return err
	}
	if _, err := fmt.Fprintf(w, "Base URL: %s\nAPI: %s\n", cfg.BaseURL, cfg.API); err != nil {
		return err
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	_, _ = fmt.Fprintln(tw, "ID\tNAME\tCONTEXT\tMAX_TOKENS\tREASONING")
	for _, m := range cfg.Models {
		_, _ = fmt.Fprintf(tw, "%s\t%s\t%d\t%d\t%t\n", m.ID, m.Name, m.ContextWindow, m.MaxTokens, m.Reasoning)
	}
	return tw.Flush()
}
