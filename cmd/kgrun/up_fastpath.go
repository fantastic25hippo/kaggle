package main

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/collect"
	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/plan"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

const warmHealthProbeTimeout = 5 * time.Second

func checkUpstreamHealth(ctx context.Context, sec *secreturl.SecretURL, hc *http.Client, healthPath string) bool {
	if ctx.Err() != nil {
		return false
	}
	pTO := warmHealthProbeTimeout
	if dl, ok := ctx.Deadline(); ok {
		rem := time.Until(dl)
		if rem <= 0 {
			return false
		}
		pTO = min(pTO, rem)
	}
	hCtx, cancel := context.WithTimeout(ctx, pTO)
	defer cancel()
	path := "/proxy/8080" + cmp.Or(healthPath, "/health")
	hreq, err := sec.NewRequest(hCtx, http.MethodGet, path, "", nil)
	if err != nil {
		return false
	}
	hresp, err := hc.Do(hreq)
	if err != nil {
		return false
	}
	httpbody.DrainAndClose(hresp.Body)
	return hresp.StatusCode == http.StatusOK
}

// tryWarmRemoteReuse checks whether the remote engine is already healthy and
// running a READY boot.json whose plan_sha256 matches the requested plan.
// It checks HTTP /proxy/8080/health first so cold VMs incur zero extra JWS
// ExecShell round-trips.
func tryWarmRemoteReuse(
	ctx context.Context,
	sec *secreturl.SecretURL,
	hc *http.Client,
	jc *jws.Client,
	kid string,
	bundle *config.Bundle,
	baseReq plan.Request,
	needsP2P bool,
	healthPath string,
) (*plan.RunPlan, *supervisor.BootState, bool, bool) {
	if !checkUpstreamHealth(ctx, sec, hc, healthPath) {
		return nil, nil, false, false
	}
	reqFalse := baseReq
	reqFalse.LiveP2P = false
	rpFalse, err := plan.Compile(bundle, reqFalse)
	if err != nil {
		return nil, nil, false, false
	}
	var rpTrue *plan.RunPlan
	if needsP2P {
		reqTrue := baseReq
		reqTrue.LiveP2P = true
		if compiled, cerr := plan.Compile(bundle, reqTrue); cerr == nil {
			rpTrue = compiled
		}
	}
	res, err := jc.ExecShell(ctx, kid, "cat /tmp/kgrun/state/boot.json 2>/dev/null || true", 15*time.Second)
	if err != nil || res == nil {
		return nil, nil, false, false
	}
	raw := strings.TrimSpace(res.Stdout)
	if raw == "" {
		return nil, nil, false, false
	}
	var bs supervisor.BootState
	if err := json.Unmarshal([]byte(raw), &bs); err != nil {
		return nil, nil, false, false
	}
	if bs.State != "READY" {
		return nil, nil, false, false
	}
	if bs.PlanSHA256 == rpFalse.PlanSHA256 {
		bs.Reused = true
		return rpFalse, &bs, false, true
	}
	if needsP2P && rpTrue != nil && bs.PlanSHA256 == rpTrue.PlanSHA256 {
		bs.Reused = true
		return rpTrue, &bs, true, true
	}
	return nil, nil, false, false
}

func readProcArgv(pid int) ([]string, error) {
	raw, err := os.ReadFile(fmt.Sprintf("/proc/%d/cmdline", pid))
	if err != nil || len(raw) == 0 {
		return nil, err
	}
	parts := bytes.Split(raw, []byte{0})
	for len(parts) > 0 && len(parts[len(parts)-1]) == 0 {
		parts = parts[:len(parts)-1]
	}
	argv := make([]string, len(parts))
	for i, p := range parts {
		argv[i] = string(p)
	}
	return argv, nil
}

func serveArgsMatch(argv []string, listen, servedModel string, aliases map[string]string, idleTimeout time.Duration, pidPath string) bool {
	if len(argv) < 2 || argv[1] != "serve" {
		return false
	}
	fs, sf := buildServeFlagSet()
	fs.SetOutput(io.Discard)
	if err := fs.Parse(argv[2:]); err != nil || fs.NArg() != 0 {
		return false
	}
	if *sf.listen != listen {
		return false
	}
	if strings.TrimSpace(*sf.servedModel) != strings.TrimSpace(servedModel) {
		return false
	}
	if !maps.Equal(map[string]string(*sf.aliases), aliases) {
		return false
	}
	if *sf.idleTimeout != idleTimeout {
		return false
	}
	if idleTimeout > 0 && *sf.pidfile != pidPath {
		return false
	}
	return true
}

func localProxyHealthOK(listen string) bool {
	if listen == "" {
		return false
	}
	hc := &http.Client{
		Timeout: 2 * time.Second,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
	resp, err := hc.Get("http://" + listen + "/health")
	if err != nil {
		return false
	}
	httpbody.DrainAndClose(resp.Body)
	return resp.StatusCode == http.StatusOK
}

// canReuseLocalProxy reports whether the existing kgrun serve process in
// pidPath is alive, serving HTTP 200 on /health, and configured with the exact
// listen address, served model, aliases, and idle timeout requested.
func canReuseLocalProxy(pidPath, listen, servedModel string, aliases map[string]string, idleTimeout time.Duration) (int, bool) {
	b, err := os.ReadFile(pidPath)
	if err != nil {
		return 0, false
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 0 || pid == os.Getpid() || !isKgrunPID(pid) {
		return 0, false
	}
	p, _ := os.FindProcess(pid)
	if p.Signal(syscall.Signal(0)) != nil {
		return 0, false
	}
	argv, err := readProcArgv(pid)
	if err != nil || !serveArgsMatch(argv, listen, servedModel, aliases, idleTimeout, pidPath) {
		return 0, false
	}
	if !localProxyHealthOK(listen) {
		return 0, false
	}
	return pid, true
}

func engineNeedsP2P(eng config.Engine) bool {
	for _, ov := range eng.P2POverrides {
		if len(ov.Params)+len(ov.ExtraArgs)+len(ov.Env) > 0 {
			return true
		}
	}
	return false
}

func populateModelLoadStats(ba *collect.BootArtifact, bundle *config.Bundle, modelID string) {
	if ba == nil || ba.ModelSizeBytes != 0 || bundle == nil {
		return
	}
	var total int64
	for _, f := range bundle.Models[modelID].Artifact.Files {
		total += f.SizeBytes
	}
	if total > 0 {
		ba.ModelSizeBytes, ba.EffectiveLoadGiBS = total, collect.ComputeEffectiveLoadGiBS(total, int64(ba.TimingsMS["launch_to_ready"]))
	}
}

func deriveModelAliases(bundle *config.Bundle, rp *plan.RunPlan) (string, map[string]string) {
	if rp == nil {
		return "", nil
	}
	served := cmp.Or(rp.ServedModelID, rp.ModelID)
	if served == "" {
		return "", nil
	}
	aliases := map[string]string{}
	add := func(alias string) {
		if alias != "" && alias != served {
			aliases[alias] = served
		}
	}
	add(rp.ModelID)
	providerID := ""
	if bundle != nil {
		providerID = bundle.Defaults.ProviderID
		if m, ok := bundle.Models[rp.ModelID]; ok {
			add(m.DisplayName)
		}
	}
	if providerID != "" {
		if rp.ModelID != "" {
			add(providerID + "/" + rp.ModelID)
		}
		add(providerID + "/" + served)
	}
	if len(aliases) == 0 {
		return served, nil
	}
	return served, aliases
}
