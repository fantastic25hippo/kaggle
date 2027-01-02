package probe

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	DefaultTimeout = 15 * time.Second
	maxKernelsBody = 1 << 20

	ClassOK                  = "ok"
	ClassTransport           = "transport"
	ClassSessionExpired      = "session_expired"
	ClassUpstreamUnavailable = "upstream_unavailable"
)

type CheckResult struct {
	OK             bool   `json:"ok"`
	Status         int    `json:"status,omitempty"`
	Class          string `json:"class,omitempty"`
	SessionExpired bool   `json:"session_expired,omitempty"`
	Error          string `json:"error,omitempty"`
}

type BootState struct {
	State      string `json:"state,omitempty"`
	PlanSHA256 string `json:"plan_sha256,omitempty"`
	PID        int    `json:"pid,omitempty"`
	PGID       int    `json:"pgid,omitempty"`
	Error      string `json:"error,omitempty"`
}

type Report struct {
	OK      bool        `json:"ok"`
	Class   string      `json:"class,omitempty"`
	Kernels CheckResult `json:"kernels"`
	Health  CheckResult `json:"health"`
	Boot    *BootState  `json:"boot,omitempty"`
}

func parseFirstKernelID(body []byte) string {
	var kernels []jws.Kernel
	if err := json.Unmarshal(body, &kernels); err != nil {
		return ""
	}
	for _, k := range kernels {
		if id := strings.TrimSpace(k.ID); id != "" {
			return id
		}
	}
	return ""
}

func run(ctx context.Context, s *secreturl.SecretURL, c *http.Client) (Report, string) {
	if c == nil {
		c = s.HTTPClient(nil, DefaultTimeout)
	}
	check := func(p string, isHealth bool) (CheckResult, string) {
		req, err := s.NewRequest(ctx, http.MethodGet, p, "", nil)
		var resp *http.Response
		if err == nil {
			resp, err = c.Do(req)
		}
		if err != nil {
			return CheckResult{
				Class: ClassTransport,
				Error: s.ScrubError(err).Error(),
			}, ""
		}
		var body []byte
		if !isHealth && resp.StatusCode == http.StatusOK && !secreturl.IsSessionExpired(resp) {
			body, _ = io.ReadAll(io.LimitReader(resp.Body, maxKernelsBody))
		}
		httpbody.DrainAndClose(resp.Body)
		if secreturl.IsSessionExpired(resp) {
			return CheckResult{
				Status:         resp.StatusCode,
				Class:          ClassSessionExpired,
				SessionExpired: true,
				Error:          "session expired",
			}, ""
		}
		if resp.StatusCode == http.StatusOK {
			kid := ""
			if !isHealth && len(body) > 0 {
				kid = parseFirstKernelID(body)
			}
			return CheckResult{
				OK:     true,
				Status: resp.StatusCode,
				Class:  ClassOK,
			}, kid
		}
		cls := ClassUpstreamUnavailable
		if !isHealth && resp.StatusCode >= 500 {
			cls = ClassTransport
		}
		return CheckResult{
			Status: resp.StatusCode,
			Class:  cls,
			Error:  http.StatusText(resp.StatusCode),
		}, ""
	}

	var (
		wg  sync.WaitGroup
		k   CheckResult
		h   CheckResult
		kid string
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		k, kid = check("/api/kernels", false)
	}()
	go func() {
		defer wg.Done()
		h, _ = check("/proxy/8080/health", true)
	}()
	wg.Wait()

	rep := Report{
		OK:      k.OK && h.OK,
		Kernels: k,
		Health:  h,
	}
	switch {
	case rep.OK:
		rep.Class = ClassOK
	case k.Class == ClassSessionExpired || h.Class == ClassSessionExpired:
		rep.Class = ClassSessionExpired
	case k.Class == ClassTransport:
		rep.Class = ClassTransport
	default:
		rep.Class = h.Class
	}
	return rep, kid
}

func Run(ctx context.Context, s *secreturl.SecretURL, c *http.Client) Report {
	rep, _ := run(ctx, s, c)
	return rep
}

// RunWithBoot runs the standard HTTP probe and, when /api/kernels is healthy and
// a JWS client is provided, fetches /tmp/kgrun/state/boot.json for state & plan_sha256
// reusing the kernel ID parsed from /api/kernels without a duplicate GET /api/kernels.
func RunWithBoot(ctx context.Context, s *secreturl.SecretURL, c *http.Client, jc *jws.Client) Report {
	rep, kid := run(ctx, s, c)
	if !rep.Kernels.OK || jc == nil || kid == "" {
		return rep
	}
	bs, err := QueryBootStateForKernel(ctx, jc, kid)
	if err != nil {
		errMsg := err.Error()
		if s != nil {
			errMsg = s.ScrubError(err).Error()
		}
		rep.Boot = &BootState{Error: errMsg}
		return rep
	}
	if bs != nil {
		rep.Boot = bs
	}
	return rep
}

// QueryBootState reads /tmp/kgrun/state/boot.json from an active Kaggle kernel via JWS.
// When no kernel is running, it returns (nil, nil) without starting a kernel.
func QueryBootState(ctx context.Context, jc *jws.Client) (*BootState, error) {
	if jc == nil {
		return nil, nil
	}
	kid, err := jc.FindKernel(ctx)
	if err != nil || kid == "" {
		return nil, err
	}
	return QueryBootStateForKernel(ctx, jc, kid)
}

// QueryBootStateForKernel reads /tmp/kgrun/state/boot.json from kernelID via JWS.
func QueryBootStateForKernel(ctx context.Context, jc *jws.Client, kernelID string) (*BootState, error) {
	if jc == nil || strings.TrimSpace(kernelID) == "" {
		return nil, nil
	}
	res, err := jc.ExecShell(ctx, kernelID, "cat /tmp/kgrun/state/boot.json 2>/dev/null || true", DefaultTimeout)
	if err != nil {
		return nil, err
	}
	raw := strings.TrimSpace(res.Stdout)
	if raw == "" {
		return nil, nil
	}
	var bs BootState
	if err := json.Unmarshal([]byte(raw), &bs); err != nil {
		return nil, err
	}
	return &bs, nil
}
