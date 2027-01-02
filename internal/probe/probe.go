package probe

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/healthcheck"
	"github.com/fantastic25hippo/kaggle/internal/httpbody"
	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const (
	DefaultTimeout = 15 * time.Second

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

func Run(ctx context.Context, s *secreturl.SecretURL, c *http.Client) Report {
	if c == nil {
		c = s.HTTPClient(nil, DefaultTimeout)
	}
	check := func(p string, isHealth bool) CheckResult {
		req, err := s.NewRequest(ctx, http.MethodGet, p, "", nil)
		var resp *http.Response
		if err == nil {
			resp, err = c.Do(req)
		}
		if err != nil {
			return CheckResult{
				Class: ClassTransport,
				Error: s.ScrubError(err).Error(),
			}
		}
		defer httpbody.DrainAndClose(resp.Body)
		if secreturl.IsSessionExpired(resp) {
			return CheckResult{
				Status:         resp.StatusCode,
				Class:          ClassSessionExpired,
				SessionExpired: true,
				Error:          "session expired",
			}
		}
		if resp.StatusCode == http.StatusOK {
			var verr error
			if isHealth {
				verr = healthcheck.ValidateHealthResponse(resp)
			} else {
				verr = healthcheck.ValidateKernelsResponse(resp)
			}
			if verr == nil {
				return CheckResult{
					OK:     true,
					Status: resp.StatusCode,
					Class:  ClassOK,
				}
			}
			return CheckResult{
				Status: resp.StatusCode,
				Class:  ClassUpstreamUnavailable,
				Error:  verr.Error(),
			}
		}
		cls := ClassUpstreamUnavailable
		if !isHealth && resp.StatusCode >= 500 {
			cls = ClassTransport
		}
		return CheckResult{
			Status: resp.StatusCode,
			Class:  cls,
			Error:  http.StatusText(resp.StatusCode),
		}
	}

	k := check("/api/kernels", false)
	h := check("/proxy/8080/health", true)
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
	case !h.OK:
		rep.Class = h.Class
	default:
		rep.Class = k.Class
	}
	return rep
}

// RunWithBoot runs the standard HTTP probe and, when /api/kernels is healthy and
// a JWS client is provided, fetches /tmp/kgrun/state/boot.json for state & plan_sha256.
func RunWithBoot(ctx context.Context, s *secreturl.SecretURL, c *http.Client, jc *jws.Client) Report {
	rep := Run(ctx, s, c)
	if !rep.Kernels.OK || jc == nil {
		return rep
	}
	bs, err := QueryBootState(ctx, jc)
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
	res, err := jc.ExecShell(ctx, kid, "cat /tmp/kgrun/state/boot.json 2>/dev/null || true", DefaultTimeout)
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
