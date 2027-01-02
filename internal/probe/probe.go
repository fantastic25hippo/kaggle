package probe

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"strings"
	"time"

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
	rep, _, _ := run(ctx, s, c)
	return rep
}

func run(ctx context.Context, s *secreturl.SecretURL, c *http.Client) (Report, string, error) {
	if c == nil {
		c = s.HTTPClient(nil, DefaultTimeout)
	}
	check := func(p string, isHealth bool) (CheckResult, []byte) {
		req, err := s.NewRequest(ctx, http.MethodGet, p, "", nil)
		var resp *http.Response
		if err == nil {
			resp, err = c.Do(req)
		}
		if err != nil {
			return CheckResult{
				Class: ClassTransport,
				Error: s.ScrubError(err).Error(),
			}, nil
		}
		defer httpbody.DrainAndClose(resp.Body)
		if secreturl.IsSessionExpired(resp) {
			return CheckResult{
				Status:         resp.StatusCode,
				Class:          ClassSessionExpired,
				SessionExpired: true,
				Error:          "session expired",
			}, nil
		}
		if resp.StatusCode == http.StatusOK {
			var body []byte
			if !isHealth {
				body, _ = io.ReadAll(io.LimitReader(resp.Body, 1<<20))
			}
			return CheckResult{
				OK:     true,
				Status: resp.StatusCode,
				Class:  ClassOK,
			}, body
		}
		cls := ClassUpstreamUnavailable
		if !isHealth && resp.StatusCode >= 500 {
			cls = ClassTransport
		}
		return CheckResult{
			Status: resp.StatusCode,
			Class:  cls,
			Error:  http.StatusText(resp.StatusCode),
		}, nil
	}

	k, kBody := check("/api/kernels", false)
	h, _ := check("/proxy/8080/health", true)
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
	var kid string
	var kernelsErr error
	if k.OK && len(kBody) > 0 {
		var kernels []jws.Kernel
		if err := json.Unmarshal(kBody, &kernels); err != nil {
			kernelsErr = errors.New("invalid /api/kernels JSON")
		} else {
			for _, kn := range kernels {
				if id := strings.TrimSpace(kn.ID); id != "" {
					kid = id
					break
				}
			}
		}
	}
	return rep, kid, kernelsErr
}

// RunWithBoot runs the standard HTTP probe and, when /api/kernels is healthy and
// a JWS client is provided, fetches /tmp/kgrun/state/boot.json for state & plan_sha256
// reusing the kernel ID parsed from the initial GET /api/kernels response.
func RunWithBoot(ctx context.Context, s *secreturl.SecretURL, c *http.Client, jc *jws.Client) Report {
	rep, kid, kernelsErr := run(ctx, s, c)
	if !rep.Kernels.OK || jc == nil {
		return rep
	}
	if kernelsErr != nil {
		rep.Boot = &BootState{Error: kernelsErr.Error()}
		return rep
	}
	if kid == "" {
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

// QueryBootStateForKernel reads /tmp/kgrun/state/boot.json from the given kernel ID.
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
