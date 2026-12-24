package probe

import (
	"context"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"io"
	"net/http"
	"time"
)

const DefaultTimeout = 15 * time.Second

type CheckResult struct {
	OK             bool   `json:"ok"`
	Status         int    `json:"status,omitempty"`
	SessionExpired bool   `json:"session_expired,omitempty"`
	Error          string `json:"error,omitempty"`
}
type Report struct {
	OK      bool        `json:"ok"`
	Kernels CheckResult `json:"kernels"`
	Health  CheckResult `json:"health"`
}

func Run(ctx context.Context, s *secreturl.SecretURL, c *http.Client) Report {
	if c == nil {
		c = s.HTTPClient(nil, DefaultTimeout)
	}
	check := func(p string) CheckResult {
		var resp *http.Response
		req, err := s.NewRequest(ctx, "GET", p, "", nil)
		if err == nil {
			resp, err = c.Do(req)
		}
		if err != nil {
			return CheckResult{SessionExpired: true, Error: s.ScrubError(err).Error()}
		}
		defer func() { _, _ = io.Copy(io.Discard, resp.Body); _ = resp.Body.Close() }()
		exp := secreturl.IsSessionExpired(resp)
		return CheckResult{OK: !exp && resp.StatusCode == 200, Status: resp.StatusCode, SessionExpired: exp, Error: map[bool]string{true: "session expired", false: map[bool]string{false: http.StatusText(resp.StatusCode)}[resp.StatusCode == 200]}[exp]}
	}
	k, h := check("/api/kernels"), check("/proxy/8080/health")
	return Report{OK: k.OK && h.OK, Kernels: k, Health: h}
}
