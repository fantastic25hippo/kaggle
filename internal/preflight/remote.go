package preflight

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func checkRemote(ctx context.Context, opts Options) ([]Check, *probe.Report, *secreturl.SecretURL) {
	resolve := opts.ResolveURL
	if resolve == nil {
		resolve = secreturl.Resolve
	}
	secret, err := resolve(secreturl.ResolveOptions{
		Args:      opts.Args,
		ReadStdin: opts.ReadStdin,
		Stdin:     opts.Stdin,
	})
	if err != nil {
		detail := fmt.Sprintf("cannot resolve Kaggle URL for remote probe: %s", secreturl.ScrubJWEPath(err.Error()))
		rem := "kgrun save-url (or pass URL via stdin with --read-stdin)"
		if errors.Is(err, secreturl.ErrMissingEnvVar) {
			detail = "no Kaggle URL available for --remote probe"
		}
		return []Check{{
			Name:        "remote_probe",
			Status:      StatusFail,
			Detail:      detail,
			Remediation: rem,
		}}, nil, nil
	}

	runProbe := opts.RunProbe
	if runProbe == nil {
		runProbe = func(ctx context.Context, s *secreturl.SecretURL, timeout time.Duration) probe.Report {
			hc := s.HTTPClient(nil, timeout)
			jc := jws.New(s, hc)
			return probe.RunWithBoot(ctx, s, hc, jc)
		}
	}
	rep := runProbe(ctx, secret, opts.Timeout)
	checks := remoteReportChecks(rep, secret)
	return checks, &rep, secret
}

func remoteReportChecks(rep probe.Report, secret *secreturl.SecretURL) []Check {
	var checks []Check

	if rep.Kernels.OK {
		checks = append(checks, Check{
			Name:   "remote_kernels",
			Status: StatusPass,
			Detail: fmt.Sprintf("/api/kernels reachable (HTTP %d)", rep.Kernels.Status),
		})
	} else {
		detail := fmt.Sprintf("/api/kernels failed (class=%s", rep.Kernels.Class)
		if rep.Kernels.Status != 0 {
			detail += fmt.Sprintf(", status=%d", rep.Kernels.Status)
		}
		if rep.Kernels.Error != "" {
			detail += fmt.Sprintf(", error=%s", scrubString(rep.Kernels.Error, secret))
		}
		detail += ")"
		rem := "verify your Kaggle notebook session is running and retry 'kgrun check --remote'"
		if rep.Kernels.SessionExpired || rep.Kernels.Class == probe.ClassSessionExpired {
			rem = "kgrun save-url (refresh expired Kaggle Jupyter URL)"
		}
		checks = append(checks, Check{
			Name:        "remote_kernels",
			Status:      StatusFail,
			Detail:      detail,
			Remediation: rem,
		})
	}

	if rep.Health.OK {
		checks = append(checks, Check{
			Name:   "remote_health",
			Status: StatusPass,
			Detail: fmt.Sprintf("/proxy/8080/health healthy (HTTP %d)", rep.Health.Status),
		})
	} else if rep.Kernels.OK && rep.Health.Class == probe.ClassUpstreamUnavailable {
		checks = append(checks, Check{
			Name:        "remote_health",
			Status:      StatusWarn,
			Detail:      fmt.Sprintf("/proxy/8080/health not ready yet (HTTP %d %s)", rep.Health.Status, http.StatusText(rep.Health.Status)),
			Remediation: "kgrun up (start the remote inference engine)",
		})
	} else {
		detail := fmt.Sprintf("/proxy/8080/health failed (class=%s", rep.Health.Class)
		if rep.Health.Status != 0 {
			detail += fmt.Sprintf(", status=%d", rep.Health.Status)
		}
		if rep.Health.Error != "" {
			detail += fmt.Sprintf(", error=%s", scrubString(rep.Health.Error, secret))
		}
		detail += ")"
		rem := "kgrun up (or check 'kgrun logs')"
		if rep.Health.SessionExpired || rep.Health.Class == probe.ClassSessionExpired {
			rem = "kgrun save-url (refresh expired Kaggle Jupyter URL)"
		}
		checks = append(checks, Check{
			Name:        "remote_health",
			Status:      StatusFail,
			Detail:      detail,
			Remediation: rem,
		})
	}

	if rep.Kernels.OK {
		switch {
		case rep.Boot == nil:
			checks = append(checks, Check{
				Name:        "remote_boot",
				Status:      StatusWarn,
				Detail:      "no active boot state found at /tmp/kgrun/state/boot.json",
				Remediation: "kgrun up",
			})
		case rep.Boot.Error != "":
			checks = append(checks, Check{
				Name:        "remote_boot",
				Status:      StatusWarn,
				Detail:      fmt.Sprintf("could not read remote boot state: %s", scrubString(rep.Boot.Error, secret)),
				Remediation: "kgrun probe (or check 'kgrun logs')",
			})
		case strings.EqualFold(rep.Boot.State, "READY"):
			detail := fmt.Sprintf("remote boot state=%s", rep.Boot.State)
			if rep.Boot.PID > 0 {
				detail += fmt.Sprintf(" pid=%d", rep.Boot.PID)
			}
			if rep.Boot.PlanSHA256 != "" {
				sha := rep.Boot.PlanSHA256
				if len(sha) > 12 {
					sha = sha[:12]
				}
				detail += fmt.Sprintf(" plan=%s", sha)
			}
			checks = append(checks, Check{
				Name:   "remote_boot",
				Status: StatusPass,
				Detail: detail,
			})
		default:
			checks = append(checks, Check{
				Name:        "remote_boot",
				Status:      StatusWarn,
				Detail:      fmt.Sprintf("remote boot state=%s", rep.Boot.State),
				Remediation: "kgrun logs (or re-run 'kgrun up')",
			})
		}
	}

	return checks
}
