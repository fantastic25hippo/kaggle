package preflight

import (
	"context"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/probe"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
	"github.com/fantastic25hippo/kaggle/internal/supervisor"
)

// Status represents the outcome of an individual preflight check or overall report.
type Status string

const (
	StatusPass Status = "PASS"
	StatusWarn Status = "WARN"
	StatusFail Status = "FAIL"
)

// Check is a single preflight diagnostic entry.
type Check struct {
	Name        string `json:"name"`
	Status      Status `json:"status"`
	Detail      string `json:"detail"`
	Remediation string `json:"remediation"`
}

// Report is the aggregated result of running kgrun preflight checks.
type Report struct {
	OK     bool          `json:"ok"`
	Status Status        `json:"status"`
	Checks []Check       `json:"checks"`
	Remote *probe.Report `json:"remote,omitempty"`
}

// Options configures preflight.Run. Injectable function fields default to the
// real local/remote helpers and are intended for unit tests.
type Options struct {
	ConfigsDir string
	PiDir      string
	Remote     bool
	Timeout    time.Duration
	Args       []string
	ReadStdin  bool
	Stdin      io.Reader

	// Optional overrides for testing (all read-only defaults when empty/nil).
	HomeDir        string
	T3SettingsFile string
	ModelsFile     string
	LocateVMBin    func() (string, error)
	RuntimeURLPath func() string
	EnvURL         func() string
	LookPath       func(string) (string, error)
	WaylandDisplay func() string
	ResolveURL     func(secreturl.ResolveOptions) (*secreturl.SecretURL, error)
	RunProbe       func(ctx context.Context, s *secreturl.SecretURL, timeout time.Duration) probe.Report
}

// Run executes the five read-only local preflight checks and, when opts.Remote
// is true, resolves the Kaggle URL and runs probe.RunWithBoot.
func Run(ctx context.Context, opts Options) Report {
	if ctx == nil {
		ctx = context.Background()
	}
	if opts.Timeout <= 0 {
		opts.Timeout = probe.DefaultTimeout
	}

	var loadedSecret *secreturl.SecretURL
	var checks []Check

	checks = append(checks, checkConfigs(opts.ConfigsDir))
	checks = append(checks, checkVMBin(opts.LocateVMBin))

	urlCheck, localSecret := checkRuntimeURL(opts)
	if localSecret != nil {
		loadedSecret = localSecret
	}
	checks = append(checks, urlCheck)
	checks = append(checks, checkClipboard(opts))
	checks = append(checks, checkAgentSettings(opts))

	var remoteRep *probe.Report
	if opts.Remote {
		remChecks, rep, remSecret := checkRemote(ctx, opts)
		if remSecret != nil {
			loadedSecret = remSecret
		}
		remoteRep = rep
		checks = append(checks, remChecks...)
	}

	report := buildReport(checks, remoteRep)
	scrubReport(&report, loadedSecret)
	return report
}

func buildReport(checks []Check, remote *probe.Report) Report {
	overall := StatusPass
	ok := true
	for _, c := range checks {
		switch c.Status {
		case StatusFail:
			overall = StatusFail
			ok = false
		case StatusWarn:
			if overall == StatusPass {
				overall = StatusWarn
			}
		}
	}
	return Report{
		OK:     ok,
		Status: overall,
		Checks: checks,
		Remote: remote,
	}
}

func scrubString(s string, sec *secreturl.SecretURL) string {
	if s == "" {
		return ""
	}
	if sec != nil {
		s = sec.Scrub(s)
	}
	return secreturl.ScrubJWEPath(s)
}

func scrubReport(rep *Report, sec *secreturl.SecretURL) {
	for i := range rep.Checks {
		rep.Checks[i].Detail = scrubString(rep.Checks[i].Detail, sec)
		rep.Checks[i].Remediation = scrubString(rep.Checks[i].Remediation, sec)
	}
	if rep.Remote != nil {
		rep.Remote.Kernels.Error = scrubString(rep.Remote.Kernels.Error, sec)
		rep.Remote.Health.Error = scrubString(rep.Remote.Health.Error, sec)
		if rep.Remote.Boot != nil {
			rep.Remote.Boot.Error = scrubString(rep.Remote.Boot.Error, sec)
		}
	}
}

func checkConfigs(explicitDir string) Check {
	dir := config.ResolveConfigsDir(explicitDir)
	defaultsPath := filepath.Join(dir, "defaults.json")
	fi, err := os.Stat(defaultsPath)
	if err != nil || !fi.Mode().IsRegular() {
		detail := fmt.Sprintf("defaults.json not found at %s", defaultsPath)
		if err != nil && !os.IsNotExist(err) {
			detail = fmt.Sprintf("cannot inspect %s: %v", defaultsPath, err)
		} else if err == nil && !fi.Mode().IsRegular() {
			detail = fmt.Sprintf("%s is not a regular file", defaultsPath)
		}
		return Check{
			Name:        "configs",
			Status:      StatusFail,
			Detail:      detail,
			Remediation: "kgrun check --configs-dir /path/to/configs (or export KGRUN_CONFIGS_DIR=/path/to/configs)",
		}
	}
	bundle, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		return Check{
			Name:        "configs",
			Status:      StatusFail,
			Detail:      fmt.Sprintf("failed to load configs from %s: %v", dir, err),
			Remediation: fmt.Sprintf("fix config errors under %s or pass --configs-dir /path/to/configs", dir),
		}
	}
	return Check{
		Name:   "configs",
		Status: StatusPass,
		Detail: fmt.Sprintf("loaded %s (%d models, default hardware=%s, engine=%s)", dir, len(bundle.Models), bundle.Defaults.DefaultHardware, bundle.Defaults.DefaultEngine),
	}
}

func checkVMBin(locate func() (string, error)) Check {
	if locate == nil {
		locate = supervisor.LocateVMBin
	}
	binPath, err := locate()
	if err != nil {
		rem := "make kgrun-vm (or export KGRUN_VM_BIN=/path/to/kgrun-vm)"
		if strings.Contains(err.Error(), "not executable") {
			rem = "chmod +x /path/to/kgrun-vm (or rebuild with 'make kgrun-vm')"
			if p := extractVMBinPath(err.Error()); p != "" {
				rem = fmt.Sprintf("chmod +x %s (or rebuild with 'make kgrun-vm')", p)
			}
		}
		return Check{
			Name:        "vm_bin",
			Status:      StatusFail,
			Detail:      err.Error(),
			Remediation: rem,
		}
	}
	return Check{
		Name:   "vm_bin",
		Status: StatusPass,
		Detail: fmt.Sprintf("executable kgrun-vm found at %s", binPath),
	}
}

func extractVMBinPath(errMsg string) string {
	const prefix = "kgrun-vm at "
	const suffix = " is not executable"
	if strings.HasPrefix(errMsg, prefix) && strings.HasSuffix(errMsg, suffix) {
		return strings.TrimSuffix(strings.TrimPrefix(errMsg, prefix), suffix)
	}
	return ""
}

func checkRuntimeURL(opts Options) (Check, *secreturl.SecretURL) {
	getURLPath := opts.RuntimeURLPath
	if getURLPath == nil {
		getURLPath = secreturl.RuntimeURLPath
	}
	getEnvURL := opts.EnvURL
	if getEnvURL == nil {
		getEnvURL = func() string { return os.Getenv(secreturl.EnvVar) }
	}

	urlPath := strings.TrimSpace(getURLPath())
	if urlPath != "" {
		fi, err := os.Lstat(urlPath)
		if err == nil {
			if fi.Mode()&os.ModeSymlink != 0 {
				return Check{
					Name:        "runtime_url",
					Status:      StatusFail,
					Detail:      fmt.Sprintf("runtime URL file %s is a symlink (must be a regular 0600 file)", urlPath),
					Remediation: fmt.Sprintf("rm %s && kgrun save-url", urlPath),
				}, nil
			}
			if !fi.Mode().IsRegular() {
				return Check{
					Name:        "runtime_url",
					Status:      StatusFail,
					Detail:      fmt.Sprintf("runtime URL file %s is not a regular file", urlPath),
					Remediation: fmt.Sprintf("rm -rf %s && kgrun save-url", urlPath),
				}, nil
			}
			if perm := fi.Mode().Perm(); perm&0o077 != 0 {
				return Check{
					Name:        "runtime_url",
					Status:      StatusFail,
					Detail:      fmt.Sprintf("runtime URL file %s has unsafe permissions %04o (must be 0600)", urlPath, perm),
					Remediation: fmt.Sprintf("chmod 0600 %s", urlPath),
				}, nil
			}
			sec, loadErr := secreturl.LoadFile(urlPath)
			if loadErr != nil {
				return Check{
					Name:        "runtime_url",
					Status:      StatusFail,
					Detail:      fmt.Sprintf("runtime URL file %s is invalid: %s", urlPath, secreturl.ScrubJWEPath(loadErr.Error())),
					Remediation: "kgrun save-url",
				}, nil
			}
			return Check{
				Name:   "runtime_url",
				Status: StatusPass,
				Detail: fmt.Sprintf("runtime URL file %s is valid (mode %04o)", urlPath, fi.Mode().Perm()),
			}, sec
		}
		if !os.IsNotExist(err) {
			return Check{
				Name:        "runtime_url",
				Status:      StatusFail,
				Detail:      fmt.Sprintf("cannot inspect runtime URL file %s: %v", urlPath, err),
				Remediation: fmt.Sprintf("check permissions on %s or set KGRUN_URL_FILE", urlPath),
			}, nil
		}
	}

	if envVal := strings.TrimSpace(getEnvURL()); envVal != "" {
		sec, err := secreturl.Parse(envVal)
		if err != nil {
			return Check{
				Name:        "runtime_url",
				Status:      StatusFail,
				Detail:      fmt.Sprintf("%s is set but invalid: %s", secreturl.EnvVar, secreturl.ScrubJWEPath(err.Error())),
				Remediation: "unset KAGGLE_JUPYTER_URL && kgrun save-url",
			}, nil
		}
		return Check{
			Name:   "runtime_url",
			Status: StatusPass,
			Detail: fmt.Sprintf("%s environment variable is set and valid", secreturl.EnvVar),
		}, sec
	}

	if urlPath == "" {
		return Check{
			Name:        "runtime_url",
			Status:      StatusWarn,
			Detail:      fmt.Sprintf("no Kaggle URL configured (%s is unset and neither KGRUN_URL_FILE nor XDG_RUNTIME_DIR is set)", secreturl.EnvVar),
			Remediation: "export XDG_RUNTIME_DIR=/run/user/$(id -u) && kgrun save-url",
		}, nil
	}
	return Check{
		Name:        "runtime_url",
		Status:      StatusWarn,
		Detail:      fmt.Sprintf("no Kaggle URL configured (%s does not exist and %s is unset)", urlPath, secreturl.EnvVar),
		Remediation: "kgrun save-url (or pipe URL via stdin: printf '%s\\n' '<kaggle-url>' | kgrun save-url)",
	}, nil
}

func checkClipboard(opts Options) Check {
	lookPath := opts.LookPath
	if lookPath == nil {
		lookPath = exec.LookPath
	}
	wayland := ""
	if opts.WaylandDisplay != nil {
		wayland = opts.WaylandDisplay()
	} else {
		wayland = os.Getenv("WAYLAND_DISPLAY")
	}

	tools := []string{"xclip", "xsel", "wl-paste"}
	if wayland != "" {
		tools = []string{"wl-paste", "xclip", "xsel"}
	}
	for _, tool := range tools {
		if resolved, err := lookPath(tool); err == nil {
			return Check{
				Name:   "clipboard",
				Status: StatusPass,
				Detail: fmt.Sprintf("found clipboard tool %s at %s", tool, resolved),
			}
		}
	}
	return Check{
		Name:        "clipboard",
		Status:      StatusWarn,
		Detail:      "no clipboard tool found in PATH (checked xclip, xsel, wl-paste); stdin piping remains available",
		Remediation: "sudo apt-get install -y xclip (or wl-clipboard on Wayland); or pipe URL via stdin: kgrun save-url < url.txt",
	}
}

// FormatText writes a concise, human-readable preflight summary to w.
func FormatText(w io.Writer, rep Report) error {
	var passed, warned, failed int
	for _, c := range rep.Checks {
		switch c.Status {
		case StatusPass:
			passed++
		case StatusWarn:
			warned++
		case StatusFail:
			failed++
		}
	}
	if _, err := fmt.Fprintf(w, "kgrun check: %s (%d passed, %d warnings, %d failed)\n", rep.Status, passed, warned, failed); err != nil {
		return err
	}
	for _, c := range rep.Checks {
		if _, err := fmt.Fprintf(w, "[%s] %s: %s\n", c.Status, c.Name, c.Detail); err != nil {
			return err
		}
		if c.Remediation != "" && c.Status != StatusPass {
			if _, err := fmt.Fprintf(w, "       fix: %s\n", c.Remediation); err != nil {
				return err
			}
		}
	}
	return nil
}
