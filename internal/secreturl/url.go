package secreturl

import (
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/url"
	"os"
	"regexp"
	"strconv"
	"strings"
	"time"
)

const (
	EnvVar             = "KAGGLE_JUPYTER_URL"
	UserAgent          = "Mozilla/5.0"
	Redacted           = "[REDACTED]"
	SessionExpiredJSON = `{"error":{"code":"kaggle_session_expired","message":"Kaggle Jupyter Server session expired or unreachable"}}`
)

var (
	jwePathRe = regexp.MustCompile(`/k/[^/\s"'?#]+/[^/\s"'?#]+`)
	badArgSub = []string{"://", "/k/", "/proxy", "kaggle.net", "kaggle.com", EnvVar, "--url", "-url", "--jupyter-url", "--token", "-token"}
)

type SecretURL struct{ base, jwe, path string }
type scrubbedErr struct {
	msg   string
	cause error
}

func (e scrubbedErr) Error() string { return e.msg }
func (e scrubbedErr) Unwrap() error { return e.cause }

type rtFunc func(*http.Request) (*http.Response, error)

func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

func (SecretURL) String() string               { return Redacted }
func (SecretURL) GoString() string             { return Redacted }
func (SecretURL) MarshalJSON() ([]byte, error) { return []byte(`"` + Redacted + `"`), nil }
func (SecretURL) MarshalText() ([]byte, error) { return []byte(Redacted), nil }
func (SecretURL) LogValue() slog.Value         { return slog.StringValue(Redacted) }

func Parse(raw string) (*SecretURL, error) {
	cleaned := strings.TrimRight(strings.TrimSpace(raw), "/")
	u, err := url.Parse(cleaned)
	if err != nil || u.Host == "" {
		return nil, errors.New("invalid Kaggle Jupyter URL")
	}
	h, p := u.Hostname(), strings.Split(strings.TrimPrefix(u.Path, "/"), "/")
	if u.Scheme != "https" && !(u.Scheme == "http" && (h == "127.0.0.1" || h == "::1" || h == "localhost")) {
		return nil, errors.New("unsupported URL scheme")
	}
	if u.User != nil || u.RawQuery != "" || u.Fragment != "" || len(p) != 4 || p[0] != "k" || p[1] == "" || p[2] == "" || p[1] == ".." || p[2] == ".." || p[3] != "proxy" {
		return nil, errors.New("URL must match /k/<id>/<jwe>/proxy without userinfo, query, or fragment")
	}
	return &SecretURL{base: cleaned, jwe: p[2], path: u.Path}, nil
}

func RejectArgs(args []string) error {
	for _, a := range args[min(1, len(args)):] {
		if strings.Count(a, ".") == 4 && len(a) >= 20 {
			return errors.New("forbidden JWE-like value in argv")
		}
		for _, sub := range badArgSub {
			if strings.Contains(a, sub) {
				return errors.New("forbidden secret URL or token flag in argv")
			}
		}
	}
	return nil
}

func Load(args []string, stdin io.Reader) (*SecretURL, error) {
	if err := RejectArgs(args); err != nil {
		return nil, err
	}
	val, ok := os.LookupEnv(EnvVar)
	_ = os.Unsetenv(EnvVar)
	if ok && strings.TrimSpace(val) != "" {
		return Parse(val)
	}
	if stdin != nil {
		if b, err := io.ReadAll(io.LimitReader(stdin, 16<<10)); err != nil {
			return nil, errors.New("failed to read secret URL from stdin")
		} else if s := strings.TrimSpace(string(b)); s != "" {
			return Parse(s)
		}
	}
	return nil, errors.New("missing Kaggle Jupyter URL (set " + EnvVar + " or pipe on stdin)")
}

func ValidateLoopbackListen(addr string) error {
	host, portStr, err := net.SplitHostPort(addr)
	ip := net.ParseIP(host)
	port, perr := strconv.Atoi(portStr)
	if err != nil || ip == nil || !ip.IsLoopback() || perr != nil || port < 0 || port > 65535 {
		return errors.New("listen address must be loopback IP:port (0..65535)")
	}
	return nil
}

func IsSessionExpired(resp *http.Response) bool {
	return resp == nil || resp.StatusCode == http.StatusNotFound || (resp.StatusCode >= 300 && resp.StatusCode < 400) || strings.Contains(strings.ToLower(resp.Header.Get("Content-Type")), "text/html")
}

func (u *SecretURL) NewRequest(ctx context.Context, method, relPath, rawQuery string, body io.Reader) (*http.Request, error) {
	target := u.base + "/" + strings.TrimPrefix(relPath, "/")
	if rawQuery != "" {
		target += "?" + rawQuery
	}
	req, err := http.NewRequestWithContext(ctx, method, target, body)
	if err != nil {
		return nil, u.ScrubError(err)
	}
	req.Header.Set("User-Agent", UserAgent)
	return req, nil
}

func (u *SecretURL) Scrub(s string) string {
	for _, secret := range []string{u.base, u.jwe, u.path} {
		if secret != "" {
			s = strings.ReplaceAll(s, secret, Redacted)
		}
	}
	return jwePathRe.ReplaceAllString(s, Redacted)
}

func (u *SecretURL) ScrubError(err error) error {
	if err == nil {
		return nil
	}
	var cause error
	if errors.Is(err, context.Canceled) {
		cause = context.Canceled
	} else if errors.Is(err, context.DeadlineExceeded) {
		cause = context.DeadlineExceeded
	}
	return scrubbedErr{msg: u.Scrub(err.Error()), cause: cause}
}

func (u *SecretURL) HTTPClient(base http.RoundTripper, timeout time.Duration) *http.Client {
	if base == nil {
		base = http.DefaultTransport
	}
	rt := rtFunc(func(req *http.Request) (*http.Response, error) {
		cloned := req.Clone(req.Context())
		cloned.Header.Set("User-Agent", UserAgent)
		resp, err := base.RoundTrip(cloned)
		if err != nil {
			return nil, u.ScrubError(err)
		}
		if resp != nil && resp.Header.Get("Location") != "" {
			resp.Header.Set("Location", u.Scrub(resp.Header.Get("Location")))
		}
		return resp, nil
	})
	return &http.Client{Transport: rt, Timeout: timeout, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}
}
