package secreturl

import (
	"bufio"
	"cmp"
	"context"
	"errors"
	"io"
	"log/slog"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"regexp"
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
	badArgRe  = regexp.MustCompile(`://|/k/|/proxy|kaggle\.net|kaggle\.com|` + EnvVar + `|--url|-url|--jupyter-url|--token|-token`)
)

type SecretURL struct{ base, jwe, path string }
type scrubbedErr struct {
	msg   string
	cause error
}
type rtFunc func(*http.Request) (*http.Response, error)

func (e scrubbedErr) Error() string                                { return e.msg }
func (e scrubbedErr) Unwrap() error                                { return e.cause }
func (f rtFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }
func (SecretURL) String() string                                   { return Redacted }
func (SecretURL) GoString() string                                 { return Redacted }
func (SecretURL) MarshalJSON() ([]byte, error)                     { return []byte(`"` + Redacted + `"`), nil }
func (SecretURL) MarshalText() ([]byte, error)                     { return []byte(Redacted), nil }
func (SecretURL) LogValue() slog.Value                             { return slog.StringValue(Redacted) }

func Parse(raw string) (*SecretURL, error) {
	cleaned := strings.TrimRight(strings.TrimSpace(raw), "/")
	u, err := url.Parse(cleaned)
	if err != nil || u.Host == "" {
		return nil, errors.New("invalid Kaggle Jupyter URL")
	}
	h, p := u.Hostname(), strings.Split(strings.TrimPrefix(u.Path, "/"), "/")
	if (u.Scheme != "https" && !(u.Scheme == "http" && (h == "127.0.0.1" || h == "::1" || h == "localhost"))) || u.User != nil || u.RawQuery != "" || u.Fragment != "" || len(p) != 4 || p[0] != "k" || p[1] == "" || p[2] == "" || p[1] == ".." || p[2] == ".." || p[3] != "proxy" {
		return nil, errors.New("URL must match /k/<id>/<jwe>/proxy")
	}
	return &SecretURL{cleaned, p[2], u.Path}, nil
}
func RejectArgs(args []string) error {
	for _, a := range args[min(1, len(args)):] {
		if (strings.Count(a, ".") == 4 && len(a) >= 20) || badArgRe.MatchString(a) {
			return errors.New("forbidden arg")
		}
	}
	return nil
}
func Load(args []string, stdin io.Reader) (*SecretURL, error) {
	if err := RejectArgs(args); err != nil {
		return nil, err
	}
	val, _ := os.LookupEnv(EnvVar)
	_ = os.Unsetenv(EnvVar)
	if s := strings.TrimSpace(val); s != "" {
		return Parse(s)
	}
	if stdin != nil {
		for sc := bufio.NewScanner(io.LimitReader(stdin, 16<<10)); sc.Scan(); {
			if s := strings.TrimSpace(sc.Text()); s != "" {
				return Parse(s)
			}
		}
	}
	return nil, errors.New("missing " + EnvVar)
}
func ValidateLoopbackListen(addr string) error {
	if ap, err := netip.ParseAddrPort(addr); err != nil || !ap.Addr().IsLoopback() {
		return errors.New("listen address must be loopback IP:port")
	}
	return nil
}
func IsSessionExpired(r *http.Response) bool {
	return r == nil || r.StatusCode == 404 || (r.StatusCode >= 300 && r.StatusCode < 400) || strings.Contains(strings.ToLower(r.Header.Get("Content-Type")), "text/html")
}
func (u *SecretURL) WriteLine(w io.Writer) error {
	_, err := io.WriteString(w, u.base+"\n")
	return u.ScrubError(err)
}
func (u *SecretURL) WithTarget(sub string, fn func(scheme, host, reqURI string) error) error {
	p, err := url.Parse(u.base)
	if err != nil {
		return u.ScrubError(err)
	}
	rel, q, hasQ := strings.Cut(sub, "?")
	uri := strings.TrimRight(p.Path, "/") + "/" + strings.TrimPrefix(rel, "/")
	if hasQ && q != "" {
		uri += "?" + q
	}
	return u.ScrubError(fn(p.Scheme, p.Host, uri))
}
func (u *SecretURL) NewRequest(ctx context.Context, method, relPath, rawQuery string, body io.Reader) (*http.Request, error) {
	req, err := http.NewRequestWithContext(ctx, method, u.base+"/"+strings.TrimPrefix(relPath, "/")+map[bool]string{true: "?" + rawQuery}[rawQuery != ""], body)
	if err == nil {
		req.Header.Set("User-Agent", UserAgent)
	}
	return req, u.ScrubError(err)
}
func (u *SecretURL) Scrub(s string) string {
	return jwePathRe.ReplaceAllString(strings.NewReplacer(u.base, Redacted, u.jwe, Redacted, u.path, Redacted).Replace(s), Redacted)
}
func (u *SecretURL) ScrubError(err error) error {
	if err == nil {
		return nil
	}
	return scrubbedErr{u.Scrub(err.Error()), cmp.Or(map[bool]error{true: context.Canceled}[errors.Is(err, context.Canceled)], map[bool]error{true: context.DeadlineExceeded}[errors.Is(err, context.DeadlineExceeded)])}
}
func (u *SecretURL) HTTPClient(base http.RoundTripper, timeout time.Duration) *http.Client {
	base = cmp.Or(base, http.DefaultTransport)
	return &http.Client{Timeout: timeout, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }, Transport: rtFunc(func(req *http.Request) (*http.Response, error) {
		cl := req.Clone(req.Context())
		cl.Header.Set("User-Agent", UserAgent)
		resp, err := base.RoundTrip(cl)
		if err == nil && resp != nil && resp.Header.Get("Location") != "" {
			resp.Header.Set("Location", u.Scrub(resp.Header.Get("Location")))
		}
		return resp, u.ScrubError(err)
	})}
}
