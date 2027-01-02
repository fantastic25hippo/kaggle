package secreturl

import (
	"bufio"
	"bytes"
	"cmp"
	"context"
	"errors"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/netip"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// ErrMissingEnvVar is returned by Load when neither the environment nor
// stdin supplies a Kaggle Jupyter URL.
var ErrMissingEnvVar = errors.New("missing " + EnvVar)

const (
	EnvVar             = "KAGGLE_JUPYTER_URL"
	UserAgent          = "Mozilla/5.0"
	Redacted           = "[REDACTED]"
	SessionExpiredJSON = `{"error":{"code":"kaggle_session_expired","message":"Kaggle Jupyter Server session expired or unreachable. Refresh the Kaggle URL with 'kgrun save-url' or 'kgrun up --from-clipboard'."}}`
)

var (
	jwePathRe     = regexp.MustCompile(`/k/[^/\s"'?#]+/[^/\s"'?#]+`)
	badArgRe      = regexp.MustCompile(`://|/k/|/proxy|kaggle\.net|kaggle\.com|` + EnvVar + `|(?:^|[^a-zA-Z0-9])--?url|--jupyter-url|--token|-token`)
	badExecArgRe  = regexp.MustCompile(`/k/|/proxy|kaggle\.net|kaggle\.com|` + EnvVar + `|(?:^|[^a-zA-Z0-9])--?url|--jupyter-url|--token|-token`)
	redactedBytes = []byte(Redacted)
	slashKBytes   = []byte("/k/")
)

type SecretURL struct {
	base, jwe, path    string
	baseB, jweB, pathB []byte
	replacer           *strings.Replacer
	baseHasJWE         bool
	parsed             url.URL
}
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
	p := strings.Split(strings.TrimPrefix(u.Path, "/"), "/")
	if (u.Scheme != "https" && !(u.Scheme == "http" && IsLoopbackHost(u.Hostname()))) || u.User != nil || u.RawQuery != "" || u.Fragment != "" || len(p) != 4 || p[0] != "k" || p[1] == "" || p[2] == "" || p[1] == ".." || p[2] == ".." || p[3] != "proxy" {
		return nil, errors.New("URL must match /k/<id>/<jwe>/proxy")
	}
	return &SecretURL{
		base:       cleaned,
		jwe:        p[2],
		path:       u.Path,
		baseB:      []byte(cleaned),
		jweB:       []byte(p[2]),
		pathB:      []byte(u.Path),
		replacer:   strings.NewReplacer(cleaned, Redacted, p[2], Redacted, u.Path, Redacted),
		baseHasJWE: strings.Contains(cleaned, p[2]),
		parsed:     *u,
	}, nil
}
func RejectArgs(args []string) error {
	for _, a := range args[min(1, len(args)):] {
		if (strings.Count(a, ".") == 4 && len(a) >= 20) || badArgRe.MatchString(a) {
			return errors.New("forbidden arg")
		}
	}
	return nil
}

// RejectExecArgs validates arguments for `kgrun exec`, allowing loopback/localhost
// URLs after `--` while still rejecting Kaggle/JWE/token/session URLs and
// non-loopback URLs or URLs containing userinfo.
func RejectExecArgs(args []string) error {
	afterDashDash := false
	for _, a := range args[min(1, len(args)):] {
		if !afterDashDash && a == "--" {
			afterDashDash = true
			continue
		}
		if strings.Count(a, ".") == 4 && len(a) >= 20 {
			return errors.New("forbidden arg")
		}
		if !afterDashDash {
			if badArgRe.MatchString(a) {
				return errors.New("forbidden arg")
			}
			continue
		}
		if badExecArgRe.MatchString(a) {
			return errors.New("forbidden arg")
		}
		if strings.Contains(a, "://") {
			if !isLoopbackURLArg(a) {
				return errors.New("forbidden arg")
			}
		}
	}
	return nil
}

func isLoopbackURLArg(s string) bool {
	u, err := url.Parse(strings.TrimSpace(s))
	if err != nil || u.Host == "" || u.User != nil {
		return false
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return false
	}
	return IsLoopbackHost(u.Hostname())
}

// IsLoopbackHost reports whether host (bare host or host:port, optionally
// bracketed IPv6) is exactly 127.0.0.1, ::1, or localhost (case-insensitive).
// It is the shared loopback predicate for Host-header, URL, and listen checks.
func IsLoopbackHost(host string) bool {
	if host == "" {
		return false
	}
	if h, _, err := net.SplitHostPort(host); err == nil {
		host = h
	} else if strings.HasPrefix(host, "[") && strings.HasSuffix(host, "]") {
		host = host[1 : len(host)-1]
	}
	switch strings.ToLower(host) {
	case "127.0.0.1", "localhost", "::1":
		return true
	default:
		return false
	}
}

// ResolveOptions configures secreturl.Resolve.
type ResolveOptions struct {
	Args      []string
	FilePath  string
	Clipboard func() (*SecretURL, error)
	ReadStdin bool
	Stdin     io.Reader
	SkipFile  bool
}

// Resolve loads a Kaggle Jupyter URL in strict order:
//  1. Validate Args with RejectArgs (when non-empty).
//  2. KAGGLE_JUPYTER_URL env var (always unset immediately).
//  3. Optional Clipboard callback (returning (nil, nil) falls through).
//  4. Saved runtime URL file safety check (0600 regular non-symlink; unsafe
//     files fail closed, a missing file falls through).
//  5. Optional Stdin (only when ReadStdin is true, Stdin is non-nil, and Stdin
//     is not a TTY/character device; a TTY or unclosed pipe never blocks).
//  6. Saved runtime URL file via LoadFile (when the step-4 check passed).
//
// Returns ErrMissingEnvVar when no source yields a URL.
func Resolve(opts ResolveOptions) (*SecretURL, error) {
	if len(opts.Args) > 0 {
		if err := RejectArgs(opts.Args); err != nil {
			return nil, err
		}
	}
	val, _ := os.Getenv(EnvVar), os.Unsetenv(EnvVar)
	if s := strings.TrimSpace(val); s != "" {
		return Parse(s)
	}
	if opts.Clipboard != nil {
		u, err := opts.Clipboard()
		if err != nil {
			return nil, err
		}
		if u != nil {
			return u, nil
		}
	}
	path := opts.FilePath
	if path == "" && !opts.SkipFile {
		path = RuntimeURLPath()
	}
	fileExists := false
	if path != "" {
		if err := checkFile(path, true); err != nil {
			if !os.IsNotExist(err) {
				return nil, err
			}
		} else {
			fileExists = true
		}
	}
	if opts.ReadStdin && opts.Stdin != nil && !isTTYReader(opts.Stdin) {
		for sc := bufio.NewScanner(io.LimitReader(opts.Stdin, 16<<10)); sc.Scan(); {
			if s := strings.TrimSpace(sc.Text()); s != "" {
				return Parse(s)
			}
		}
	}
	if fileExists {
		return LoadFile(path)
	}
	return nil, ErrMissingEnvVar
}

// isTTYReader reports whether r is a terminal/character-device file (e.g.
// an interactive TTY or PTY). Reading such a reader can block indefinitely,
// so Resolve skips it. Non-file readers and stat errors are treated as
// readable: a closed pipe fails its read immediately instead of hanging.
func isTTYReader(r io.Reader) bool {
	f, ok := r.(*os.File)
	if !ok {
		return false
	}
	fi, err := f.Stat()
	return err == nil && fi.Mode()&os.ModeCharDevice != 0
}

func RuntimeURLPath() string {
	return cmp.Or(os.Getenv("KGRUN_URL_FILE"), map[bool]string{true: filepath.Join(os.Getenv("XDG_RUNTIME_DIR"), "kgrun.url")}[os.Getenv("XDG_RUNTIME_DIR") != ""])
}
func checkFile(path string, perm bool) error {
	fi, err := os.Lstat(path)
	if err == nil && (fi.Mode()&os.ModeSymlink != 0 || !fi.Mode().IsRegular() || (perm && fi.Mode().Perm()&0077 != 0)) {
		return errors.New("unsafe runtime URL file")
	}
	return err
}
func LoadFile(path string) (*SecretURL, error) {
	if err := checkFile(path, true); err != nil {
		return nil, err
	}
	b, err := os.ReadFile(path)
	return map[bool]func() (*SecretURL, error){true: func() (*SecretURL, error) { return Parse(string(b)) }, false: func() (*SecretURL, error) { return nil, err }}[err == nil]()
}
func SaveFile(path string, u *SecretURL) error {
	if u == nil || func() bool { _, e := Parse(u.base); return e != nil }() {
		return errors.New("invalid Kaggle Jupyter URL")
	}
	if err := checkFile(path, false); err != nil && !os.IsNotExist(err) {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), ".kgrun.url.*")
	if err != nil {
		return err
	}
	for _, fn := range []func() error{func() error { return f.Chmod(0600) }, func() error { return u.WriteLine(f) }, f.Close, func() error { return os.Rename(f.Name(), path) }} {
		if err = fn(); err != nil {
			_ = f.Close()
			_ = os.Remove(f.Name())
			break
		}
	}
	return u.ScrubError(err)
}
func ValidateLoopbackListen(addr string) error {
	// ParseAddrPort requires an IP literal (so "localhost:port" is rejected);
	// Addr().String() canonicalizes it, then the shared exact-set predicate applies.
	if ap, err := netip.ParseAddrPort(addr); err != nil || !IsLoopbackHost(ap.Addr().String()) {
		return errors.New("listen address must be loopback IP:port")
	}
	return nil
}
func IsSessionExpired(r *http.Response) bool {
	if r == nil {
		return true
	}
	if r.StatusCode == http.StatusUnauthorized ||
		r.StatusCode == http.StatusForbidden ||
		r.StatusCode == http.StatusNotFound ||
		(r.StatusCode >= 300 && r.StatusCode < 400) {
		return true
	}
	return strings.Contains(strings.ToLower(r.Header.Get("Content-Type")), "text/html")
}
func (u *SecretURL) WriteLine(w io.Writer) error {
	_, err := io.WriteString(w, u.base+"\n")
	return u.ScrubError(err)
}
func (u *SecretURL) WithTarget(sub string, fn func(scheme, host, reqURI string) error) error {
	p, _ := url.Parse(u.base)
	rel, q, _ := strings.Cut(sub, "?")
	return u.ScrubError(fn(p.Scheme, p.Host, strings.TrimRight(p.Path, "/")+"/"+strings.TrimPrefix(rel, "/")+map[bool]string{true: "?" + q}[q != ""]))
}

// HasControlChars reports whether s contains a byte below 0x20 or DEL (0x7f).
func HasControlChars(s string) bool {
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return true
		}
	}
	return false
}

// HasForbiddenSegment reports whether any "/"-separated segment of s equals
// one of the forbidden segments (e.g. "." or "..").
func HasForbiddenSegment(s string, forbidden ...string) bool {
	for _, seg := range strings.Split(s, "/") {
		for _, f := range forbidden {
			if seg == f {
				return true
			}
		}
	}
	return false
}

func validateRelPath(relPath string) error {
	if strings.ContainsAny(relPath, "?#\\") || HasControlChars(relPath) || HasForbiddenSegment(relPath, "..") {
		return errors.New("invalid request path")
	}
	return nil
}
func validateRawQuery(rawQuery string) error {
	if strings.ContainsRune(rawQuery, '#') || HasControlChars(rawQuery) {
		return errors.New("invalid request query")
	}
	return nil
}
func (u *SecretURL) NewRequest(ctx context.Context, method, relPath, rawQuery string, body io.Reader) (*http.Request, error) {
	if u == nil {
		return nil, errors.New("nil SecretURL")
	}
	if err := validateRelPath(relPath); err != nil {
		return nil, u.ScrubError(err)
	}
	if err := validateRawQuery(rawQuery); err != nil {
		return nil, u.ScrubError(err)
	}
	baseURL := u.parsed
	if baseURL.Scheme == "" {
		parsed, err := url.Parse(u.base)
		if err != nil {
			return nil, u.ScrubError(err)
		}
		baseURL = *parsed
	}
	targetURL := baseURL
	targetURL.Path = strings.TrimRight(baseURL.Path, "/") + "/" + strings.TrimPrefix(relPath, "/")
	targetURL.RawPath = ""
	targetURL.RawQuery = rawQuery
	targetURL.Fragment = ""
	req, err := http.NewRequestWithContext(ctx, method, targetURL.String(), body)
	if err == nil {
		req.Header.Set("User-Agent", UserAgent)
	}
	return req, u.ScrubError(err)
}

// ScrubJWEPath redacts Kaggle /k/<id>/<jwe> path segments in s. It is the
// single shared JWE-path scrubber reused by secreturl.Scrub, the CLI log
// scrubber, runlog persistence, and collect boot artifacts.
func ScrubJWEPath(s string) string {
	if !strings.Contains(s, "/k/") {
		return s
	}
	return jwePathRe.ReplaceAllString(s, Redacted)
}

// ScrubJWEPathBytes redacts Kaggle /k/<id>/<jwe> path segments in b without
// converting b to a string. When no /k/ prefix is present, b is returned
// untouched with zero allocations.
func ScrubJWEPathBytes(b []byte) []byte {
	if !bytes.Contains(b, slashKBytes) {
		return b
	}
	return jwePathRe.ReplaceAll(b, redactedBytes)
}

func (u *SecretURL) Scrub(s string) string {
	if s == "" {
		return ""
	}
	if u.replacer != nil && (strings.Contains(s, u.jwe) || (!u.baseHasJWE && strings.Contains(s, u.base))) {
		s = u.replacer.Replace(s)
	}
	return ScrubJWEPath(s)
}

// ScrubBytes redacts the secret URL, path, bare JWE token, and any foreign
// /k/<id>/<jwe> paths directly on a byte slice without allocating a string copy.
// On clean inputs (no secret patterns present), it returns b untouched with
// zero allocations.
func (u *SecretURL) ScrubBytes(b []byte) []byte {
	if len(b) == 0 {
		return b
	}
	if u != nil && len(u.jweB) > 0 && (bytes.Contains(b, u.jweB) || (!u.baseHasJWE && len(u.baseB) > 0 && bytes.Contains(b, u.baseB))) {
		if len(u.baseB) > 0 && bytes.Contains(b, u.baseB) {
			b = bytes.ReplaceAll(b, u.baseB, redactedBytes)
		}
		if len(u.pathB) > 0 && bytes.Contains(b, u.pathB) {
			b = bytes.ReplaceAll(b, u.pathB, redactedBytes)
		}
		if bytes.Contains(b, u.jweB) {
			b = bytes.ReplaceAll(b, u.jweB, redactedBytes)
		}
	}
	return ScrubJWEPathBytes(b)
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
			resp.Header.Set("Location", strings.ReplaceAll(u.Scrub(resp.Header.Get("Location")), Redacted, "/redacted"))
		}
		return resp, u.ScrubError(err)
	})}
}
