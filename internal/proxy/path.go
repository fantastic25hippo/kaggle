package proxy

import (
	"net/http"
	"path"
	"strings"
)

func hasForbiddenPathContent(s string) bool {
	if strings.ContainsAny(s, "%\\?#") {
		return true
	}
	for i := 0; i < len(s); i++ {
		if s[i] < 0x20 || s[i] == 0x7f {
			return true
		}
	}
	for _, seg := range strings.Split(s, "/") {
		if seg == "." || seg == ".." {
			return true
		}
	}
	return false
}

func requestURIPath(rawURI string) (string, bool) {
	if rawURI == "" {
		return "", true
	}
	if strings.HasPrefix(rawURI, "/") {
		p, _, _ := strings.Cut(rawURI, "?")
		return p, true
	}
	idx := strings.Index(rawURI, "://")
	if idx == -1 {
		return "", false
	}
	rest := rawURI[idx+3:]
	slash := strings.IndexByte(rest, '/')
	if slash == -1 {
		return "", false
	}
	p, _, _ := strings.Cut(rest[slash:], "?")
	return p, true
}

func isAllowedProxyPath(r *http.Request) bool {
	if r == nil || r.URL == nil {
		return false
	}
	p := r.URL.Path
	if !strings.HasPrefix(p, "/") || hasForbiddenPathContent(p) {
		return false
	}
	if r.URL.RawPath != "" && (hasForbiddenPathContent(r.URL.RawPath) || r.URL.RawPath != p) {
		return false
	}
	if r.RequestURI != "" {
		rawPath, ok := requestURIPath(r.RequestURI)
		if !ok || hasForbiddenPathContent(rawPath) || rawPath != p {
			return false
		}
	}
	cleaned := path.Clean(p)
	if p == "/health" {
		return true
	}
	return strings.HasPrefix(cleaned, "/v1/") && (p == cleaned || p == cleaned+"/")
}
