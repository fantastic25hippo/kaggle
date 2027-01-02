package config

import (
	"fmt"
	"net/url"
	"strings"
)

func hasControlChar(s string) bool {
	for _, r := range s {
		if r < 0x20 || r == 0x7f {
			return true
		}
	}
	return false
}

func hasUnsafeArgChar(s string) bool {
	return strings.ContainsAny(s, "\n\r\x00")
}

func validateHTTPSURL(field, raw string) error {
	if raw == "" {
		return nil
	}
	if hasControlChar(raw) {
		return fmt.Errorf("%s contains control characters", field)
	}
	u, err := url.Parse(raw)
	if err != nil {
		return fmt.Errorf("invalid %s: %w", field, err)
	}
	if u.Scheme != "https" || u.Host == "" || u.Hostname() == "" {
		return fmt.Errorf("%s must use https scheme with non-empty host, got %q", field, raw)
	}
	return nil
}

func validateKaggleInputPath(field, p string) error {
	if p == "" {
		return nil
	}
	if strings.HasPrefix(p, "/") {
		return fmt.Errorf("%s must be a relative path under /kaggle/input/, got %q", field, p)
	}
	if strings.ContainsRune(p, '\\') {
		return fmt.Errorf("%s must not contain backslashes, got %q", field, p)
	}
	if hasControlChar(p) {
		return fmt.Errorf("%s must not contain control characters", field)
	}
	for _, seg := range strings.Split(p, "/") {
		if seg == ".." {
			return fmt.Errorf("%s must not contain '..' path segments, got %q", field, p)
		}
	}
	return nil
}
