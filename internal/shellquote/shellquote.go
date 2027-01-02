package shellquote

import "strings"

// Quote wraps s in POSIX single quotes, escaping embedded single quotes.
func Quote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}
