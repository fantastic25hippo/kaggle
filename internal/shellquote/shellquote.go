package shellquote

import "strings"

// Quote returns s escaped as a POSIX single-quoted shell word.
func Quote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}
