package shellquote

import (
	"os/exec"
	"testing"
)

func TestQuote(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"empty", "", "''"},
		{"plain", "hello", "'hello'"},
		{"spaces", "hello world", "'hello world'"},
		{"single_quote", "'", `''\'''`},
		{"embedded_single_quote", "it's", `'it'\''s'`},
		{"multiple_single_quotes", "a''b", `'a'\'''\''b'`},
		{"metacharacters", `$HOME; rm -rf / && $(id) ` + "`uname`" + ` "dbl" \back` + "\nline", `'$HOME; rm -rf / && $(id) ` + "`uname`" + ` "dbl" \back` + "\nline'"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Quote(tc.in); got != tc.want {
				t.Fatalf("Quote(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}

func TestQuotePOSIXShellRoundTrip(t *testing.T) {
	sh, err := exec.LookPath("sh")
	if err != nil {
		t.Skip("sh not available")
	}
	inputs := []string{
		"",
		"plain/path",
		"path with spaces/and\ttabs",
		"it's a 'quoted' string",
		`$HOME $(echo nope) ` + "`echo nope`" + ` ; | & > < * ? [a] "double" \slash`,
		"line1\nline2",
	}
	for _, in := range inputs {
		out, err := exec.Command(sh, "-c", "printf '%s' "+Quote(in)).Output()
		if err != nil {
			t.Fatalf("sh failed for %q: %v", in, err)
		}
		if string(out) != in {
			t.Fatalf("round-trip %q -> %q", in, string(out))
		}
	}
}
