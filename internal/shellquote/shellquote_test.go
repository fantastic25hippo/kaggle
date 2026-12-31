package shellquote

import "testing"

func TestQuote(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name string
		in   string
		want string
	}{
		{name: "empty", in: "", want: "''"},
		{name: "plain_path", in: "/tmp/kgrun/state/boot.json", want: "'/tmp/kgrun/state/boot.json'"},
		{name: "spaces", in: "hello world", want: "'hello world'"},
		{name: "single_quote_only", in: "'", want: `''\'''`},
		{name: "embedded_single_quote", in: "it's ok", want: `'it'\''s ok'`},
		{name: "consecutive_single_quotes", in: "a''b", want: `'a'\'''\''b'`},
		{name: "leading_and_trailing_quotes", in: "'quoted'", want: `''\''quoted'\'''`},
		{name: "shell_metacharacters", in: "$(rm -rf /) `id` $HOME \"x\" ; | & > < \\ \n\t", want: "'$(rm -rf /) `id` $HOME \"x\" ; | & > < \\ \n\t'"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := Quote(tc.in); got != tc.want {
				t.Fatalf("Quote(%q) = %q, want %q", tc.in, got, tc.want)
			}
		})
	}
}
