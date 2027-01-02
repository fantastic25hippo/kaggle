package secreturl_test

import (
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

var benchScrubBytesSink []byte

func TestSecretURLScrubBytes(t *testing.T) {
	const (
		rawURL  = "https://example.kaggle.net/k/12345/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy"
		jwe     = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"
		urlPath = "/k/12345/" + jwe + "/proxy"
	)
	u, err := secreturl.Parse(rawURL)
	if err != nil {
		t.Fatalf("Parse failed: %v", err)
	}

	cases := []struct {
		name string
		in   string
		want string
	}{
		{"empty", "", ""},
		{"clean", `{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"content":"hello world"}}]}`, `{"id":"chatcmpl-1","object":"chat.completion","choices":[{"message":{"content":"hello world"}}]}`},
		{"full base URL", "GET " + rawURL + "/api/kernels failed", "GET " + secreturl.Redacted + "/api/kernels failed"},
		{"bare JWE token", "token=" + jwe + " expired", "token=" + secreturl.Redacted + " expired"},
		{"URL path", "path=" + urlPath + "/v1/models", "path=" + secreturl.Redacted + "/v1/models"},
		{"foreign jwe path", "redirect to https://other.kaggle.net/k/99999/other-secret-token/proxy/api", "redirect to https://other.kaggle.net" + secreturl.Redacted + "/proxy/api"},
		{"base URL and foreign jwe path combined", rawURL + " and /k/88888/foreign.jwe.tok/proxy", secreturl.Redacted + " and " + secreturl.Redacted + "/proxy"},
		{"slash k without second segment untouched", "prefix /k/onlyone/ suffix", "prefix /k/onlyone/ suffix"},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			inBytes := []byte(tc.in)
			got := u.ScrubBytes(inBytes)
			if string(got) != tc.want {
				t.Fatalf("ScrubBytes(%q) = %q, want %q", tc.in, string(got), tc.want)
			}
			if gotStr := u.Scrub(tc.in); string(got) != gotStr {
				t.Fatalf("ScrubBytes(%q) = %q != Scrub = %q", tc.in, string(got), gotStr)
			}
		})
	}

	t.Run("percent_encoded", func(t *testing.T) {
		const (
			encURL      = "https://example.kaggle.net/k/12345/seg%2Eone%2Etwo/proxy"
			decodedJWE  = "seg.one.two"
			decodedPath = "/k/12345/seg.one.two/proxy"
		)
		eu, err := secreturl.Parse(encURL)
		if err != nil {
			t.Fatalf("Parse failed: %v", err)
		}
		for _, in := range []string{
			"err: " + encURL + "/api",
			"jwe=" + decodedJWE,
			"path=" + decodedPath,
			"path=/k/12345/seg%2Eone%2Etwo/proxy",
			"status ok 200",
		} {
			got := string(eu.ScrubBytes([]byte(in)))
			want := eu.Scrub(in)
			if got != want {
				t.Fatalf("ScrubBytes(%q) = %q, want %q", in, got, want)
			}
		}
	})

	t.Run("zero_value_and_nil", func(t *testing.T) {
		var zero secreturl.SecretURL
		const foreign = "leak https://other.kaggle.net/k/77777/foreign-secret/proxy/v1"
		const wantForeign = "leak https://other.kaggle.net" + secreturl.Redacted + "/proxy/v1"
		if got := string(zero.ScrubBytes([]byte(foreign))); got != wantForeign {
			t.Fatalf("zero.ScrubBytes = %q, want %q", got, wantForeign)
		}
		var nilU *secreturl.SecretURL
		if got := string(nilU.ScrubBytes([]byte(foreign))); got != wantForeign {
			t.Fatalf("nil.ScrubBytes = %q, want %q", got, wantForeign)
		}
	})

	t.Run("clean_zero_allocs", func(t *testing.T) {
		clean := []byte(`data: {"id":"chatcmpl-1","choices":[{"index":0,"delta":{"content":"hello world"}}]}` + "\n\n")
		allocs := testing.AllocsPerRun(50, func() {
			out := u.ScrubBytes(clean)
			if len(out) != len(clean) || &out[0] != &clean[0] {
				t.Fatal("expected clean input returned untouched without copying")
			}
		})
		if allocs != 0 {
			t.Fatalf("expected 0 allocs/op on clean input, got %.0f", allocs)
		}
	})
}

func BenchmarkSecretURLScrubBytes(b *testing.B) {
	u, err := secreturl.Parse("https://example.kaggle.net/k/12345/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03/proxy")
	if err != nil {
		b.Fatalf("Parse failed: %v", err)
	}

	path64 := []byte("/v1/chat/completions?model=test-model&stream=false&req=012345678")
	jsonUnit := `{"id":"chatcmpl-0123456789","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"token "}}]},`
	json512K := []byte("[" + strings.Repeat(jsonUnit, (512<<10)/len(jsonUnit)) + "{}]")
	logLine := "2026-01-01T00:00:00Z INFO worker=0 step=1024 loss=0.1234 tok_s=42.5 mem_mb=8192 status=ok\n"
	logs4M := []byte(strings.Repeat(logLine, (4<<20)/len(logLine)))

	for _, bm := range []struct {
		name    string
		payload []byte
	}{
		{"64B_path", path64},
		{"512KiB_clean_JSON", json512K},
		{"4MiB_clean_logs", logs4M},
	} {
		b.Run(bm.name, func(b *testing.B) {
			b.SetBytes(int64(len(bm.payload)))
			b.ReportAllocs()
			b.ResetTimer()
			var out []byte
			for range b.N {
				out = u.ScrubBytes(bm.payload)
			}
			benchScrubBytesSink = out
		})
	}
}
