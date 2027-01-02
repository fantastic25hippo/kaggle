package proxy

import (
	"bytes"
	"fmt"
	"net/http"
	"strings"
	"testing"
)

func TestRewriteRequestNestedMessagesConstantAllocs(t *testing.T) {
	h := &Handler{
		servedModelID: "served-default",
		aliasMap:      map[string]string{"alias-a": "mapped-a"},
	}

	// Build a streaming chat payload with 2,000 nested message objects (~504 KB).
	var buf bytes.Buffer
	buf.WriteString(`{"model":"alias-a","stream":true,"stream_options":{"include_usage":true},"messages":[`)
	msgBody := strings.Repeat("abcdefghij", 20)
	for i := range 2000 {
		if i > 0 {
			buf.WriteByte(',')
		}
		fmt.Fprintf(&buf, `{"role":"user","content":"Turn %04d: %s","meta":{"idx":%d,"tags":["a","b"]}}`, i, msgBody, i)
	}
	buf.WriteString(`]}`)
	payload := buf.Bytes()

	// Verify correctness first.
	out, stream := h.rewriteRequest(http.MethodPost, "/v1/chat/completions", payload)
	if !stream {
		t.Fatal("expected stream=true")
	}
	if !bytes.Contains(out, []byte(`"cache_prompt":true`)) ||
		!bytes.Contains(out, []byte(`"model":"mapped-a"`)) ||
		!bytes.Contains(out, []byte(`"stream":false`)) ||
		bytes.Contains(out, []byte(`"stream_options"`)) {
		t.Fatalf("unexpected rewritten payload header: %s", out[:min(len(out), 256)])
	}

	// With map[string]json.RawMessage, allocations are O(top-level keys) and independent
	// of the 2,000 nested message objects. Decoding into map[string]any would allocate
	// tens of thousands of objects per call.
	allocs := testing.AllocsPerRun(5, func() {
		got, isStream := h.rewriteRequest(http.MethodPost, "/v1/chat/completions", payload)
		if !isStream || len(got) == 0 {
			t.Fatal("unexpected rewriteRequest result")
		}
	})
	if allocs > 200 {
		t.Fatalf("expected O(1) allocations for 2000 nested messages (<=200), got %.0f (possible regression to full-body map[string]any decode)", allocs)
	}
	t.Logf("rewriteRequest(%d bytes, 2000 nested messages): %.0f allocs/op", len(payload), allocs)
}

func TestRewriteRequestSkipsMarshalWhenUnchanged(t *testing.T) {
	h := &Handler{
		servedModelID: "served-default",
		aliasMap:      map[string]string{"alias-a": "mapped-a"},
	}

	unchanged := []byte(`{"model":"served-default","cache_prompt":true,"stream":false,"messages":[{"role":"user","content":"hi"}]}`)
	out, stream := h.rewriteRequest(http.MethodPost, "/v1/chat/completions", unchanged)
	if stream {
		t.Fatal("expected stream=false")
	}
	if &out[0] != &unchanged[0] {
		t.Fatal("expected original body slice returned without marshaling when unchanged")
	}

	// Non-completion route must return original slice without any JSON parsing.
	health := []byte(`{"not":"parsed"}`)
	outHealth, streamHealth := h.rewriteRequest(http.MethodGet, "/health", health)
	if streamHealth || &outHealth[0] != &health[0] {
		t.Fatal("expected /health body returned verbatim without parsing")
	}
}

func TestRewriteRequestCompletionsConstantAllocs(t *testing.T) {
	h := &Handler{
		servedModelID: "served-default",
		aliasMap:      map[string]string{"alias-a": "mapped-a"},
	}

	var buf bytes.Buffer
	buf.WriteString(`{"model":"alias-a","stream":true,"stream_options":{"include_usage":true},"prompt":"`)
	buf.WriteString(strings.Repeat(`func step() {}\n`, 10000))
	buf.WriteString(`","suffix":"`)
	buf.WriteString(strings.Repeat(`// end\n`, 5000))
	buf.WriteString(`"}`)
	payload := buf.Bytes()

	out, stream := h.rewriteRequest(http.MethodPost, "/v1/completions", payload)
	if !stream {
		t.Fatal("expected stream=true for /v1/completions")
	}
	if !bytes.Contains(out, []byte(`"cache_prompt":true`)) ||
		!bytes.Contains(out, []byte(`"model":"mapped-a"`)) ||
		!bytes.Contains(out, []byte(`"stream":false`)) ||
		bytes.Contains(out, []byte(`"stream_options"`)) ||
		!bytes.Contains(out, []byte(`"suffix":"`)) {
		t.Fatalf("unexpected rewritten /v1/completions payload: %s", out[:min(len(out), 256)])
	}

	allocs := testing.AllocsPerRun(5, func() {
		got, isStream := h.rewriteRequest(http.MethodPost, "/v1/completions", payload)
		if !isStream || len(got) == 0 {
			t.Fatal("unexpected rewriteRequest result")
		}
	})
	if allocs > 200 {
		t.Fatalf("expected O(1) allocations for /v1/completions (<=200), got %.0f", allocs)
	}
	t.Logf("rewriteRequest /v1/completions (%d bytes): %.0f allocs/op", len(payload), allocs)
}
