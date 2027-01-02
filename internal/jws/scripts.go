package jws

import (
	"crypto/rand"
	"encoding/hex"
	"strings"
)

// ScriptNonce returns an 8-byte crypto/rand hex nonce used to delimit
// sections of a batched remote JWS script's output. Shared by the atomic
// stop/status, collect-GPU, and boot/log fetch scripts so their section
// markers can never collide with payload text.
func ScriptNonce() string {
	var b [8]byte
	_, _ = rand.Read(b[:])
	return hex.EncodeToString(b[:])
}

// ExtractDelimitedBlock returns the text between beginMarker and
// endMarker in raw, skipping the remainder of the begin-marker line.
// It returns "" when beginMarker is absent and the rest of raw (after
// the begin line) when endMarker is absent.
func ExtractDelimitedBlock(raw, beginMarker, endMarker string) string {
	_, rest, ok := strings.Cut(raw, beginMarker)
	if !ok {
		return ""
	}
	if _, afterNL, ok := strings.Cut(rest, "\n"); ok {
		rest = afterNL
	}
	block, _, _ := strings.Cut(rest, endMarker)
	return block
}

// SplitNonceSections splits raw output into sections introduced by lines
// starting with prefix (e.g. "__KGRUN_GPU_<nonce>_"). The section named
// by the END marker terminates the last section; any tail after it is
// dropped, as is any preamble before the first marker.
func SplitNonceSections(raw, prefix string) map[string]string {
	sections := map[string]string{}
	cur := ""
	var buf strings.Builder
	flush := func() {
		if cur != "" {
			sections[cur] = buf.String()
			buf.Reset()
		}
	}
	for _, line := range strings.Split(raw, "\n") {
		trimmed := strings.TrimSpace(line)
		if name, ok := strings.CutPrefix(trimmed, prefix); ok {
			flush()
			if name == "END" {
				cur = ""
			} else {
				cur = name
			}
			continue
		}
		if cur != "" {
			if buf.Len() > 0 {
				buf.WriteByte('\n')
			}
			buf.WriteString(line)
		}
	}
	flush()
	return sections
}
