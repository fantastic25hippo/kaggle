package httpbody

import "io"

// MaxDrainBytes caps how much of an HTTP response body DrainAndClose will
// read before closing so keep-alive connections can be reused without
// blocking indefinitely on oversized or malformed upstream responses.
const MaxDrainBytes int64 = 64 << 10

// DrainAndClose drains at most MaxDrainBytes from body to io.Discard and
// closes it. A nil body is a no-op.
func DrainAndClose(body io.ReadCloser) {
	if body == nil {
		return
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(body, MaxDrainBytes))
	_ = body.Close()
}
