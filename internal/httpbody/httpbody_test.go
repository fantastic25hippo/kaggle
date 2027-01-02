package httpbody_test

import (
	"bytes"
	"io"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/httpbody"
)

type trackingReadCloser struct {
	r      io.Reader
	read   int64
	closed bool
}

func (t *trackingReadCloser) Read(p []byte) (int, error) {
	n, err := t.r.Read(p)
	t.read += int64(n)
	return n, err
}

func (t *trackingReadCloser) Close() error {
	t.closed = true
	return nil
}

func TestDrainAndCloseNil(t *testing.T) {
	httpbody.DrainAndClose(nil)
}

func TestDrainAndCloseUpToCap(t *testing.T) {
	for _, size := range []int64{0, 48, 4096, httpbody.MaxDrainBytes} {
		rc := &trackingReadCloser{r: bytes.NewReader(make([]byte, size))}
		httpbody.DrainAndClose(rc)
		if !rc.closed {
			t.Fatalf("size=%d: body was not closed", size)
		}
		if rc.read != size {
			t.Fatalf("size=%d: read %d bytes, want %d", size, rc.read, size)
		}
	}
}

func TestDrainAndCloseStopsAtCap(t *testing.T) {
	oversized := httpbody.MaxDrainBytes + 64<<10
	rc := &trackingReadCloser{r: bytes.NewReader(make([]byte, oversized))}
	httpbody.DrainAndClose(rc)
	if !rc.closed {
		t.Fatal("oversized body was not closed")
	}
	if rc.read != httpbody.MaxDrainBytes {
		t.Fatalf("oversized body read %d bytes, want cap %d", rc.read, httpbody.MaxDrainBytes)
	}
}
