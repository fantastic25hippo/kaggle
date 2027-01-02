package jws

import (
	"bufio"
	"cmp"
	"context"
	"crypto/rand"
	"crypto/sha1" //nolint:gosec // RFC 6455 mandates SHA-1 for Sec-WebSocket-Accept handshake
	"crypto/tls"
	"encoding/base64"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func dialWSConn(ctx context.Context, scheme, host, reqURI, wsKey string) (net.Conn, *bufio.Reader, error) {
	hn, _, err := net.SplitHostPort(host)
	tlsOn, addr := scheme == "https" || scheme == "wss", host
	if err != nil {
		hn, addr = host, net.JoinHostPort(host, "80")
		if tlsOn {
			addr = net.JoinHostPort(host, "443")
		}
	}
	var conn net.Conn
	if tlsOn {
		conn, err = (&tls.Dialer{Config: &tls.Config{ServerName: hn}}).DialContext(ctx, "tcp", addr)
	} else {
		conn, err = (&net.Dialer{}).DialContext(ctx, "tcp", addr)
	}
	if err != nil {
		return nil, nil, err
	}
	stopClose := context.AfterFunc(ctx, func() { _ = conn.Close() })
	defer stopClose()
	if dl, ok := ctx.Deadline(); ok {
		_ = conn.SetDeadline(dl)
	} else {
		_ = conn.SetDeadline(time.Now().Add(defaultAPITimeout))
	}
	_, err = fmt.Fprintf(
		conn,
		"GET %s HTTP/1.1\r\nHost: %s\r\nUser-Agent: %s\r\nOrigin: %s://%s\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: %s\r\nSec-WebSocket-Version: 13\r\n\r\n",
		reqURI, host, secreturl.UserAgent, scheme, host, wsKey,
	)
	if err != nil {
		_ = conn.Close()
		return nil, nil, err
	}
	br := bufio.NewReader(conn)
	resp, rerr := http.ReadResponse(br, &http.Request{Method: http.MethodGet})
	if rerr != nil || resp == nil {
		_ = conn.Close()
		return nil, nil, cmp.Or(rerr, errors.New("websocket upgrade failed"))
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusSwitchingProtocols {
		_ = conn.Close()
		if secreturl.IsSessionExpired(resp) {
			return nil, nil, ErrSessionExpired
		}
		return nil, nil, fmt.Errorf("websocket upgrade failed: %d", resp.StatusCode)
	}
	sum := sha1.Sum([]byte(wsKey + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11")) //nolint:gosec // RFC 6455 Sec-WebSocket-Accept
	wantAccept := base64.StdEncoding.EncodeToString(sum[:])
	if !strings.EqualFold(resp.Header.Get("Upgrade"), "websocket") || resp.Header.Get("Sec-WebSocket-Accept") != wantAccept {
		_ = conn.Close()
		return nil, nil, fmt.Errorf("websocket upgrade failed: %d", resp.StatusCode)
	}
	return conn, br, nil
}

func writeMaskedFrame(w io.Writer, op byte, p []byte) error {
	var h [14]byte
	h[0] = 0x80 | op
	hl := 2
	switch {
	case len(p) < 126:
		h[1] = 0x80 | byte(len(p)) //nolint:gosec // len(p) < 126 fits in byte
	case len(p) <= 0xffff:
		h[1] = 0x80 | 126
		binary.BigEndian.PutUint16(h[2:4], uint16(len(p))) //nolint:gosec // len(p) <= 0xffff fits in uint16
		hl = 4
	default:
		h[1] = 0x80 | 127
		binary.BigEndian.PutUint64(h[2:10], uint64(len(p)))
		hl = 10
	}
	mask := h[hl : hl+4]
	_, _ = rand.Read(mask)
	out := make([]byte, hl+4+len(p))
	copy(out, h[:hl+4])
	for i, b := range p {
		out[hl+4+i] = b ^ mask[i%4]
	}
	_, err := w.Write(out)
	return err
}

func readFrame(br *bufio.Reader) (op byte, fin bool, data []byte, err error) {
	var h [14]byte
	if _, err = io.ReadFull(br, h[:2]); err != nil {
		return 0, false, nil, err
	}
	fin, op, masked, ln := h[0]&0x80 != 0, h[0]&0x0f, h[1]&0x80 != 0, uint64(h[1]&0x7f)
	switch ln {
	case 126:
		if _, err = io.ReadFull(br, h[2:4]); err != nil {
			return 0, false, nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	case 127:
		if _, err = io.ReadFull(br, h[2:10]); err != nil {
			return 0, false, nil, err
		}
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	if ln > maxWSFrameBytes {
		return 0, false, nil, errors.New("websocket frame too large")
	}
	if masked {
		if _, err = io.ReadFull(br, h[10:14]); err != nil {
			return 0, false, nil, err
		}
	}
	data = make([]byte, ln)
	if _, err = io.ReadFull(br, data); err != nil {
		return 0, false, nil, err
	}
	if masked {
		for i := range data {
			data[i] ^= h[10+i%4]
		}
	}
	return op, fin, data, nil
}

func randBytes(n int) []byte {
	b := make([]byte, n)
	_, _ = rand.Read(b)
	return b
}

func randHex(n int) string {
	return fmt.Sprintf("%x", randBytes(n))
}
