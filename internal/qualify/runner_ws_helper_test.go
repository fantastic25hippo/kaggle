package qualify

import (
	"bufio"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func verifyTestWSAccept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func readVerifyTestClientFrame(br *bufio.Reader) ([]byte, error) {
	var h [2]byte
	if _, err := io.ReadFull(br, h[:]); err != nil {
		return nil, err
	}
	op := h[0] & 0x0f
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		var ext [2]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(ext[:]))
	} else if ln == 127 {
		var ext [8]byte
		if _, err := io.ReadFull(br, ext[:]); err != nil {
			return nil, err
		}
		ln = binary.BigEndian.Uint64(ext[:])
	}
	var mask [4]byte
	if masked {
		if _, err := io.ReadFull(br, mask[:]); err != nil {
			return nil, err
		}
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= mask[i%4]
		}
	}
	if op == 0x8 {
		return nil, io.EOF
	}
	return d, nil
}

func writeVerifyTestServerFrame(conn net.Conn, v any) {
	b, _ := json.Marshal(v)
	hdr := []byte{0x81}
	switch {
	case len(b) <= 125:
		hdr = append(hdr, byte(len(b)))
	case len(b) <= 65535:
		hdr = append(hdr, 126, byte(len(b)>>8), byte(len(b)))
	default:
		hdr = append(hdr, 127, 0, 0, 0, 0, byte(len(b)>>24), byte(len(b)>>16), byte(len(b)>>8), byte(len(b)))
	}
	_, _ = conn.Write(append(hdr, b...))
}

func verifyDecodeShell(code string) (script, marker string) {
	if i := strings.Index(code, "b64decode('"); i >= 0 {
		rest := code[i+len("b64decode('"):]
		if j := strings.IndexByte(rest, '\''); j >= 0 {
			if raw, err := base64.StdEncoding.DecodeString(rest[:j]); err == nil {
				script = string(raw)
			}
		}
	}
	if i := strings.Index(code, "__KGRUN_EXIT_"); i >= 0 {
		rest := code[i:]
		if j := strings.IndexByte(rest, ':'); j >= 0 {
			marker = rest[:j+1]
		}
	}
	return script, marker
}

func newVerifyTestJWS(t *testing.T, fn func(code string) (string, string, time.Duration)) (*jws.Client, string) {
	t.Helper()
	const (
		jwe = "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..TEST_IV_0001.TEST_CT_0002.TEST_TAG_0003"
		kid = "kern-verify-test"
	)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasSuffix(r.URL.Path, "/api/kernels/"+kid+"/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		hj, ok := w.(http.Hijacker)
		if !ok {
			http.Error(w, "no hijack", http.StatusInternalServerError)
			return
		}
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + verifyTestWSAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
		_ = rw.Flush()
		for {
			raw, err := readVerifyTestClientFrame(rw.Reader)
			if err != nil {
				return
			}
			var req struct {
				Header struct {
					MsgID   string `json:"msg_id"`
					MsgType string `json:"msg_type"`
				} `json:"header"`
				Content struct {
					Code string `json:"code"`
				} `json:"content"`
			}
			if json.Unmarshal(raw, &req) != nil || req.Header.MsgType != "execute_request" {
				continue
			}
			stdout, stderr, delay := fn(req.Content.Code)
			if delay > 0 {
				time.Sleep(delay)
			}
			if stdout != "" {
				writeVerifyTestServerFrame(conn, map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stdout", "text": stdout},
				})
			}
			if stderr != "" {
				writeVerifyTestServerFrame(conn, map[string]any{
					"channel":       "iopub",
					"header":        map[string]any{"msg_type": "stream"},
					"parent_header": map[string]any{"msg_id": req.Header.MsgID},
					"content":       map[string]any{"name": "stderr", "text": stderr},
				})
			}
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "shell",
				"header":        map[string]any{"msg_type": "execute_reply"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"status": "ok"},
			})
			writeVerifyTestServerFrame(conn, map[string]any{
				"channel":       "iopub",
				"header":        map[string]any{"msg_type": "status"},
				"parent_header": map[string]any{"msg_id": req.Header.MsgID},
				"content":       map[string]any{"execution_state": "idle"},
			})
		}
	}))
	t.Cleanup(srv.Close)
	sec, err := secreturl.Parse(srv.URL + "/k/12345678/" + jwe + "/proxy")
	if err != nil {
		t.Fatalf("parse fake secret URL: %v", err)
	}
	return jws.New(sec, sec.HTTPClient(nil, 10*time.Second)), kid
}
