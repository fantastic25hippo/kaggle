package supervisor

import (
	"bufio"
	"context"
	"crypto/sha1"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

const benchTestPath = "/k/12345678/eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..BENCH_IV.BENCH_CT.BENCH_TAG/proxy"

func benchWSAccept(key string) string {
	sum := sha1.Sum([]byte(key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"))
	return base64.StdEncoding.EncodeToString(sum[:])
}

func benchReadClientFrame(br *bufio.Reader) ([]byte, error) {
	var h [14]byte
	if _, err := io.ReadFull(br, h[:2]); err != nil {
		return nil, err
	}
	masked := h[1]&0x80 != 0
	ln := uint64(h[1] & 0x7f)
	if ln == 126 {
		if _, err := io.ReadFull(br, h[2:4]); err != nil {
			return nil, err
		}
		ln = uint64(binary.BigEndian.Uint16(h[2:4]))
	} else if ln == 127 {
		if _, err := io.ReadFull(br, h[2:10]); err != nil {
			return nil, err
		}
		ln = binary.BigEndian.Uint64(h[2:10])
	}
	if masked {
		if _, err := io.ReadFull(br, h[10:14]); err != nil {
			return nil, err
		}
	}
	d := make([]byte, ln)
	if _, err := io.ReadFull(br, d); err != nil {
		return nil, err
	}
	if masked {
		for i := range d {
			d[i] ^= h[10+i%4]
		}
	}
	return d, nil
}

func benchWriteServerTextFrame(w io.Writer, msg any) error {
	p, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	var h [10]byte
	h[0] = 0x81
	hl := 2
	switch {
	case len(p) < 126:
		h[1] = byte(len(p))
	case len(p) <= 0xffff:
		h[1] = 126
		binary.BigEndian.PutUint16(h[2:4], uint16(len(p)))
		hl = 4
	default:
		h[1] = 127
		binary.BigEndian.PutUint64(h[2:10], uint64(len(p)))
		hl = 10
	}
	if _, err := w.Write(h[:hl]); err != nil {
		return err
	}
	_, err = w.Write(p)
	return err
}

func benchExtractExecShell(pyCode string) (script string, marker string, ok bool) {
	const pfx = "base64.b64decode('"
	i := strings.Index(pyCode, pfx)
	if i < 0 {
		return "", "", false
	}
	rest := pyCode[i+len(pfx):]
	j := strings.IndexByte(rest, '\'')
	if j < 0 {
		return "", "", false
	}
	raw, err := base64.StdEncoding.DecodeString(rest[:j])
	if err != nil {
		return "", "", false
	}
	mIdx := strings.Index(pyCode, "__KGRUN_EXIT_")
	if mIdx < 0 {
		return "", "", false
	}
	mEnd := strings.IndexByte(pyCode[mIdx:], ':')
	if mEnd < 0 {
		return "", "", false
	}
	return string(raw), pyCode[mIdx : mIdx+mEnd+1], true
}

func startLoopbackLogBenchServer(tb testing.TB, dials *atomic.Int64) (*httptest.Server, *jws.Client) {
	tb.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.HasPrefix(r.URL.Path, benchTestPath+"/api/kernels/kid-1/channels") {
			w.WriteHeader(http.StatusNotFound)
			return
		}
		dials.Add(1)
		hj, ok := w.(http.Hijacker)
		if !ok {
			return
		}
		conn, rw, err := hj.Hijack()
		if err != nil {
			return
		}
		defer conn.Close()
		_, _ = rw.WriteString("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: " + benchWSAccept(r.Header.Get("Sec-WebSocket-Key")) + "\r\n\r\n")
		_ = rw.Flush()

		rawReq, err := benchReadClientFrame(rw.Reader)
		if err != nil {
			return
		}
		var req struct {
			Header struct {
				MsgID string `json:"msg_id"`
			} `json:"header"`
			Content struct {
				Code string `json:"code"`
			} `json:"content"`
		}
		if err := json.Unmarshal(rawReq, &req); err != nil {
			return
		}
		script, marker, ok := benchExtractExecShell(req.Content.Code)
		if !ok {
			return
		}

		cmd := exec.Command("bash", "-c", script)
		out, runErr := cmd.CombinedOutput()
		exitCode := 0
		if runErr != nil {
			if ee, ok := runErr.(*exec.ExitError); ok {
				exitCode = ee.ExitCode()
			} else {
				exitCode = 1
			}
		}

		_ = benchWriteServerTextFrame(conn, map[string]any{
			"channel":       "iopub",
			"header":        map[string]any{"msg_type": "stream"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"name": "stdout", "text": fmt.Sprintf("%s\n%s%d\n", string(out), marker, exitCode)},
		})
		_ = benchWriteServerTextFrame(conn, map[string]any{
			"channel":       "shell",
			"header":        map[string]any{"msg_type": "execute_reply"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"status": "ok"},
		})
		_ = benchWriteServerTextFrame(conn, map[string]any{
			"channel":       "iopub",
			"header":        map[string]any{"msg_type": "status"},
			"parent_header": map[string]any{"msg_id": req.Header.MsgID},
			"content":       map[string]any{"execution_state": "idle"},
		})
	}))
	sec, err := secreturl.Parse(srv.URL + benchTestPath)
	if err != nil {
		srv.Close()
		tb.Fatal(err)
	}
	return srv, jws.New(sec, nil)
}

type tickBenchWriter struct {
	mu             sync.Mutex
	linesPerTick   int
	targetTicks    int
	initialSeen    int
	tickLinesSeen  int
	ticksCompleted int
	onStart        func()
	onAppendNext   func(tick int)
	onDone         func()
}

func (w *tickBenchWriter) Write(p []byte) (int, error) {
	w.mu.Lock()
	defer w.mu.Unlock()
	nLines := strings.Count(string(p), "\n")
	for i := 0; i < nLines; i++ {
		if w.initialSeen < w.linesPerTick {
			w.initialSeen++
			if w.initialSeen == w.linesPerTick {
				w.onStart()
				w.onAppendNext(1)
			}
			continue
		}
		w.tickLinesSeen++
		if w.tickLinesSeen == w.linesPerTick {
			w.tickLinesSeen = 0
			w.ticksCompleted++
			if w.ticksCompleted >= w.targetTicks {
				w.onDone()
			} else {
				w.onAppendNext(w.ticksCompleted + 1)
			}
		}
	}
	return len(p), nil
}

func BenchmarkFetchEngineLogsActivePollTick(b *testing.B) {
	if _, err := exec.LookPath("bash"); err != nil {
		b.Skip("bash not available")
	}
	for _, stream := range []string{"stderr", "both"} {
		b.Run(stream, func(b *testing.B) {
			baseDir := b.TempDir()
			stateDir := filepath.Join(baseDir, "state")
			if err := os.MkdirAll(stateDir, 0o755); err != nil {
				b.Fatal(err)
			}
			stderrPath := filepath.Join(stateDir, "engine.stderr.log")
			stdoutPath := filepath.Join(stateDir, "engine.stdout.log")
			if err := os.WriteFile(stderrPath, []byte("boot-err\n"), 0o600); err != nil {
				b.Fatal(err)
			}
			if err := os.WriteFile(stdoutPath, []byte("boot-out\n"), 0o600); err != nil {
				b.Fatal(err)
			}

			var dials atomic.Int64
			srv, client := startLoopbackLogBenchServer(b, &dials)
			defer srv.Close()

			appendFile := func(p, line string) {
				f, err := os.OpenFile(p, os.O_APPEND|os.O_WRONLY, 0o600)
				if err != nil {
					b.Error(err)
					return
				}
				_, _ = f.WriteString(line)
				_ = f.Close()
			}

			ctx, cancel := context.WithCancel(context.Background())
			defer cancel()

			linesPerTick := 1
			if stream == "both" {
				linesPerTick = 2
			}
			var tickDials int64
			writer := &tickBenchWriter{
				linesPerTick: linesPerTick,
				targetTicks:  b.N,
				onStart: func() {
					dials.Store(0)
					b.ResetTimer()
				},
				onAppendNext: func(tick int) {
					line := fmt.Sprintf("engine log tick %d\n", tick)
					appendFile(stderrPath, line)
					if stream == "both" {
						appendFile(stdoutPath, line)
					}
				},
				onDone: func() {
					b.StopTimer()
					tickDials = dials.Load()
					cancel()
				},
			}

			err := FetchEngineLogs(ctx, client, "kid-1", LogOptions{
				RemoteDir:    baseDir,
				Stream:       stream,
				TailLines:    1,
				TailSet:      true,
				Follow:       true,
				PollInterval: time.Microsecond,
			}, writer)
			if err != nil {
				b.Fatal(err)
			}
			b.ReportMetric(float64(tickDials)/float64(b.N), "dials/tick")
		})
	}
}
