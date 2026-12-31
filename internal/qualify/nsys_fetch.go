package qualify

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"fmt"
	"io"
	"strconv"
	"strings"
	"time"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

const (
	nsysChunkBytes  = 1 << 20
	maxNsysB64Bytes = 32 << 20
	maxNsysCSVBytes = 64 << 20
	nsysTmpB64Path  = "/tmp/kgrun/state/.nsys_chunk.b64"
	nsysSizeMarker  = "NSYS_GZ_B64_SIZE:"
	nsysEmptyMarker = "NSYS_EMPTY"
)

type nsysShellExec func(ctx context.Context, kernelID, script string, timeout time.Duration) (string, error)

func jwsNsysExec(c *jws.Client) nsysShellExec {
	return func(ctx context.Context, kernelID, script string, timeout time.Duration) (string, error) {
		if c == nil {
			return "", fmt.Errorf("nil jws client")
		}
		res, err := c.ExecShell(ctx, kernelID, script, timeout)
		if err != nil {
			return "", err
		}
		if res == nil {
			return "", fmt.Errorf("nil jws exec result")
		}
		if res.ExitCode != 0 {
			return res.Stdout, fmt.Errorf("nsys shell command exited %d", res.ExitCode)
		}
		return res.Stdout, nil
	}
}

func shellQuote(s string) string {
	return "'" + strings.ReplaceAll(s, "'", `'\''`) + "'"
}

func nsysPrepareScript(remotePath string) string {
	q := shellQuote(remotePath)
	tmp := shellQuote(nsysTmpB64Path)
	return fmt.Sprintf(`mkdir -p /tmp/kgrun/state
rm -f %s
if [ ! -s %s ]; then
  echo %s
  exit 0
fi
if ! gzip -c %s | base64 -w 0 | tr '+/' '-_' > %s; then
  rm -f %s
  echo %s
  exit 0
fi
echo "%s$(wc -c < %s | tr -d ' ')"
`, tmp, q, nsysEmptyMarker, q, tmp, tmp, nsysEmptyMarker, nsysSizeMarker, tmp)
}

func nsysChunkScript(offset int64, chunkBytes int) string {
	return fmt.Sprintf("tail -c +%d %s | head -c %d", offset+1, shellQuote(nsysTmpB64Path), chunkBytes)
}

const nsysCleanupScript = "rm -f " + nsysTmpB64Path

func looksLikeNsysCSV(out string) bool {
	if strings.Contains(out, nsysSizeMarker) || strings.Contains(out, nsysEmptyMarker) {
		return false
	}
	if !strings.Contains(out, ",") {
		return false
	}
	low := strings.ToLower(out)
	for _, marker := range []string{
		"start (ns)", "duration (ns)", "num calls", "name,", ",name",
		"operation,", "total (",
	} {
		if strings.Contains(low, marker) {
			return true
		}
	}
	return false
}

func parseNsysPrepareOutput(out string) (total int64, empty bool, found bool) {
	if strings.Contains(out, nsysEmptyMarker) {
		empty = true
	}
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if !strings.HasPrefix(line, nsysSizeMarker) {
			continue
		}
		val := strings.TrimSpace(strings.TrimPrefix(line, nsysSizeMarker))
		if idx := strings.IndexAny(val, " \t\r"); idx >= 0 {
			val = val[:idx]
		}
		n, err := strconv.ParseInt(val, 10, 64)
		if err == nil {
			return n, false, true
		}
	}
	return 0, empty, false
}

// fetchRemoteNsysCSV downloads a remote nsys CSV without pulling raw .nsys-rep
// files, using gzip+base64 chunks well below the 4 MiB Kaggle WS frame ceiling.
func fetchRemoteNsysCSV(ctx context.Context, jwsClient *jws.Client, kernelID, remotePath string) (string, error) {
	return fetchRemoteNsysCSVWith(ctx, jwsNsysExec(jwsClient), kernelID, remotePath, nsysChunkBytes)
}

func fetchRemoteNsysCSVWith(ctx context.Context, exec nsysShellExec, kernelID, remotePath string, chunkBytes int) (string, error) {
	if exec == nil {
		return "", fmt.Errorf("nil nsys shell exec")
	}
	if chunkBytes <= 0 {
		chunkBytes = nsysChunkBytes
	}
	prepOut, err := exec(ctx, kernelID, nsysPrepareScript(remotePath), 60*time.Second)
	if err != nil {
		return "", err
	}
	if looksLikeNsysCSV(prepOut) {
		if len(prepOut) > maxNsysCSVBytes {
			return "", fmt.Errorf("nsys CSV size %d exceeds maximum %d bytes", len(prepOut), maxNsysCSVBytes)
		}
		return prepOut, nil
	}
	total, empty, found := parseNsysPrepareOutput(prepOut)
	if !found {
		if empty || strings.TrimSpace(prepOut) == "" {
			return "", nil
		}
		return "", fmt.Errorf("nsys prepare output missing size marker")
	}
	defer func() {
		cctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 15*time.Second)
		defer cancel()
		_, _ = exec(cctx, kernelID, nsysCleanupScript, 15*time.Second)
	}()
	if total <= 0 {
		return "", nil
	}
	if total > maxNsysB64Bytes {
		return "", fmt.Errorf("nsys base64 size %d exceeds maximum %d bytes", total, maxNsysB64Bytes)
	}

	var b64 strings.Builder
	b64.Grow(int(total))
	for off := int64(0); off < total; off += int64(chunkBytes) {
		chunkOut, cerr := exec(ctx, kernelID, nsysChunkScript(off, chunkBytes), 60*time.Second)
		if cerr != nil {
			return "", cerr
		}
		chunk := strings.TrimSpace(chunkOut)
		if chunk == "" {
			return "", fmt.Errorf("empty nsys base64 chunk at offset %d", off)
		}
		if int64(b64.Len())+int64(len(chunk)) > maxNsysB64Bytes {
			return "", fmt.Errorf("nsys base64 accumulated size %d exceeds maximum %d bytes", int64(b64.Len())+int64(len(chunk)), maxNsysB64Bytes)
		}
		b64.WriteString(chunk)
	}
	if int64(b64.Len()) != total {
		return "", fmt.Errorf("nsys base64 length=%d, want %d", b64.Len(), total)
	}
	gzBytes, err := base64.URLEncoding.DecodeString(b64.String())
	if err != nil {
		return "", fmt.Errorf("decode nsys base64: %w", err)
	}
	zr, err := gzip.NewReader(bytes.NewReader(gzBytes))
	if err != nil {
		return "", fmt.Errorf("open nsys gzip: %w", err)
	}
	defer zr.Close()
	csvBytes, err := io.ReadAll(io.LimitReader(zr, maxNsysCSVBytes+1))
	if err != nil {
		return "", fmt.Errorf("gunzip nsys CSV: %w", err)
	}
	if len(csvBytes) > maxNsysCSVBytes {
		return "", fmt.Errorf("decompressed nsys CSV size exceeds maximum %d bytes", maxNsysCSVBytes)
	}
	return string(csvBytes), nil
}

func collectRemoteNsys(ctx context.Context, jwsClient *jws.Client, kernelID string, w *WorkloadArtifact, decodeSteps int) {
	collectRemoteNsysWith(ctx, jwsNsysExec(jwsClient), kernelID, w, decodeSteps, nsysChunkBytes)
}

func collectRemoteNsysWith(ctx context.Context, exec nsysShellExec, kernelID string, w *WorkloadArtifact, decodeSteps, chunkBytes int) {
	if w == nil {
		return
	}
	trace, err := fetchRemoteNsysCSVWith(ctx, exec, kernelID, "/tmp/kgrun/state/nsys_gpu_trace.csv", chunkBytes)
	if err != nil || strings.TrimSpace(trace) == "" {
		return
	}
	ns, err := ParseNsysGPUTraceCSV(trace, decodeSteps)
	if err != nil {
		return
	}
	if api, aerr := fetchRemoteNsysCSVWith(ctx, exec, kernelID, "/tmp/kgrun/state/nsys_api_sum.csv", chunkBytes); aerr == nil && strings.TrimSpace(api) != "" {
		_ = ParseNsysAPISumCSV(api, ns, decodeSteps)
	}
	if mem, merr := fetchRemoteNsysCSVWith(ctx, exec, kernelID, "/tmp/kgrun/state/nsys_mem_size.csv", chunkBytes); merr == nil && strings.TrimSpace(mem) != "" {
		_ = ParseNsysMemSizeCSV(mem, ns)
	}
	w.Nsys = ns
}
