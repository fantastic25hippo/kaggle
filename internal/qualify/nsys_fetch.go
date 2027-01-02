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
	"github.com/fantastic25hippo/kaggle/internal/shellquote"
)

const (
	nsysChunkBytes        = 1 << 20
	nsysInlineBudgetBytes = 1 << 20
	maxNsysB64Bytes       = 32 << 20
	maxNsysCSVBytes       = 64 << 20
	nsysTmpB64Path        = "/tmp/kgrun/state/.nsys_chunk.b64"
	nsysSizeMarker        = "NSYS_GZ_B64_SIZE:"
	nsysInlineMarker      = "NSYS_GZ_B64_INLINE:"
	nsysEmptyMarker       = "NSYS_EMPTY"
)

type nsysBatchTarget struct {
	key        string
	remotePath string
	tmpPath    string
}

var nsysBatchTargets = []nsysBatchTarget{
	{key: "TRACE", remotePath: "/tmp/kgrun/state/nsys_gpu_trace.csv", tmpPath: "/tmp/kgrun/state/.nsys_trace.b64"},
	{key: "API", remotePath: "/tmp/kgrun/state/nsys_api_sum.csv", tmpPath: "/tmp/kgrun/state/.nsys_api.b64"},
	{key: "MEM", remotePath: "/tmp/kgrun/state/nsys_mem_size.csv", tmpPath: "/tmp/kgrun/state/.nsys_mem.b64"},
}

func nsysBatchScript(nonce string, inlineBudget int) string {
	if inlineBudget < 0 {
		inlineBudget = 0
	}
	pfx := "__KGRUN_NSYS_" + nonce + "_"
	var b strings.Builder
	b.WriteString("set -o pipefail\nmkdir -p /tmp/kgrun/state\nrm -f")
	for _, t := range nsysBatchTargets {
		b.WriteByte(' ')
		b.WriteString(shellquote.Quote(t.tmpPath))
	}
	fmt.Fprintf(&b, "\nrem=%d\n", inlineBudget)
	for _, t := range nsysBatchTargets {
		qRemote := shellquote.Quote(t.remotePath)
		qTmp := shellquote.Quote(t.tmpPath)
		fmt.Fprintf(&b, `printf '%[1]s%[2]s\n'
if [ ! -s %[3]s ]; then
  echo %[4]s
else
  if b64=$(gzip -c %[3]s | base64 -w 0 | tr '+/' '-_'); then
    sz=${#b64}
    if [ "$sz" -eq 0 ]; then
      echo %[4]s
    elif [ "$sz" -le "$rem" ]; then
      rem=$((rem - sz))
      printf '%[5]s%%s\n' "$b64"
    else
      printf '%%s' "$b64" > %[6]s
      printf '%[7]s%%d\n' "$sz"
    fi
  else
    echo %[4]s
  fi
fi
`, pfx, t.key, qRemote, nsysEmptyMarker, nsysInlineMarker, qTmp, nsysSizeMarker)
	}
	fmt.Fprintf(&b, "printf '%sEND\\n'\n", pfx)
	return b.String()
}

func nsysPrepareScript(remotePath string) string {
	q := shellquote.Quote(remotePath)
	tmp := shellquote.Quote(nsysTmpB64Path)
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

func nsysChunkFileScript(tmpPath string, offset int64, chunkBytes int, cleanup bool) string {
	q := shellquote.Quote(tmpPath)
	cmd := fmt.Sprintf("tail -c +%d %s | head -c %d", offset+1, q, chunkBytes)
	if cleanup {
		cmd += "; rm -f " + q
	}
	return cmd
}

func nsysChunkScript(offset int64, chunkBytes int) string {
	return nsysChunkFileScript(nsysTmpB64Path, offset, chunkBytes, false)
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

func parseNsysSectionOutput(out string) (inlineB64 string, total int64, isInline, hasSize bool) {
	for _, line := range strings.Split(out, "\n") {
		line = strings.TrimSpace(line)
		if strings.HasPrefix(line, nsysInlineMarker) {
			return strings.TrimSpace(strings.TrimPrefix(line, nsysInlineMarker)), 0, true, false
		}
		if strings.HasPrefix(line, nsysSizeMarker) {
			val := strings.TrimSpace(strings.TrimPrefix(line, nsysSizeMarker))
			if idx := strings.IndexAny(val, " \t\r"); idx >= 0 {
				val = val[:idx]
			}
			if n, err := strconv.ParseInt(val, 10, 64); err == nil {
				return "", n, false, true
			}
		}
	}
	return "", 0, false, false
}

func decodeNsysGzipBase64(b64 string) (string, error) {
	if int64(len(b64)) > maxNsysB64Bytes {
		return "", fmt.Errorf("nsys base64 size %d exceeds maximum %d bytes", len(b64), maxNsysB64Bytes)
	}
	gzBytes, err := base64.URLEncoding.DecodeString(b64)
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

func fetchNsysTempChunks(ctx context.Context, exec qualifyShellExec, kernelID, tmpPath string, total int64, chunkBytes int) (csv string, cleaned bool, err error) {
	if total <= 0 {
		return "", false, nil
	}
	if total > maxNsysB64Bytes {
		return "", false, fmt.Errorf("nsys base64 size %d exceeds maximum %d bytes", total, maxNsysB64Bytes)
	}
	var b64 strings.Builder
	b64.Grow(int(total))
	for off := int64(0); off < total; off += int64(chunkBytes) {
		isFinal := off+int64(chunkBytes) >= total
		chunkOut, cerr := exec(ctx, kernelID, nsysChunkFileScript(tmpPath, off, chunkBytes, isFinal), 60*time.Second)
		if cerr != nil {
			return "", false, cerr
		}
		if isFinal {
			cleaned = true
		}
		chunk := strings.TrimSpace(chunkOut)
		if chunk == "" {
			return "", cleaned, fmt.Errorf("empty nsys base64 chunk at offset %d", off)
		}
		if int64(b64.Len())+int64(len(chunk)) > maxNsysB64Bytes {
			return "", cleaned, fmt.Errorf("nsys base64 accumulated size %d exceeds maximum %d bytes", int64(b64.Len())+int64(len(chunk)), maxNsysB64Bytes)
		}
		b64.WriteString(chunk)
	}
	if int64(b64.Len()) != total {
		return "", cleaned, fmt.Errorf("nsys base64 length=%d, want %d", b64.Len(), total)
	}
	decoded, derr := decodeNsysGzipBase64(b64.String())
	return decoded, cleaned, derr
}

// fetchRemoteNsysCSV downloads a remote nsys CSV without pulling raw .nsys-rep
// files, using gzip+base64 chunks well below the 4 MiB Kaggle WS frame ceiling.
func fetchRemoteNsysCSV(ctx context.Context, jwsClient *jws.Client, kernelID, remotePath string) (string, error) {
	return fetchRemoteNsysCSVWith(ctx, jwsQualifyExec(jwsClient, "nsys"), kernelID, remotePath, nsysChunkBytes)
}

func fetchRemoteNsysCSVWith(ctx context.Context, exec qualifyShellExec, kernelID, remotePath string, chunkBytes int) (string, error) {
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
	return decodeNsysGzipBase64(b64.String())
}

func collectRemoteNsys(ctx context.Context, jwsClient *jws.Client, kernelID string, w *WorkloadArtifact, decodeSteps int) {
	collectRemoteNsysWith(ctx, jwsQualifyExec(jwsClient, "nsys"), kernelID, w, decodeSteps, nsysChunkBytes)
}

func collectRemoteNsysWith(ctx context.Context, exec qualifyShellExec, kernelID string, w *WorkloadArtifact, decodeSteps, chunkBytes int) {
	if w == nil || exec == nil {
		return
	}
	if chunkBytes <= 0 {
		chunkBytes = nsysChunkBytes
	}
	inlineBudget := min(nsysInlineBudgetBytes, chunkBytes)
	nonce := jws.ScriptNonce()
	pfx := "__KGRUN_NSYS_" + nonce + "_"
	batchOut, err := exec(ctx, kernelID, nsysBatchScript(nonce, inlineBudget), 60*time.Second)
	if err != nil {
		return
	}
	sections := jws.SplitNonceSections(batchOut, pfx)

	type parsedTarget struct {
		target    nsysBatchTarget
		inlineB64 string
		total     int64
		isInline  bool
		hasSize   bool
	}
	parsed := make(map[string]parsedTarget, len(nsysBatchTargets))
	pendingTemps := map[string]bool{}
	for _, t := range nsysBatchTargets {
		inlineB64, total, isInline, hasSize := parseNsysSectionOutput(sections[t.key])
		parsed[t.key] = parsedTarget{
			target:    t,
			inlineB64: inlineB64,
			total:     total,
			isInline:  isInline,
			hasSize:   hasSize,
		}
		if hasSize {
			pendingTemps[t.tmpPath] = true
		}
	}
	defer func() {
		if len(pendingTemps) == 0 {
			return
		}
		var rm strings.Builder
		rm.WriteString("rm -f")
		for _, t := range nsysBatchTargets {
			if pendingTemps[t.tmpPath] {
				rm.WriteByte(' ')
				rm.WriteString(shellquote.Quote(t.tmpPath))
			}
		}
		cctx, cancel := context.WithTimeout(context.WithoutCancel(ctx), 15*time.Second)
		defer cancel()
		_, _ = exec(cctx, kernelID, rm.String(), 15*time.Second)
	}()

	resolve := func(key string) (string, error) {
		pt := parsed[key]
		if pt.isInline {
			if pt.inlineB64 == "" {
				return "", nil
			}
			return decodeNsysGzipBase64(pt.inlineB64)
		}
		if pt.hasSize {
			csv, cleaned, cerr := fetchNsysTempChunks(ctx, exec, kernelID, pt.target.tmpPath, pt.total, chunkBytes)
			if cleaned {
				delete(pendingTemps, pt.target.tmpPath)
			}
			return csv, cerr
		}
		return "", nil
	}

	trace, err := resolve("TRACE")
	if err != nil || strings.TrimSpace(trace) == "" {
		return
	}
	ns, err := ParseNsysGPUTraceCSV(trace, decodeSteps)
	if err != nil {
		return
	}
	if api, aerr := resolve("API"); aerr == nil && strings.TrimSpace(api) != "" {
		_ = ParseNsysAPISumCSV(api, ns, decodeSteps)
	}
	if mem, merr := resolve("MEM"); merr == nil && strings.TrimSpace(mem) != "" {
		_ = ParseNsysMemSizeCSV(mem, ns)
	}
	w.Nsys = ns
}
