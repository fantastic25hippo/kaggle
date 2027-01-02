package healthcheck

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"mime"
	"net/http"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

// MaxBodyBytes caps the number of bytes read from a health or kernels HTTP
// response body during semantic validation. Callers should still defer
// httpbody.DrainAndClose(resp.Body) so any remaining bytes are drained before
// closing and keep-alive connections remain reusable.
const MaxBodyBytes int64 = 64 << 10

// ValidateHealthResponse validates a backend /health HTTP response.
// It requires HTTP 200, an application/json media type, and a JSON object with
// an explicit ready indicator ("status" equal to "ok" case-insensitively, or
// boolean "ok" equal to true). Contradictory fields (e.g. "ok":false alongside
// "status":"ok"), empty objects, arrays, null, and non-JSON payloads are
// rejected.
func ValidateHealthResponse(resp *http.Response) error {
	body, err := readValidatedJSONBody(resp, "health")
	if err != nil {
		return err
	}
	return ValidateHealthPayload(body)
}

// ValidateHealthPayload validates a raw /health JSON payload body.
func ValidateHealthPayload(body []byte) error {
	var obj map[string]json.RawMessage
	if err := decodeSingleJSON(body, &obj); err != nil {
		return fmt.Errorf("health response is not a JSON object: %w", err)
	}
	if obj == nil {
		return errors.New("health response must be a JSON object, got null")
	}

	var statusOK bool
	if rawStatus, hasStatus := obj["status"]; hasStatus {
		var status string
		if err := json.Unmarshal(rawStatus, &status); err != nil {
			return errors.New("health response \"status\" field must be a string")
		}
		if !strings.EqualFold(status, "ok") {
			return fmt.Errorf("health response not ready: status=%q", status)
		}
		statusOK = true
	}

	var boolOK bool
	if rawOK, hasOK := obj["ok"]; hasOK {
		var okVal bool
		if err := json.Unmarshal(rawOK, &okVal); err != nil {
			return errors.New("health response \"ok\" field must be a boolean")
		}
		if !okVal {
			return errors.New("health response not ready: ok=false")
		}
		boolOK = true
	}

	if !statusOK && !boolOK {
		return errors.New("health response missing ready indicator (\"status\":\"ok\" or \"ok\":true)")
	}
	return nil
}

// ValidateKernelsResponse validates a Jupyter /api/kernels HTTP response.
// It requires HTTP 200, an application/json media type, and a valid JSON array
// body (including an empty array "[]").
func ValidateKernelsResponse(resp *http.Response) error {
	body, err := readValidatedJSONBody(resp, "kernels")
	if err != nil {
		return err
	}
	return ValidateKernelsPayload(body)
}

// ValidateKernelsPayload validates a raw /api/kernels JSON payload body.
func ValidateKernelsPayload(body []byte) error {
	var arr []json.RawMessage
	if err := decodeSingleJSON(body, &arr); err != nil {
		return fmt.Errorf("kernels response is not a JSON array: %w", err)
	}
	if arr == nil {
		return errors.New("kernels response must be a JSON array, got null")
	}
	return nil
}

// ProcessAlive reports whether pid refers to a live, non-zombie Linux process
// under procRoot (typically "/proc"). It inspects <procRoot>/<pid>/stat first
// and falls back to <procRoot>/<pid>/status, rejecting missing, unreadable,
// zombie ('Z'), and dead ('X'/'x') processes.
func ProcessAlive(procRoot string, pid int) bool {
	if pid <= 0 || procRoot == "" {
		return false
	}
	pidDir := filepath.Join(procRoot, strconv.Itoa(pid))

	if data, err := os.ReadFile(filepath.Join(pidDir, "stat")); err == nil {
		state, ok := parseProcStatState(string(data))
		return ok && isAliveState(state)
	}
	if data, err := os.ReadFile(filepath.Join(pidDir, "status")); err == nil {
		state, ok := parseProcStatusState(string(data))
		return ok && isAliveState(state)
	}
	return false
}

func readValidatedJSONBody(resp *http.Response, kind string) ([]byte, error) {
	if resp == nil {
		return nil, fmt.Errorf("%s response is nil", kind)
	}
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s response status %d, want 200", kind, resp.StatusCode)
	}
	ct := resp.Header.Get("Content-Type")
	mediaType, _, err := mime.ParseMediaType(ct)
	if err != nil || mediaType != "application/json" {
		return nil, fmt.Errorf("%s response content-type %q is not application/json", kind, ct)
	}
	if resp.Body == nil {
		return nil, fmt.Errorf("%s response body is nil", kind)
	}
	body, err := io.ReadAll(io.LimitReader(resp.Body, MaxBodyBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read %s response body: %w", kind, err)
	}
	if int64(len(body)) > MaxBodyBytes {
		return nil, fmt.Errorf("%s response body exceeds %d bytes", kind, MaxBodyBytes)
	}
	return body, nil
}

func decodeSingleJSON(body []byte, dst any) error {
	dec := json.NewDecoder(bytes.NewReader(body))
	if err := dec.Decode(dst); err != nil {
		return err
	}
	var trailing any
	if err := dec.Decode(&trailing); err != io.EOF {
		if err == nil {
			return errors.New("unexpected trailing JSON data")
		}
		return err
	}
	return nil
}

// parseProcStatState extracts the single-character process state from the
// contents of /proc/<pid>/stat. Because the process comm field may contain
// spaces or parentheses, the state immediately follows the last ')'.
func parseProcStatState(stat string) (byte, bool) {
	idx := strings.LastIndexByte(stat, ')')
	if idx < 0 || idx+1 >= len(stat) {
		return 0, false
	}
	rest := strings.TrimSpace(stat[idx+1:])
	if rest == "" {
		return 0, false
	}
	if len(rest) > 1 && !isASCIIWhitespace(rest[1]) {
		return 0, false
	}
	return rest[0], isASCIIAlpha(rest[0])
}

// parseProcStatusState extracts the single-character process state from the
// "State:" line of /proc/<pid>/status (e.g. "State:\tS (sleeping)").
func parseProcStatusState(status string) (byte, bool) {
	for _, line := range strings.Split(status, "\n") {
		if !strings.HasPrefix(line, "State:") {
			continue
		}
		val := strings.TrimSpace(strings.TrimPrefix(line, "State:"))
		if val == "" {
			return 0, false
		}
		if len(val) > 1 && !isASCIIWhitespace(val[1]) {
			return 0, false
		}
		return val[0], isASCIIAlpha(val[0])
	}
	return 0, false
}

func isAliveState(state byte) bool {
	return state != 'Z' && state != 'X' && state != 'x'
}

func isASCIIWhitespace(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r'
}

func isASCIIAlpha(b byte) bool {
	return (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z')
}
