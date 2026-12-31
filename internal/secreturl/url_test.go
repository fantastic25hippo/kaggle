package secreturl_test

import (
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

func TestIsSessionExpiredIncludes401And403(t *testing.T) {
	expired := []int{
		http.StatusUnauthorized,
		http.StatusForbidden,
		http.StatusNotFound,
		http.StatusFound,
		http.StatusTemporaryRedirect,
	}
	for _, code := range expired {
		resp := &http.Response{StatusCode: code, Header: make(http.Header)}
		if !secreturl.IsSessionExpired(resp) {
			t.Fatalf("expected status %d to be treated as session expired", code)
		}
	}
	okResp := &http.Response{StatusCode: http.StatusOK, Header: http.Header{"Content-Type": {"application/json"}}}
	if secreturl.IsSessionExpired(okResp) {
		t.Fatalf("expected 200 JSON not to be session expired")
	}
	badGateway := &http.Response{StatusCode: http.StatusBadGateway, Header: http.Header{"Content-Type": {"application/json"}}}
	if secreturl.IsSessionExpired(badGateway) {
		t.Fatalf("expected 502 not to be session expired")
	}
}

func TestRejectExecArgs(t *testing.T) {
	allow := [][]string{
		{"kgrun", "exec", "--", "curl", "-fsS", "http://127.0.0.1:8080/health"},
		{"kgrun", "exec", "--", "curl", "http://localhost:8080/v1/models"},
		{"kgrun", "exec", "--", "curl", "http://[::1]:8080/health"},
		{"kgrun", "exec", "--timeout", "10s", "--", "ls", "/kaggle/input"},
	}
	for _, args := range allow {
		if err := secreturl.RejectExecArgs(args); err != nil {
			t.Fatalf("expected allowed %v, got %v", args, err)
		}
	}

	reject := [][]string{
		{"kgrun", "exec", "--", "curl", "https://example.invalid/foo"},
		{"kgrun", "exec", "--", "curl", "http://user:pass@127.0.0.1:8080/health"},
		{"kgrun", "exec", "--", "curl", "http://127.0.0.1:8080/proxy/8080/health"},
		{"kgrun", "exec", "--", "echo", "/k/12345/secret/proxy"},
		{"kgrun", "exec", "--", "echo", "foo.kaggle.net"},
		{"kgrun", "exec", "--", "echo", "eyJhbGciOiJkaXIiLCJlbmMiOiJBMjU2R0NNIn0..IV01.CT02.TAG03"},
		{"kgrun", "exec", "--url", "http://127.0.0.1:8080"},
		{"kgrun", "exec", "http://127.0.0.1:8080"},
		{"kgrun", "exec", "--", "--token"},
	}
	for _, args := range reject {
		if err := secreturl.RejectExecArgs(args); err == nil {
			t.Fatalf("expected rejected %v", args)
		}
	}
}

func TestLoadMissingEnvVar(t *testing.T) {
	t.Setenv(secreturl.EnvVar, "")
	_, err := secreturl.Load(nil, strings.NewReader(""))
	if !errors.Is(err, secreturl.ErrMissingEnvVar) {
		t.Fatalf("err=%v want ErrMissingEnvVar", err)
	}
	if err.Error() != "missing "+secreturl.EnvVar {
		t.Fatalf("message changed: %q", err.Error())
	}
}

func TestSessionExpiredJSONRecoveryHints(t *testing.T) {
	var payload struct {
		Error struct {
			Code    string `json:"code"`
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal([]byte(secreturl.SessionExpiredJSON), &payload); err != nil {
		t.Fatalf("invalid SessionExpiredJSON: %v", err)
	}
	if payload.Error.Code != "kaggle_session_expired" {
		t.Fatalf("code=%q want kaggle_session_expired", payload.Error.Code)
	}
	for _, hint := range []string{"kgrun save-url", "kgrun up --from-clipboard"} {
		if !strings.Contains(payload.Error.Message, hint) {
			t.Fatalf("message=%q missing %q", payload.Error.Message, hint)
		}
	}
}
