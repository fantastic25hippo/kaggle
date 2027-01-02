package supervisor

import (
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/jws"
)

func TestParseBootResponseDiagnostics(t *testing.T) {
	t.Run("nonzero_empty_stdout_with_stderr", func(t *testing.T) {
		bs, err := parseBootResponse(&jws.ExecResult{
			ExitCode: 2,
			Stdout:   "   \n",
			Stderr:   "tar: unexpected EOF in archive\n",
		}, 12, 34)
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if strings.Contains(err.Error(), "unexpected end of JSON input") {
			t.Fatalf("expected structured diagnostic error instead of bare JSON unmarshal error, got: %v", err)
		}
		if !strings.Contains(err.Error(), "exited 2 with empty stdout") || !strings.Contains(err.Error(), "unexpected EOF in archive") {
			t.Fatalf("diagnostic error missing context: %v", err)
		}
		if bs == nil || bs.State != "FAILED" || bs.StageFilesMS != 12 || bs.SupervisorStartMS != 34 {
			t.Fatalf("expected structured FAILED BootState, got %+v", bs)
		}
		if !strings.Contains(bs.StderrTail, "unexpected EOF in archive") {
			t.Fatalf("expected stderr_tail populated, got %q", bs.StderrTail)
		}
	})

	t.Run("nonzero_empty_stdout_no_stderr", func(t *testing.T) {
		bs, err := parseBootResponse(&jws.ExecResult{ExitCode: 137}, 0, 50)
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "exited 137 with empty stdout") {
			t.Fatalf("unexpected error: %v", err)
		}
		if bs == nil || bs.State != "FAILED" {
			t.Fatalf("expected structured FAILED BootState, got %+v", bs)
		}
	})

	t.Run("nonzero_non_json_stdout", func(t *testing.T) {
		bs, err := parseBootResponse(&jws.ExecResult{
			ExitCode: 1,
			Stdout:   "plain text crash output",
			Stderr:   "disk full",
		}, 5, 10)
		if err == nil {
			t.Fatal("expected error, got nil")
		}
		if !strings.Contains(err.Error(), "non-JSON stdout") || !strings.Contains(err.Error(), "plain text crash output") || !strings.Contains(err.Error(), "disk full") {
			t.Fatalf("diagnostic error missing details: %v", err)
		}
		if bs == nil || bs.State != "FAILED" {
			t.Fatalf("expected structured FAILED BootState, got %+v", bs)
		}
	})

	t.Run("zero_exit_invalid_json", func(t *testing.T) {
		bs, err := parseBootResponse(&jws.ExecResult{ExitCode: 0, Stdout: "not-json"}, 0, 0)
		if err == nil || !strings.Contains(err.Error(), "invalid supervisor boot.json") {
			t.Fatalf("expected invalid boot.json error, got bs=%+v err=%v", bs, err)
		}
		if bs != nil {
			t.Fatalf("expected nil BootState on exit 0 invalid JSON, got %+v", bs)
		}
	})

	t.Run("nil_result", func(t *testing.T) {
		if bs, err := parseBootResponse(nil, 0, 0); bs != nil || err == nil {
			t.Fatalf("expected error on nil result, got bs=%+v err=%v", bs, err)
		}
	})
}
