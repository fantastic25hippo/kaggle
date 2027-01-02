package tests

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func TestReceiptLintEmptyExplicitDirFailsClosed(t *testing.T) {
	emptyDir := t.TempDir()
	checked, errs, fatal := qualify.LintReceipts([]string{emptyDir}, false)
	if fatal == "" || !strings.Contains(fatal, "no receipts found") {
		t.Fatalf("expected fatal no-receipts error for empty explicit dir, got fatal=%q checked=%v errs=%v", fatal, checked, errs)
	}
	if len(checked) != 0 {
		t.Fatalf("expected 0 checked files on empty explicit dir, got %v", checked)
	}
}

func TestReceiptLintCap20CellFailureRejected(t *testing.T) {
	bench := rlBenchDir(t)
	hw := rlHW(t)
	base := rlReadReceipt(t, filepath.Join(bench, "run4_phase3_receipt.json"))

	// Baseline run4 has clause2, clause5, clause6 passing in both full_cell and cap20_cell.
	evBase, err := qualify.MachinePredicateEvaluation(base, hw)
	if err != nil || evBase == nil {
		t.Fatalf("baseline eval: ev=%v err=%v", evBase, err)
	}
	if !evBase.ClauseResults["clause6_teardown"] || !evBase.ClauseResults["clause2_zero_post_boot_io"] {
		t.Fatalf("expected baseline clause2 and clause6 true, got %+v", evBase.ClauseResults)
	}

	// Mutate only cap20_cell to fail clause6_teardown while full_cell stays intact.
	mutated := rlDecode(t, rlMarshal(t, base))
	capCell := mutated["cap20_cell"].(map[string]any)
	capCell["teardown_vram_mib"] = []any{128, 0}

	evMut, err := qualify.MachinePredicateEvaluation(mutated, hw)
	if err != nil || evMut == nil {
		t.Fatalf("mutated eval: ev=%v err=%v", evMut, err)
	}
	if evMut.OK || evMut.ClauseResults["clause6_teardown"] {
		t.Fatalf("expected cap20_cell teardown failure to fail clause6_teardown, got %+v", evMut)
	}
	if evMut.ClausesPassed != evBase.ClausesPassed-1 {
		t.Fatalf("expected clauses_passed=%d, got %d (%+v)", evBase.ClausesPassed-1, evMut.ClausesPassed, evMut)
	}

	// CheckReceiptBytes must reject the receipt because committed machine_predicate_evaluation
	// still claims clause6_teardown=true.
	errs := qualify.CheckReceiptBytes("run4_cap20_fail_receipt.json", rlMarshal(t, mutated), false, hw)
	if len(errs) == 0 || !strings.Contains(rlJoinErrs(errs), "machine_predicate_evaluation") {
		t.Fatalf("expected CheckReceiptBytes to reject cap20_cell mismatch, got errs=%v", errs)
	}
}

func TestReceiptLintNonRunFilenameV1ChecksApplied(t *testing.T) {
	bench := rlBenchDir(t)
	hw := rlHW(t)
	data := rlReadReceipt(t, filepath.Join(bench, "run4_phase3_receipt.json"))
	data["note"] = "leaked /tmp/foo.log"
	data["receipt_ok"] = true

	// Even when not named run*_receipt.json, a v1/run4 schema receipt must still
	// undergo V1 checks and machine predicate evaluation.
	errs := qualify.CheckReceiptBytes("custom_phase3_receipt.json", rlMarshal(t, data), false, hw)
	joined := rlJoinErrs(errs)
	if !strings.Contains(joined, "forbidden /tmp/ path") {
		t.Fatalf("expected /tmp/ check on non-run v1 receipt, got errs=%v", errs)
	}
	if !strings.Contains(joined, "receipt_ok=True != evaluate_receipt_ok False") {
		t.Fatalf("expected machine predicate check on non-run v1 receipt, got errs=%v", errs)
	}
}
