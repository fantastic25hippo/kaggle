package qualify_test

import (
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/qualify"
)

func TestOracleSummaryNemochonkQwen36(t *testing.T) {
	root := qualifyRepoRoot(t)
	oracleDir := root + "/t4x2-kaggle-engine/oracles"
	cases := []struct {
		model, wantFull, wantCap string
	}{
		{"nemochonk", "baseline_cpu_spillover", "baseline_cpu_spillover"},
		{"qwen36", "baseline_full_vram", "baseline_20gib_cap_40pct_spill"},
	}
	for _, tc := range cases {
		oracle, err := qualify.FindOracle(tc.model, "", oracleDir, nil)
		if err != nil {
			t.Fatalf("%s FindOracle: %v", tc.model, err)
		}
		for mode, want := range map[string]string{"full": tc.wantFull, "cap": tc.wantCap} {
			key, baseline, err := qualify.PickBaseline(oracle, mode)
			if err != nil {
				t.Fatalf("%s/%s PickBaseline: %v", tc.model, mode, err)
			}
			if key != want {
				t.Fatalf("%s/%s baseline=%q want %q", tc.model, mode, key, want)
			}
			// Oracle summary check: 3 prompts x 64 ids/logprobs (golden).
			prompts := baseline["prompts"].([]any)
			if len(prompts) != 3 {
				t.Fatalf("%s/%s prompts=%d want 3", tc.model, mode, len(prompts))
			}
			for _, rp := range prompts {
				p := rp.(map[string]any)
				if len(p["generated_token_ids"].([]any)) != 64 || len(p["chosen_logprobs"].([]any)) != 64 {
					t.Fatalf("%s/%s prompt %v ids/lps len mismatch", tc.model, mode, p["id"])
				}
			}
		}
	}
}
