package plan_test

import (
	"path/filepath"
	"testing"

	"github.com/fantastic25hippo/kaggle/internal/config"
	"github.com/fantastic25hippo/kaggle/internal/plan"
)

func TestRepoConfigsIntegration(t *testing.T) {
	configsDir := filepath.Join("..", "..", "configs")
	bundle, err := config.Load(configsDir, config.LoadOptions{IncludeArchived: false})
	if err != nil {
		t.Fatalf("Load(%q, IncludeArchived=false): %v", configsDir, err)
	}
	if bundle.Defaults.DefaultModel == nil || *bundle.Defaults.DefaultModel != "qwen3.6-35b-a3b-ud-q4km" {
		t.Fatalf("expected promoted default_model qwen3.6-35b-a3b-ud-q4km, got %v", bundle.Defaults.DefaultModel)
	}
	if m := bundle.Models["qwen3.6-35b-a3b-ud-q4km"]; m.Status != "active" {
		t.Fatalf("expected promoted model status active, got %q", m.Status)
	}
	if hw := bundle.Hardware["t4x2"]; hw.HostRAMCeilingMiB == nil || *hw.HostRAMCeilingMiB != 30720 {
		t.Fatalf("expected t4x2 host_ram_ceiling_mib 30720, got %v", hw.HostRAMCeilingMiB)
	}
	if len(bundle.Models) == 0 {
		t.Fatalf("expected at least one non-archived model in %s", configsDir)
	}
	for id, m := range bundle.Models {
		if m.Status == "archived" {
			t.Fatalf("archived model %q should be excluded by default", id)
		}
		pFalse, err := plan.Compile(bundle, plan.Request{ModelID: id, LiveP2P: false})
		if err != nil {
			t.Fatalf("Compile(%q, LiveP2P=false): %v", id, err)
		}
		pTrue, err := plan.Compile(bundle, plan.Request{ModelID: id, LiveP2P: true})
		if err != nil {
			t.Fatalf("Compile(%q, LiveP2P=true): %v", id, err)
		}
		if pFalse.PlanSHA256 == "" || pTrue.PlanSHA256 == "" || pFalse.PlanSHA256 == pTrue.PlanSHA256 {
			t.Fatalf("expected distinct non-empty plan_sha256 for live_p2p toggle: false=%q true=%q", pFalse.PlanSHA256, pTrue.PlanSHA256)
		}
		if len(pFalse.Argv) == 0 || pFalse.StderrSink != "file" {
			t.Fatalf("unexpected compiled plan for %q: argv=%v stderr_sink=%q", id, pFalse.Argv, pFalse.StderrSink)
		}
		if pFalse.VRAMSafetyCeilingMiB != 13887 || pFalse.ExperimentalVRAMBarMiB != 13887 {
			t.Fatalf("unexpected VRAM limits for %q: safety=%d exp=%d", id, pFalse.VRAMSafetyCeilingMiB, pFalse.ExperimentalVRAMBarMiB)
		}
	}

	withArchived, err := config.Load(configsDir, config.LoadOptions{IncludeArchived: true})
	if err != nil {
		t.Fatalf("Load(%q, IncludeArchived=true): %v", configsDir, err)
	}
	if len(withArchived.Models) <= len(bundle.Models) {
		t.Fatalf("expected IncludeArchived=true to load archived models (%d <= %d)", len(withArchived.Models), len(bundle.Models))
	}
}

func TestRepoConfigsSplitModePerEngine(t *testing.T) {
	configsDir := filepath.Join("..", "..", "configs")
	bundle, err := config.Load(configsDir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	for _, tc := range []struct{ eng, want string }{
		{"llamacpp-t4-7635c1fd", "tensor"},
		{"llamacpp-t4-b13710", "layer"},
	} {
		rp, err := plan.Compile(bundle, plan.Request{EngineID: tc.eng, ModelID: "qwen3.6-35b-a3b-ud-q4km"})
		if err != nil {
			t.Fatalf("Compile(%s): %v", tc.eng, err)
		}
		if rp.Params["split_mode"] != tc.want {
			t.Fatalf("%s split_mode=%v want %s", tc.eng, rp.Params["split_mode"], tc.want)
		}
		if countArg(rp.Argv, "--split-mode") != 1 {
			t.Fatalf("%s expected single --split-mode in argv=%v", tc.eng, rp.Argv)
		}
		for i := 0; i+1 < len(rp.Argv); i++ {
			if rp.Argv[i] == "--split-mode" && rp.Argv[i+1] != tc.want {
				t.Fatalf("%s --split-mode=%s want %s", tc.eng, rp.Argv[i+1], tc.want)
			}
		}
	}
}

func TestRepoConfigsP2PEnvScopedToQwen7635c1fd(t *testing.T) {
	configsDir := filepath.Join("..", "..", "configs")
	bundle, err := config.Load(configsDir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	q, err := plan.Compile(bundle, plan.Request{EngineID: "llamacpp-t4-7635c1fd", ModelID: "qwen3.6-35b-a3b-ud-q4km"})
	if err != nil {
		t.Fatalf("Compile qwen+7635c1fd: %v", err)
	}
	if q.Env["NCCL_P2P_LEVEL"] != "SYS" || q.Env["NCCL_SHM_DISABLE"] != "1" {
		t.Fatalf("expected qwen+7635c1fd P2P env, got %v", q.Env)
	}
	if _, ok := q.Env["NCCL_DEBUG"]; ok {
		t.Fatalf("NCCL_DEBUG must stay unset, got %v", q.Env)
	}
	if _, ok := q.Env["GGML_CUDA_DISABLE_GRAPHS"]; ok {
		t.Fatalf("GGML_CUDA_DISABLE_GRAPHS must stay unset, got %v", q.Env)
	}
	if q.Params["kv_type"] != "f16" || q.Params["spec_type"] != "ngram-mod" || q.Params["ctx_size"] != 32768 {
		t.Fatalf("unexpected qwen params: %v", q.Params)
	}
	for _, tc := range []struct{ eng, model string }{
		{"llamacpp-t4-b13710", "qwen3.6-35b-a3b-ud-q4km"},
		{"llamacpp-t4-7635c1fd", "muse-glimmer-1.5-30b-ud-q4xl"},
	} {
		rp, err := plan.Compile(bundle, plan.Request{EngineID: tc.eng, ModelID: tc.model})
		if err != nil {
			t.Fatalf("Compile(%s,%s): %v", tc.eng, tc.model, err)
		}
		for _, k := range []string{"NCCL_P2P_LEVEL", "NCCL_SHM_DISABLE", "NCCL_DEBUG"} {
			if _, ok := rp.Env[k]; ok {
				t.Fatalf("%s+%s must not get %s, env=%v", tc.model, tc.eng, k, rp.Env)
			}
		}
	}
	if len(bundle.Engines["llamacpp-t4-7635c1fd"].Runtime.DefaultEnv) != 0 {
		t.Fatalf("engine-wide default_env must stay empty, got %v", bundle.Engines["llamacpp-t4-7635c1fd"].Runtime.DefaultEnv)
	}
	for _, id := range []string{"qwen3.6-35b-a3b-ud-q4km", "muse-glimmer-1.5-30b-ud-q4xl"} {
		if _, ok := bundle.Models[id].EngineOverrides["llamacpp"].Env["NCCL_P2P_LEVEL"]; ok {
			t.Fatalf("%s kind override must not set P2P env", id)
		}
	}
}

func TestCompilePhase2ParamsAndAliases(t *testing.T) {
	dir := makeBundleDir(t)
	b, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	rp, err := plan.Compile(b, plan.Request{ModelID: "m1", ParamOverrides: map[string]any{
		"threads": 4, "ubatch_size": 512, "flash_attn": "on", "spec_type": "ngram-mod",
		"split_mode": "tensor", "tensor_split": "1,1", "fit": "on", "parallel": 8,
	}})
	if err != nil {
		t.Fatalf("Compile: %v", err)
	}
	for _, want := range []string{"-t", "-ub", "-fit", "-np", "--split-mode", "-ts"} {
		if countArg(rp.Argv, want) != 1 {
			t.Fatalf("expected %s once in argv=%v", want, rp.Argv)
		}
	}
	if _, err := plan.Compile(b, plan.Request{ModelID: "m1", ParamOverrides: map[string]any{"split_mode": "row"}}); err == nil {
		t.Fatalf("expected invalid split_mode rejected")
	}
}

func TestRenderArgvDuplicateRawFlags(t *testing.T) {
	dir := makeBundleDir(t)
	bundle, err := config.Load(dir, config.LoadOptions{})
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	// Duplicate raw --flag val pair NOT in flag_map must never drop --flag while
	// leaving its value as a stray positional token.
	rpPair, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--custom-opt", "alpha", "--custom-opt", "beta"},
	})
	if err != nil {
		t.Fatalf("Compile pair: %v", err)
	}
	if countArg(rpPair.Argv, "--custom-opt") != 2 || countArg(rpPair.Argv, "alpha") != 1 || countArg(rpPair.Argv, "beta") != 1 {
		t.Fatalf("duplicate raw --flag val pair corrupted argv: %v", rpPair.Argv)
	}

	// Identical raw --flag val pair deduplicates cleanly.
	rpPairDup, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--custom-opt", "alpha", "--custom-opt", "alpha"},
	})
	if err != nil {
		t.Fatalf("Compile identical pair: %v", err)
	}
	if countArg(rpPairDup.Argv, "--custom-opt") != 1 || countArg(rpPairDup.Argv, "alpha") != 1 {
		t.Fatalf("identical raw --flag val pair not deduplicated: %v", rpPairDup.Argv)
	}

	// Duplicate boolean flag followed by positional arg must not eat the positional arg.
	rpBoolPos, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--jinja", "pos1", "--jinja", "pos2"},
	})
	if err != nil {
		t.Fatalf("Compile bool+pos: %v", err)
	}
	if countArg(rpBoolPos.Argv, "pos1") != 1 || countArg(rpBoolPos.Argv, "pos2") != 1 {
		t.Fatalf("duplicate boolean flag ate positional arg: %v", rpBoolPos.Argv)
	}
	if countArg(rpBoolPos.Argv, "--jinja") != 1 {
		t.Fatalf("expected --jinja deduplicated cleanly while preserving positional args: %v", rpBoolPos.Argv)
	}

	// Standalone duplicate boolean flag deduplicates without eating a later positional arg.
	rpBoolStandalone, err := plan.Compile(bundle, plan.Request{
		ModelID:   "m1",
		ExtraArgs: []string{"--jinja", "--jinja", "trailing-pos"},
	})
	if err != nil {
		t.Fatalf("Compile standalone bool: %v", err)
	}
	if countArg(rpBoolStandalone.Argv, "--jinja") != 1 || countArg(rpBoolStandalone.Argv, "trailing-pos") != 1 {
		t.Fatalf("standalone duplicate bool corrupted argv: %v", rpBoolStandalone.Argv)
	}
}

func countArg(argv []string, target string) int {
	n := 0
	for _, a := range argv {
		if a == target {
			n++
		}
	}
	return n
}
