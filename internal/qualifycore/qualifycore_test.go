package qualifycore

import (
	"reflect"
	"strings"
	"testing"
)

func TestLocalBarMiB(t *testing.T) {
	if LocalBarMiB != 256.0 {
		t.Fatalf("LocalBarMiB = %v, want 256.0", LocalBarMiB)
	}
}

func TestDecodeObjectAt(t *testing.T) {
	line := `prefix T4X2_OBS_MOE {"global_hits":160,"phase":"pp"} trailing text`
	idx := strings.Index(line, "{")
	obj := DecodeObjectAt(line, idx)
	if obj == nil || obj["global_hits"] != float64(160) || obj["phase"] != "pp" {
		t.Fatalf("DecodeObjectAt valid = %+v", obj)
	}

	if got := DecodeObjectAt(line, -1); got != nil {
		t.Fatalf("DecodeObjectAt negative start = %+v, want nil", got)
	}
	if got := DecodeObjectAt(line, len(line)); got != nil {
		t.Fatalf("DecodeObjectAt out-of-bounds start = %+v, want nil", got)
	}
	if got := DecodeObjectAt("not json", 0); got != nil {
		t.Fatalf("DecodeObjectAt invalid json = %+v, want nil", got)
	}
	if got := DecodeObjectAt("[1,2,3]", 0); got != nil {
		t.Fatalf("DecodeObjectAt array = %+v, want nil", got)
	}
	if got := DecodeObjectAt("null", 0); got != nil {
		t.Fatalf("DecodeObjectAt null = %+v, want nil", got)
	}
}

func TestMedianFloat64(t *testing.T) {
	if got := MedianFloat64(nil); got != 0 {
		t.Fatalf("MedianFloat64(nil) = %v, want 0", got)
	}
	if got := MedianFloat64([]float64{}); got != 0 {
		t.Fatalf("MedianFloat64([]) = %v, want 0", got)
	}
	if got := MedianFloat64([]float64{42.5}); got != 42.5 {
		t.Fatalf("MedianFloat64([42.5]) = %v, want 42.5", got)
	}

	odd := []float64{30, 10, 20}
	if got := MedianFloat64(odd); got != 20 {
		t.Fatalf("MedianFloat64(odd) = %v, want 20", got)
	}
	if !reflect.DeepEqual(odd, []float64{30, 10, 20}) {
		t.Fatalf("MedianFloat64 mutated input: %v", odd)
	}

	even := []float64{40, 10, 30, 20}
	if got := MedianFloat64(even); got != 25 {
		t.Fatalf("MedianFloat64(even) = %v, want 25", got)
	}
	if !reflect.DeepEqual(even, []float64{40, 10, 30, 20}) {
		t.Fatalf("MedianFloat64 mutated input: %v", even)
	}
}

func TestInterleavedOrder(t *testing.T) {
	if got := InterleavedOrder(0); got != nil {
		t.Fatalf("InterleavedOrder(0) = %v, want nil", got)
	}
	if got := InterleavedOrder(-1); got != nil {
		t.Fatalf("InterleavedOrder(-1) = %v, want nil", got)
	}
	if got := InterleavedOrder(1); !reflect.DeepEqual(got, []string{"A", "B", "A"}) {
		t.Fatalf("InterleavedOrder(1) = %v", got)
	}
	if got := InterleavedOrder(3); strings.Join(got, ",") != "A,B,A,A,B,A,A,B,A" {
		t.Fatalf("InterleavedOrder(3) = %v", got)
	}
}

func TestBuildBackendEnvStripOrderModes(t *testing.T) {
	t.Run("stripAfterLaunch deletes from both os.Environ and launchEnv when tpCache==1", func(t *testing.T) {
		t.Setenv("GGML_CUDA_DISABLE_GRAPHS", "1")
		env := BuildBackendEnv(1, map[string]string{
			"GGML_CUDA_DISABLE_GRAPHS": "1",
			"CUSTOM_KEY":               "val",
		}, "/tmp/obs", true)
		if _, present := env["GGML_CUDA_DISABLE_GRAPHS"]; present {
			t.Fatalf("expected GGML_CUDA_DISABLE_GRAPHS stripped after launchEnv merge, got %q", env["GGML_CUDA_DISABLE_GRAPHS"])
		}
		if env["T4X2_TP_CACHE"] != "1" || env["T4X2_OBS_DIR"] != "/tmp/obs" || env["T4X2_OBS_LEVEL"] != "step" || env["CUSTOM_KEY"] != "val" {
			t.Fatalf("unexpected env values: %+v", env)
		}
	})

	t.Run("stripBeforeLaunch strips os.Environ but preserves launchEnv entry when tpCache==1", func(t *testing.T) {
		t.Setenv("GGML_CUDA_DISABLE_GRAPHS", "from-os")

		// Without launchEnv override, os.Environ value is stripped.
		envNoLaunch := BuildBackendEnv(1, nil, "/tmp/obs", false)
		if _, present := envNoLaunch["GGML_CUDA_DISABLE_GRAPHS"]; present {
			t.Fatalf("expected GGML_CUDA_DISABLE_GRAPHS stripped from os.Environ, got %q", envNoLaunch["GGML_CUDA_DISABLE_GRAPHS"])
		}
		if envNoLaunch["T4X2_TP_CACHE"] != "1" {
			t.Fatalf("expected T4X2_TP_CACHE=1, got %q", envNoLaunch["T4X2_TP_CACHE"])
		}

		// With launchEnv override, launchEnv entry survives.
		envWithLaunch := BuildBackendEnv(1, map[string]string{
			"GGML_CUDA_DISABLE_GRAPHS": "from-launch",
		}, "/tmp/obs", false)
		if got := envWithLaunch["GGML_CUDA_DISABLE_GRAPHS"]; got != "from-launch" {
			t.Fatalf("expected launchEnv GGML_CUDA_DISABLE_GRAPHS to survive, got %q", got)
		}
		if envWithLaunch["T4X2_TP_CACHE"] != "1" || envWithLaunch["T4X2_OBS_DIR"] != "/tmp/obs" || envWithLaunch["T4X2_OBS_LEVEL"] != "step" {
			t.Fatalf("unexpected env values: %+v", envWithLaunch)
		}
	})

	t.Run("tpCache!=1 preserves GGML_CUDA_DISABLE_GRAPHS and omits T4X2_TP_CACHE", func(t *testing.T) {
		t.Setenv("GGML_CUDA_DISABLE_GRAPHS", "1")
		for _, stripAfter := range []bool{false, true} {
			env := BuildBackendEnv(0, map[string]string{"FOO": "bar"}, "/tmp/obs0", stripAfter)
			if env["GGML_CUDA_DISABLE_GRAPHS"] != "1" {
				t.Fatalf("stripAfter=%v: expected GGML_CUDA_DISABLE_GRAPHS preserved, got %q", stripAfter, env["GGML_CUDA_DISABLE_GRAPHS"])
			}
			if env["T4X2_OBS_DIR"] != "/tmp/obs0" || env["T4X2_OBS_LEVEL"] != "step" || env["FOO"] != "bar" {
				t.Fatalf("stripAfter=%v: unexpected env values", stripAfter)
			}
		}
	})
}

func TestFormatEnv(t *testing.T) {
	got := FormatEnv(map[string]string{"Z": "3", "A": "1", "M": "2"})
	want := []string{"A=1", "M=2", "Z=3"}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("FormatEnv = %v, want %v", got, want)
	}
}

func TestHasSpill(t *testing.T) {
	boolPtr := func(b bool) *bool { return &b }

	cases := []struct {
		name             string
		explicit         *bool
		spilledRoutedGiB float64
		want             bool
	}{
		{"nil_zero", nil, 0, false},
		{"nil_at_epsilon", nil, 1e-9, false},
		{"nil_above_epsilon", nil, 1e-8, true},
		{"nil_positive", nil, 4.5, true},
		{"explicit_true_zero_gib", boolPtr(true), 0, true},
		{"explicit_true_positive_gib", boolPtr(true), 2.0, true},
		{"explicit_false_zero_gib", boolPtr(false), 0, false},
		{"explicit_false_overrides_positive_gib", boolPtr(false), 5.0, false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := HasSpill(tc.explicit, tc.spilledRoutedGiB); got != tc.want {
				t.Fatalf("HasSpill(%v, %g) = %v, want %v", tc.explicit, tc.spilledRoutedGiB, got, tc.want)
			}
		})
	}
}
