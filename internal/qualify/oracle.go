package qualify

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// Oracle resolution ported from verify_e2e.py find_oracle /
// pick_baseline (split from parity.go for the <=500-line rule).

// Oracle mirrors find_oracle's {"path", "data"} return.
type Oracle struct {
	Path string
	Data map[string]any
}

// FindOracle mirrors find_oracle: explicit path wins; else scan dirs for
// *.json and match --model by exact architecture/model/filename/stem,
// falling back to first partial substring match.
func FindOracle(model, oraclePath, oracleDir string, extraDirs []string) (Oracle, error) {
	var candidates []string
	if oraclePath != "" {
		candidates = []string{oraclePath}
	} else {
		dirs := []string{}
		if oracleDir != "" {
			dirs = append(dirs, oracleDir)
		}
		dirs = append(dirs, extraDirs...)
		seen := map[string]bool{}
		for _, d := range dirs {
			resolved, err := filepath.EvalSymlinks(d)
			if err != nil {
				if _, serr := os.Stat(d); serr != nil {
					continue
				}
				resolved = d
			}
			if seen[resolved] {
				continue
			}
			seen[resolved] = true
			matches, _ := filepath.Glob(filepath.Join(d, "*.json"))
			sort.Strings(matches)
			candidates = append(candidates, matches...)
		}
	}
	if len(candidates) == 0 {
		return Oracle{}, fmt.Errorf("no oracle JSON files found (set --oracle or --oracle-dir)")
	}
	q := strings.ToLower(strings.TrimSpace(model))
	norm := func(s string) string {
		var b strings.Builder
		for _, r := range strings.ToLower(s) {
			if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
				b.WriteRune(r)
			}
		}
		return b.String()
	}
	nq := norm(model)
	var best *Oracle
	for _, path := range candidates {
		raw, err := os.ReadFile(path) //nolint:gosec // reads discovered parity oracle JSON file
		if err != nil {
			return Oracle{}, fmt.Errorf("cannot parse oracle %s: %v", path, err)
		}
		var data map[string]any
		if err := json.Unmarshal(raw, &data); err != nil || data == nil {
			return Oracle{}, fmt.Errorf("cannot parse oracle %s: %v", path, err)
		}
		stemOf := func(s string) string {
			b := filepath.Base(s)
			return strings.TrimSuffix(b, filepath.Ext(b))
		}
		fields := []string{
			strVal(data["architecture"]), strVal(data["model"]),
			strVal(data["model_filename"]), stemOf(strVal(data["model_filename"])), stemOf(path),
		}
		exact := false
		partial := false
		for _, f := range fields {
			lf := strings.ToLower(f)
			nf := norm(f)
			if q == lf || (nq != "" && nq == nf) {
				exact = true
			}
			if (q != "" && strings.Contains(lf, q)) || (nq != "" && nf != "" && strings.Contains(nf, nq)) {
				partial = true
			}
		}
		if exact {
			return Oracle{Path: path, Data: data}, nil
		}
		if partial && best == nil {
			o := Oracle{Path: path, Data: data}
			best = &o
		}
	}
	if best != nil {
		return *best, nil
	}
	return Oracle{}, fmt.Errorf("no oracle matches --model '%s' in %v", model, candidates)
}

func strVal(v any) string {
	if s, ok := v.(string); ok {
		return s
	}
	return ""
}

// PickBaseline mirrors pick_baseline: cap mode prefers the 20GiB cap
// baseline, full prefers full_vram; first entry with prompts wins.
func PickBaseline(oracle Oracle, mode string) (string, map[string]any, error) {
	order := []string{"baseline_full_vram", "baseline_cpu_spillover", "baseline_20gib_cap_40pct_spill"}
	if mode == "cap" {
		order = []string{"baseline_20gib_cap_40pct_spill", "baseline_cpu_spillover", "baseline_full_vram"}
	}
	for _, key := range order {
		b := asMap(oracle.Data[key])
		if b != nil && len(asList(b["prompts"])) > 0 {
			return key, b, nil
		}
	}
	return "", nil, fmt.Errorf("oracle %s has no prompts baseline", oracle.Path)
}
