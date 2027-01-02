package config

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
)

// LookupHardware returns the hardware config for id or an error listing valid IDs.
func (b *Bundle) LookupHardware(id string) (Hardware, error) {
	if b == nil {
		return Hardware{}, fmt.Errorf("unknown hardware %q (nil config bundle)", id)
	}
	if hw, ok := b.Hardware[id]; ok {
		return hw, nil
	}
	return Hardware{}, formatUnknownIDError("hardware", "hardware", id, sortedKeys(b.Hardware))
}

// LookupEngine returns the engine config for id or an error listing valid IDs.
func (b *Bundle) LookupEngine(id string) (Engine, error) {
	if b == nil {
		return Engine{}, fmt.Errorf("unknown engine %q (nil config bundle)", id)
	}
	if eng, ok := b.Engines[id]; ok {
		return eng, nil
	}
	return Engine{}, formatUnknownIDError("engine", "engines", id, sortedKeys(b.Engines))
}

// LookupSuite returns the suite config for id or an error listing valid IDs.
func (b *Bundle) LookupSuite(id string) (Suite, error) {
	if b == nil {
		return Suite{}, fmt.Errorf("unknown suite %q (nil config bundle)", id)
	}
	if su, ok := b.Suites[id]; ok {
		return su, nil
	}
	return Suite{}, formatUnknownIDError("suite", "suites", id, sortedKeys(b.Suites))
}

// LookupModel returns the model config for id or an error listing valid IDs.
// When id is missing from active models, LookupModel checks configs/models/archive/
// and states that the model is archived.
func (b *Bundle) LookupModel(id string) (Model, error) {
	if b == nil {
		return Model{}, fmt.Errorf("unknown model %q (nil config bundle)", id)
	}
	if m, ok := b.Models[id]; ok {
		return m, nil
	}
	valid := sortedKeys(b.Models)
	if b.isArchivedModel(id) {
		if len(valid) == 0 {
			return Model{}, fmt.Errorf("model %q is archived (no active models configured)", id)
		}
		return Model{}, fmt.Errorf("model %q is archived (valid active models: %s)", id, strings.Join(valid, ", "))
	}
	return Model{}, formatUnknownIDError("model", "models", id, valid)
}

func formatUnknownIDError(kind, plural, id string, valid []string) error {
	if len(valid) == 0 {
		return fmt.Errorf("unknown %s %q (none configured)", kind, id)
	}
	return fmt.Errorf("unknown %s %q (valid %s: %s)", kind, id, plural, strings.Join(valid, ", "))
}

func sortedKeys[V any](m map[string]V) []string {
	keys := make([]string, 0, len(m))
	for k := range m {
		keys = append(keys, k)
	}
	sort.Strings(keys)
	return keys
}

func (b *Bundle) isArchivedModel(id string) bool {
	if b == nil || b.configsDir == "" || id == "" {
		return false
	}
	archiveDir := filepath.Join(b.configsDir, "models", "archive")
	entries, err := os.ReadDir(archiveDir)
	if err != nil {
		return false
	}
	for _, ent := range entries {
		if ent.IsDir() || !strings.HasSuffix(ent.Name(), ".json") {
			continue
		}
		data, err := os.ReadFile(filepath.Join(archiveDir, ent.Name()))
		if err != nil {
			continue
		}
		var header struct {
			ID string `json:"id"`
		}
		if err := json.Unmarshal(data, &header); err == nil && header.ID == id {
			return true
		}
	}
	return false
}
