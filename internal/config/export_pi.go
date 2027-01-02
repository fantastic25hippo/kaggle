package config

import (
	"fmt"
	"sort"

	"github.com/fantastic25hippo/kaggle/internal/secreturl"
)

type PiExportOptions struct {
	IncludeArchived bool
	ProxyListen     string
	BearerAuth      bool
}

type PiModelCost struct {
	Input      float64 `json:"input"`
	Output     float64 `json:"output"`
	CacheRead  float64 `json:"cacheRead"`
	CacheWrite float64 `json:"cacheWrite"`
}

type PiModel struct {
	ID            string      `json:"id"`
	Name          string      `json:"name"`
	Reasoning     bool        `json:"reasoning"`
	Input         []string    `json:"input"`
	ContextWindow int         `json:"contextWindow"`
	MaxTokens     int         `json:"maxTokens"`
	Cost          PiModelCost `json:"cost"`
}

type PiProviderConfig struct {
	BaseURL    string    `json:"baseUrl"`
	APIKey     string    `json:"apiKey"`
	API        string    `json:"api"`
	AuthHeader bool      `json:"authHeader"`
	Models     []PiModel `json:"models"`
}

// ExportPiProvider builds the Pi models.json provider config strictly from
// the validated v2 bundle (sorted by model ID, skipping archived models unless
// opts.IncludeArchived is true).
func ExportPiProvider(bundle *Bundle, opts PiExportOptions) (*PiProviderConfig, error) {
	if bundle == nil {
		return nil, fmt.Errorf("nil config bundle")
	}
	listen := bundle.Defaults.ProxyListen
	if opts.ProxyListen != "" {
		if err := secreturl.ValidateLoopbackListen(opts.ProxyListen); err != nil {
			return nil, err
		}
		listen = opts.ProxyListen
	}
	if listen == "" {
		return nil, fmt.Errorf("defaults.proxy_listen is required")
	}
	if bundle.Defaults.ProviderID == "" {
		return nil, fmt.Errorf("defaults.provider_id is required")
	}

	ids := make([]string, 0, len(bundle.Models))
	for id, m := range bundle.Models {
		if m.Status == "archived" && !opts.IncludeArchived {
			continue
		}
		ids = append(ids, id)
	}
	sort.Strings(ids)

	models := make([]PiModel, 0, len(ids))
	for _, id := range ids {
		m := bundle.Models[id]
		ctxWin := m.MemoryBudget.RecommendedNCtx
		if ctxWin <= 0 {
			ctxWin = m.MemoryBudget.MaxNCtx
		}
		maxTok := m.MemoryBudget.DefaultMaxTokens
		if ctxWin > 0 && maxTok > ctxWin {
			maxTok = ctxWin
		}
		input := append([]string(nil), m.Capabilities.Input...)
		if len(input) == 0 {
			input = []string{"text"}
		}
		models = append(models, PiModel{
			ID:            m.ID,
			Name:          m.DisplayName,
			Reasoning:     m.Capabilities.Reasoning,
			Input:         input,
			ContextWindow: ctxWin,
			MaxTokens:     maxTok,
			Cost:          PiModelCost{},
		})
	}

	apiKey := "kgrun-local"
	authHeader := false
	if opts.BearerAuth {
		apiKey = "KGRUN_BEARER_TOKEN"
		authHeader = true
	}

	return &PiProviderConfig{
		BaseURL:    "http://" + listen + "/v1",
		APIKey:     apiKey,
		API:        "openai-completions",
		AuthHeader: authHeader,
		Models:     models,
	}, nil
}
