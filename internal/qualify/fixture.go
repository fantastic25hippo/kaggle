package qualify

import (
	"crypto/sha256"
	_ "embed"
	"encoding/hex"
	"encoding/json"
	"fmt"
)

//go:embed fixture_data.json
var fixtureData []byte

// ToolCase defines a single deterministic tool-call parity check.
type ToolCase struct {
	ID                   string            `json:"id"`
	Prompt               string            `json:"prompt"`
	Tools                []map[string]any  `json:"tools"`
	ExpectedTool         string            `json:"expected_tool"`
	RequiredArgs         map[string]string `json:"required_args"`
	ArgSchema            map[string]string `json:"arg_schema"`
	ExpectedFinishReason string            `json:"expected_finish_reason"`
}

// Fixture holds the pinned non-repetitive coding-agent verification suite data.
type Fixture struct {
	ID           string     `json:"id"`
	DiffSegments []string   `json:"diff_segments"`
	ToolCases    []ToolCase `json:"tool_cases"`
	SoakTurns    []string   `json:"soak_turns"`
}

// LoadFixture parses the embedded coding-agent fixture and returns it alongside
// the exact lowercase hex SHA-256 of fixture_data.json.
func LoadFixture() (*Fixture, string, error) {
	sum := sha256.Sum256(fixtureData)
	sha := hex.EncodeToString(sum[:])

	var fx Fixture
	if err := json.Unmarshal(fixtureData, &fx); err != nil {
		return nil, "", fmt.Errorf("parse embedded fixture_data.json: %w", err)
	}
	if fx.ID == "" {
		return nil, "", fmt.Errorf("fixture missing id")
	}
	if len(fx.DiffSegments) == 0 {
		return nil, "", fmt.Errorf("fixture missing diff_segments")
	}
	if len(fx.ToolCases) == 0 {
		return nil, "", fmt.Errorf("fixture missing tool_cases")
	}
	if len(fx.SoakTurns) == 0 {
		return nil, "", fmt.Errorf("fixture missing soak_turns")
	}
	return &fx, sha, nil
}
