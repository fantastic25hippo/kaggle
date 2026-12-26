package config_test

import (
	"os"
	"strings"
	"testing"
)

func TestConfigFileLineBudget(t *testing.T) {
	for _, name := range []string{"config.go", "validate.go"} {
		raw, err := os.ReadFile(name)
		if err != nil {
			t.Fatalf("read %s: %v", name, err)
		}
		lines := strings.Count(strings.TrimRight(string(raw), "\n"), "\n") + 1
		if lines > 500 {
			t.Fatalf("%s has %d lines (max 500)", name, lines)
		}
	}
}
