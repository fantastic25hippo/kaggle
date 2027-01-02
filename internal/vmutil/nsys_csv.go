package vmutil

import (
	"encoding/csv"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

func streamNsysCSV(raw string, match func(map[string]int) bool, missingMsg string, onHeader func(map[string]int) func([]string)) error {
	for pos := 0; pos < len(raw); {
		line := raw[pos:]
		if nl := strings.IndexByte(line, '\n'); nl >= 0 {
			line = line[:nl]
			pos += nl + 1
		} else {
			pos = len(raw)
		}
		line = strings.TrimRight(line, "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		rec, err := parseCSVLine(line)
		if err != nil {
			continue
		}
		colIdx := buildColIdx(rec)
		if !match(colIdx) {
			continue
		}

		if pos >= len(raw) || strings.TrimSpace(raw[pos:]) == "" {
			return fmt.Errorf("CSV has no data rows")
		}
		onRow := onHeader(colIdx)
		r := csv.NewReader(strings.NewReader(raw[pos:]))
		r.FieldsPerRecord = -1
		r.ReuseRecord = true
		hasRows := false
		for {
			row, err := r.Read()
			if err == io.EOF {
				break
			}
			if err != nil {
				return err
			}
			hasRows = true
			onRow(row)
		}
		if !hasRows {
			return fmt.Errorf("CSV has no data rows")
		}
		return nil
	}
	return fmt.Errorf("%s", missingMsg)
}

func hasFoldAny(op, name, a, b string) bool {
	if op != "" && (containsFoldASCII(op, a) || containsFoldASCII(op, b)) {
		return true
	}
	return containsFoldASCII(name, a) || containsFoldASCII(name, b)
}

// containsFoldASCII reports whether s contains lowerSub (lowercase ASCII).
func containsFoldASCII(s, lowerSub string) bool {
	n := len(lowerSub)
	if n == 0 || len(s) < n {
		return n == 0
	}
	first := lowerSub[0]
	firstUpper := first
	if first >= 'a' && first <= 'z' {
		firstUpper = first - ('a' - 'A')
	}
	for i := 0; i <= len(s)-n; i++ {
		if s[i] != first && s[i] != firstUpper {
			continue
		}
		matched := true
		for j := 1; j < n; j++ {
			sc := s[i+j]
			if sc >= 'A' && sc <= 'Z' {
				sc += 'a' - 'A'
			}
			if sc != lowerSub[j] {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

func findCol(colIdx map[string]int, candidates ...string) int {
	idx, _ := findColWithName(colIdx, candidates...)
	return idx
}

func findColWithName(colIdx map[string]int, candidates ...string) (int, string) {
	for _, c := range candidates {
		if idx, ok := colIdx[c]; ok {
			return idx, c
		}
	}
	return -1, ""
}

func memSizeMultiplier(col string) float64 {
	switch {
	case strings.Contains(col, "(gb)"):
		return 1024 * 1024 * 1024
	case strings.Contains(col, "(mb)"):
		return 1024 * 1024
	case strings.Contains(col, "(kb)"):
		return 1024
	default:
		return 1
	}
}

func getCol(row []string, idx int) string {
	if idx < 0 || idx >= len(row) {
		return ""
	}
	return row[idx]
}

func parseRowInt64(row []string, idx int) (int64, bool) {
	s := strings.TrimSpace(getCol(row, idx))
	if s == "" {
		return 0, false
	}
	if strings.IndexByte(s, ',') >= 0 {
		s = strings.ReplaceAll(s, ",", "")
	}
	v, err := strconv.ParseInt(s, 10, 64)
	if err == nil {
		return v, true
	}
	f, ferr := strconv.ParseFloat(s, 64)
	if ferr != nil {
		return 0, false
	}
	return int64(f), true
}

func round2(v float64) float64 {
	return math.Round(v*100) / 100
}
