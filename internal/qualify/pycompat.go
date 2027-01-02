package qualify

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

func finiteVal(f float64) bool { return !math.IsNaN(f) && !math.IsInf(f, 0) }

// pyTruthy mirrors Python truthiness for JSON-decoded values.
func pyTruthy(v any) bool {
	switch x := v.(type) {
	case nil:
		return false
	case bool:
		return x
	case json.Number:
		f, err := x.Float64()
		return err == nil && f != 0
	case float64:
		return x != 0
	case int:
		return x != 0
	case int64:
		return x != 0
	case string:
		return x != ""
	case []any:
		return len(x) > 0
	case map[string]any:
		return len(x) > 0
	default:
		return true
	}
}

// pyEqual mirrors Python == across JSON-decoded and Go-native values
// (numbers compare by value, bools compare equal to 0/1 like Python).
func pyEqual(a, b any) bool {
	if isNum(a) && isNum(b) {
		return *Fnum(a) == *Fnum(b)
	}
	if ab, ok := a.(bool); ok {
		if bb, ok := b.(bool); ok {
			return ab == bb
		}
		if isNum(b) {
			return boolFloat(ab) == *Fnum(b)
		}
	}
	if bb, ok := b.(bool); ok && isNum(a) {
		return *Fnum(a) == boolFloat(bb)
	}
	if am, aok := asStringMap(a); aok {
		bm, bok := asStringMap(b)
		if !bok || len(am) != len(bm) {
			return false
		}
		for k, v := range am {
			w, ok := bm[k]
			if !ok || !pyEqual(v, w) {
				return false
			}
		}
		return true
	}
	if al, aok := asAnyList(a); aok {
		bl, bok := asAnyList(b)
		if !bok || len(al) != len(bl) {
			return false
		}
		for i := range al {
			if !pyEqual(al[i], bl[i]) {
				return false
			}
		}
		return true
	}
	return a == b
}

func asStringMap(v any) (map[string]any, bool) {
	switch x := v.(type) {
	case map[string]any:
		return x, true
	case map[string]bool:
		out := make(map[string]any, len(x))
		for k, val := range x {
			out[k] = val
		}
		return out, true
	}
	return nil, false
}

func asAnyList(v any) ([]any, bool) {
	switch x := v.(type) {
	case []any:
		return x, true
	case []string:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = e
		}
		return out, true
	case []float64:
		out := make([]any, len(x))
		for i, e := range x {
			out[i] = e
		}
		return out, true
	}
	return nil, false
}

func boolFloat(b bool) float64 {
	if b {
		return 1
	}
	return 0
}

// pyStringRepr approximates Python repr() for strings (single quotes).
func pyStringRepr(s string) string {
	r := strings.NewReplacer("\\", "\\\\", "'", "\\'", "\n", "\\n", "\r", "\\r", "\t", "\\t")
	return "'" + r.Replace(s) + "'"
}

// pyRepr approximates Python repr() for error/reason strings.
func pyRepr(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case bool:
		if x {
			return "True"
		}
		return "False"
	case string:
		return pyStringRepr(x)
	case json.Number:
		return x.String()
	case float64:
		return PythonFloat(x)
	case float32:
		return PythonFloat(float64(x))
	case int:
		return strconv.Itoa(x)
	case int64:
		return strconv.FormatInt(x, 10)
	case []any:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = pyRepr(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case []string:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = pyRepr(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case []float64:
		parts := make([]string, len(x))
		for i, e := range x {
			parts[i] = pyRepr(e)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case map[string]any:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, pyRepr(k)+": "+pyRepr(x[k]))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	case map[string]bool:
		keys := make([]string, 0, len(x))
		for k := range x {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		parts := make([]string, 0, len(keys))
		for _, k := range keys {
			parts = append(parts, pyRepr(k)+": "+pyRepr(x[k]))
		}
		return "{" + strings.Join(parts, ", ") + "}"
	default:
		return fmt.Sprintf("%v", v)
	}
}

func pyStr(v any) string {
	switch x := v.(type) {
	case nil:
		return "None"
	case string:
		return x
	case bool:
		if x {
			return "True"
		}
		return "False"
	default:
		return pyRepr(v)
	}
}
