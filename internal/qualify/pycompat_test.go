package qualify

import (
	"encoding/json"
	"testing"
)

func TestPtrOrNil(t *testing.T) {
	var fNil *float64
	var iNil *int64
	var bNil *bool

	for name, got := range map[string]any{
		"float64_nil": ptrOrNil(fNil),
		"int64_nil":   ptrOrNil(iNil),
		"bool_nil":    ptrOrNil(bNil),
	} {
		if got != nil {
			t.Errorf("%s: got %#v (%T), want untyped nil", name, got, got)
		}
		if r := pyRepr(got); r != "None" {
			t.Errorf("%s: pyRepr = %q, want %q", name, r, "None")
		}
		raw, err := json.Marshal(got)
		if err != nil {
			t.Fatalf("%s: json.Marshal failed: %v", name, err)
		}
		if string(raw) != "null" {
			t.Errorf("%s: json = %s, want null", name, raw)
		}
	}

	f := 3.5
	if got := ptrOrNil(&f); got != 3.5 {
		t.Errorf("float64: got %#v, want 3.5", got)
	}
	i := int64(42)
	if got := ptrOrNil(&i); got != int64(42) {
		t.Errorf("int64: got %#v, want 42", got)
	}
	b := true
	if got := ptrOrNil(&b); got != true {
		t.Errorf("bool: got %#v, want true", got)
	}
}

func TestPyReprMap(t *testing.T) {
	var nilAny map[string]any
	var nilBool map[string]bool

	tests := []struct {
		name string
		in   any
		want string
	}{
		{"nil_map_any", nilAny, "{}"},
		{"empty_map_any", map[string]any{}, "{}"},
		{"sorted_map_any", map[string]any{"b": 2, "a": nil, "c": "x"}, "{'a': None, 'b': 2, 'c': 'x'}"},
		{"nil_map_bool", nilBool, "{}"},
		{"empty_map_bool", map[string]bool{}, "{}"},
		{"sorted_map_bool", map[string]bool{"z": false, "a": true}, "{'a': True, 'z': False}"},
	}
	for _, tc := range tests {
		if got := pyRepr(tc.in); got != tc.want {
			t.Errorf("%s: pyRepr(%#v) = %q, want %q", tc.name, tc.in, got, tc.want)
		}
	}
}
