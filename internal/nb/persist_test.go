package nb

import (
	"bytes"
	"errors"
	"flag"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "rewrite golden files in testdata")

const goldenPath = "testdata/tiny_model.golden.json"

func TestSaveGolden(t *testing.T) {
	var buf bytes.Buffer
	if err := trainTiny(t).Save(&buf); err != nil {
		t.Fatalf("Save() error = %v", err)
	}
	if *update {
		if err := os.MkdirAll(filepath.Dir(goldenPath), 0o755); err != nil {
			t.Fatalf("creating testdata: %v", err)
		}
		if err := os.WriteFile(goldenPath, buf.Bytes(), 0o644); err != nil {
			t.Fatalf("writing golden: %v", err)
		}
	}
	want, err := os.ReadFile(goldenPath)
	if err != nil {
		t.Fatalf("reading golden file: %v (run with -update to create it)", err)
	}
	if !bytes.Equal(bytes.TrimSpace(want), bytes.TrimSpace(buf.Bytes())) {
		t.Errorf("model JSON differs from golden file.\n--- got ---\n%s\n--- want ---\n%s", buf.Bytes(), want)
	}
}

func TestSaveLoadRoundTrip(t *testing.T) {
	orig := trainTiny(t)
	var buf bytes.Buffer
	if err := orig.Save(&buf); err != nil {
		t.Fatalf("Save() error = %v", err)
	}
	loaded, err := Load(&buf)
	if err != nil {
		t.Fatalf("Load() error = %v", err)
	}
	if !reflect.DeepEqual(orig.DocCounts, loaded.DocCounts) ||
		!reflect.DeepEqual(orig.TokenCounts, loaded.TokenCounts) ||
		orig.Alpha != loaded.Alpha {
		t.Fatalf("loaded model differs from original:\n%+v\n%+v", orig, loaded)
	}
	for _, tokens := range [][]string{{"free", "prize"}, {"meeting"}, {"free", "meeting"}, {"zzz"}} {
		want, err := orig.Predict(tokens)
		if err != nil {
			t.Fatalf("orig.Predict() error = %v", err)
		}
		got, err := loaded.Predict(tokens)
		if err != nil {
			t.Fatalf("loaded.Predict() error = %v", err)
		}
		if !reflect.DeepEqual(want, got) {
			t.Errorf("Predict(%v) differs after round trip:\n%+v\n%+v", tokens, want, got)
		}
	}
}

func TestSaveFileLoadFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "model.json")
	if err := trainTiny(t).SaveFile(path); err != nil {
		t.Fatalf("SaveFile() error = %v", err)
	}
	loaded, err := LoadFile(path)
	if err != nil {
		t.Fatalf("LoadFile() error = %v", err)
	}
	if got, want := loaded.Classes(), []string{"ham", "spam"}; !slices.Equal(got, want) {
		t.Errorf("Classes() = %v, want %v", got, want)
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir() error = %v", err)
	}
	if len(entries) != 1 {
		t.Errorf("directory has %d entries, want only the model (temp file leaked?)", len(entries))
	}
}

func TestLoadFileMissing(t *testing.T) {
	_, err := LoadFile(filepath.Join(t.TempDir(), "absent.json"))
	if !errors.Is(err, os.ErrNotExist) {
		t.Errorf("LoadFile() error = %v, want os.ErrNotExist", err)
	}
}

func TestLoad(t *testing.T) {
	const valid = `{"version":1,"alpha":1,"doc_counts":{"a":1,"b":1},"token_counts":{"a":{"x":1},"b":{"y":1}}}`

	t.Run("valid", func(t *testing.T) {
		m, err := Load(strings.NewReader(valid))
		if err != nil {
			t.Fatalf("Load() error = %v", err)
		}
		if got, want := m.Classes(), []string{"a", "b"}; !slices.Equal(got, want) {
			t.Errorf("Classes() = %v, want %v", got, want)
		}
	})

	tests := []struct {
		name  string
		input string
		want  error
	}{
		{"empty input", ``, ErrCorruptModel},
		{"not json", `{broken`, ErrCorruptModel},
		{"wrong version", `{"version":2,"alpha":1,"doc_counts":{"a":1,"b":1},"token_counts":{}}`, ErrUnsupportedVersion},
		{"missing version", `{"alpha":1,"doc_counts":{"a":1,"b":1},"token_counts":{}}`, ErrUnsupportedVersion},
		{"zero alpha", `{"version":1,"alpha":0,"doc_counts":{"a":1,"b":1},"token_counts":{}}`, ErrCorruptModel},
		{"single class", `{"version":1,"alpha":1,"doc_counts":{"a":1},"token_counts":{"a":{"x":1}}}`, ErrCorruptModel},
		{"non-positive doc count", `{"version":1,"alpha":1,"doc_counts":{"a":0,"b":1},"token_counts":{}}`, ErrCorruptModel},
		{"negative token count", `{"version":1,"alpha":1,"doc_counts":{"a":1,"b":1},"token_counts":{"a":{"x":-1}}}`, ErrCorruptModel},
		{"unknown class in token_counts", `{"version":1,"alpha":1,"doc_counts":{"a":1,"b":1},"token_counts":{"c":{"x":1}}}`, ErrCorruptModel},
		{"unknown field", `{"version":1,"alpha":1,"doc_counts":{"a":1,"b":1},"token_counts":{},"extra":true}`, ErrCorruptModel},
		{"wrong type", `{"version":"1","alpha":1,"doc_counts":{"a":1,"b":1},"token_counts":{}}`, ErrCorruptModel},
		{"trailing data", valid + ` {}`, ErrCorruptModel},
		{"trailing garbage", valid + ` garbage`, ErrCorruptModel},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			m, err := Load(strings.NewReader(tc.input))
			if !errors.Is(err, tc.want) {
				t.Fatalf("Load() error = %v, want %v", err, tc.want)
			}
			if m != nil {
				t.Errorf("Load() returned a model together with an error")
			}
		})
	}
}
