package nb

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

const (
	// modelFileMode is the permission of saved model files.
	modelFileMode os.FileMode = 0o644
	// jsonIndent is the indentation used when writing models.
	jsonIndent = "  "
	// tempFilePattern names the temporary file used for atomic saves.
	tempFilePattern = ".gonb-model-*.tmp"
)

// Save writes the model as indented JSON. Map keys are sorted by
// encoding/json, so the output is deterministic.
func (m *Model) Save(w io.Writer) error {
	enc := json.NewEncoder(w)
	enc.SetEscapeHTML(false)
	enc.SetIndent("", jsonIndent)
	if err := enc.Encode(m); err != nil {
		return fmt.Errorf("nb: encoding model: %w", err)
	}
	return nil
}

// SaveFile atomically writes the model to path: it writes a temporary file in
// the same directory and renames it, so a crash never leaves a half-written
// model behind.
func (m *Model) SaveFile(path string) (err error) {
	tmp, err := os.CreateTemp(filepath.Dir(path), tempFilePattern)
	if err != nil {
		return fmt.Errorf("nb: creating temp file: %w", err)
	}
	tmpName := tmp.Name()
	defer func() {
		if err != nil {
			_ = os.Remove(tmpName)
		}
	}()
	if err = m.Save(tmp); err != nil {
		_ = tmp.Close()
		return err
	}
	if err = tmp.Close(); err != nil {
		return fmt.Errorf("nb: closing temp file: %w", err)
	}
	if err = os.Chmod(tmpName, modelFileMode); err != nil {
		return fmt.Errorf("nb: setting permissions: %w", err)
	}
	if err = os.Rename(tmpName, path); err != nil {
		return fmt.Errorf("nb: replacing model file: %w", err)
	}
	return nil
}

// Load reads and validates a model written by Save. Unknown fields, trailing
// data, wrong versions and inconsistent counts are all rejected.
func Load(r io.Reader) (*Model, error) {
	dec := json.NewDecoder(r)
	dec.DisallowUnknownFields()
	var m Model
	if err := dec.Decode(&m); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrCorruptModel, err)
	}
	if _, err := dec.Token(); !errors.Is(err, io.EOF) {
		return nil, fmt.Errorf("%w: unexpected data after model", ErrCorruptModel)
	}
	if err := m.validate(); err != nil {
		return nil, err
	}
	m.prepare()
	return &m, nil
}

// LoadFile loads a model from path.
func LoadFile(path string) (*Model, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("nb: opening model: %w", err)
	}
	defer f.Close()
	return Load(f)
}

// validate checks the invariants every usable model must satisfy.
func (m *Model) validate() error {
	if m.Version != SchemaVersion {
		return fmt.Errorf("%w: got %d, want %d", ErrUnsupportedVersion, m.Version, SchemaVersion)
	}
	if !validAlpha(m.Alpha) {
		return fmt.Errorf("%w: invalid alpha %v", ErrCorruptModel, m.Alpha)
	}
	if len(m.DocCounts) < MinClasses {
		return fmt.Errorf("%w: fewer than %d classes", ErrCorruptModel, MinClasses)
	}
	for class, n := range m.DocCounts {
		if n <= 0 {
			return fmt.Errorf("%w: class %q has non-positive document count", ErrCorruptModel, class)
		}
	}
	for class, counts := range m.TokenCounts {
		if _, ok := m.DocCounts[class]; !ok {
			return fmt.Errorf("%w: token_counts has unknown class %q", ErrCorruptModel, class)
		}
		for tok, n := range counts {
			if n <= 0 {
				return fmt.Errorf("%w: class %q token %q has non-positive count", ErrCorruptModel, class, tok)
			}
		}
	}
	return nil
}
